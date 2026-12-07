"""Bounded-memory causal frame streaming API for LBMCRN v1.0.

Wraps the frozen :class:`lbmcrn.LBMCRN` model and carries explicit fixed-size
state across 256-sample (16 ms) hops:

* 512-sample STFT analysis history buffer,
* causal depthwise convolution caches for the two ``SepTF`` blocks (2 and 4 frames),
* recurrent hidden states for the two ``BandMixBlock`` temporal GRUs,
* 512-sample overlap-add (OLA) synthesis and squared-window accumulators, and
* a bounded ``< 256``-sample input tail queue for arbitrary chunk sizes.

Outputs match full-file causal ``LBMCRN.forward()`` point-by-point to within
floating-point tolerance (``< 1e-5``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from _backbone_base import (
    HOP,
    NFFT,
    features_from_spec,
    validate_observation_adding,
)
from lbmcrn import CHECKPOINTS, LBMCRN

SAMPLE_RATE = 16000
N_FFT = NFFT          # 512 samples (32 ms at 16 kHz)
HOP_SAMPLES = HOP     # 256 samples (16 ms at 16 kHz)


class StreamingState:
    """Explicit bounded-memory state for a single streaming LBMCRN instance."""

    __slots__ = (
        "analysis_buf",
        "tf_caches",
        "gru_states",
        "ola_y",
        "ola_w",
        "in_queue",
        "total_input_samples",
        "emitted_samples",
        "frames_processed",
        "primed",
        "flushed",
    )

    def __init__(
        self,
        analysis_buf: torch.Tensor,
        tf_caches: list[torch.Tensor],
        gru_states: list[torch.Tensor],
        ola_y: torch.Tensor,
        ola_w: torch.Tensor,
        in_queue: np.ndarray,
        total_input_samples: int = 0,
        emitted_samples: int = 0,
        frames_processed: int = 0,
        primed: bool = False,
        flushed: bool = False,
    ) -> None:
        self.analysis_buf = analysis_buf           # [512] STFT analysis ring buffer
        self.tf_caches = tf_caches                 # [[1, 16, 2, 33], [1, 16, 4, 33]]
        self.gru_states = gru_states               # [[1, 792], [1, 792]]
        self.ola_y = ola_y                         # [512] OLA weighted synthesis buffer
        self.ola_w = ola_w                         # [512] OLA squared-window buffer
        self.in_queue = in_queue                   # pending < 256-sample tail
        self.total_input_samples = total_input_samples
        self.emitted_samples = emitted_samples
        self.frames_processed = frames_processed
        self.primed = primed
        self.flushed = flushed

    def num_elements(self) -> int:
        """Total number of float32 elements stored in fixed streaming state tensors."""
        return (
            self.analysis_buf.numel()
            + sum(cache.numel() for cache in self.tf_caches)
            + sum(gru.numel() for gru in self.gru_states)
            + self.ola_y.numel()
            + self.ola_w.numel()
        )


def _as_finite_float32_1d(
    samples: np.ndarray | torch.Tensor,
    *,
    expected_length: int | None = None,
    name: str = "audio",
) -> np.ndarray:
    """Validate 1D finite floating-point samples and return a float32 NumPy view/copy."""
    if isinstance(samples, torch.Tensor):
        raw = samples.detach().cpu().numpy()
    else:
        raw = np.asarray(samples)

    if expected_length is not None:
        if raw.ndim != 1 or raw.shape != (expected_length,):
            raise ValueError(
                f"Expected 1D {name} of shape ({expected_length},), got shape {raw.shape}"
            )
    elif raw.ndim != 1:
        raise ValueError(f"Expected 1D {name}, got shape {raw.shape}")

    if not np.issubdtype(raw.dtype, np.floating):
        raise TypeError(f"Expected floating-point {name}, got dtype {raw.dtype}")

    arr = raw.astype(np.float32, copy=False)
    if arr.size > 0 and not np.isfinite(arr).all():
        raise ValueError(f"{name.capitalize()} contains NaN or infinity")
    return arr


class StreamingLBMCRN:
    """Bounded-memory causal streaming wrapper around frozen :class:`LBMCRN`.

    Each :class:`StreamingLBMCRN` instance owns an isolated :class:`StreamingState`
    and never mutates the underlying model parameters. Multiple instances can
    safely share one read-only :class:`LBMCRN` model across concurrent streams.
    """

    def __init__(self, model: LBMCRN, observation_adding: float = 0.0) -> None:
        self._observation_adding: float = validate_observation_adding(observation_adding)
        self.model = model
        self.backbone = model.backbone
        self.device = next(model.parameters()).device
        self._win = self.backbone.dsp.window.detach().to(
            device=self.device, dtype=torch.float32
        ).clone()
        self._win_sq = (self._win * self._win).clone()
        self._zero_hop = torch.zeros(HOP_SAMPLES, device=self.device, dtype=torch.float32)
        self._tf_freq_zeros: list[torch.Tensor | None] = [
            torch.zeros(
                1,
                blk.dw.conv.in_channels,
                blk.dw.pad_t + 1,
                blk.dw.pad_f,
                device=self.device,
                dtype=torch.float32,
            )
            if blk.dw.pad_f
            else None
            for blk in self.backbone.tf
        ]
        self.state = self._make_fresh_state()

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str | Path = CHECKPOINTS,
        device: str | torch.device = "cpu",
        observation_adding: float = 0.0,
    ) -> StreamingLBMCRN:
        """Load the frozen LBMCRN v1.0 checkpoint and wrap it for streaming."""
        observation_adding = validate_observation_adding(observation_adding)
        model = LBMCRN.from_pretrained(checkpoint_dir=checkpoint_dir, device=device)
        return cls(model, observation_adding=observation_adding)

    @property
    def observation_adding(self) -> float:
        """Current complex-mask Observation Adding weight in [0.0, 1.0]."""
        return self._observation_adding

    def set_observation_adding(self, observation_adding: float) -> None:
        """Update the complex-mask Observation Adding weight in [0.0, 1.0]."""
        self._observation_adding = validate_observation_adding(observation_adding)

    def _make_fresh_state(self) -> StreamingState:
        return StreamingState(
            analysis_buf=torch.zeros(N_FFT, device=self.device, dtype=torch.float32),
            tf_caches=[
                torch.zeros(
                    1,
                    blk.dw.conv.in_channels,
                    blk.dw.pad_t,
                    33,
                    device=self.device,
                    dtype=torch.float32,
                )
                for blk in self.backbone.tf
            ],
            gru_states=self.backbone.init_state(1, device=self.device),
            ola_y=torch.zeros(N_FFT, device=self.device, dtype=torch.float32),
            ola_w=torch.zeros(N_FFT, device=self.device, dtype=torch.float32),
            in_queue=np.zeros(0, dtype=np.float32),
        )

    def reset(self) -> None:
        """Clear all streaming buffers and recurrent states for a fresh utterance."""
        self.state = self._make_fresh_state()

    def state_num_elements(self) -> int:
        """Return the fixed float32 element count of the streaming state tensors."""
        return self.state.num_elements()

    def _step_stft_frame(self, frame_512: torch.Tensor) -> torch.Tensor:
        """Run one causal 512-sample STFT frame through LBMCRN and OLA synthesis."""
        spec = torch.fft.rfft(frame_512 * self._win, n=N_FFT).view(1, 1, N_FFT // 2 + 1)
        feat = features_from_spec(spec)
        x = self.backbone.bandmap.bm(feat)
        x = self.backbone.sfe(x)
        x = self.backbone.act(self.backbone.enc1(x))
        skip1 = x
        x = self.backbone.act(self.backbone.enc2(x))

        # Causal depthwise SepTF blocks using explicit torch.cat padding.
        for idx, blk in enumerate(self.backbone.tf):
            win_t = torch.cat([self.state.tf_caches[idx], x], dim=2)
            self.state.tf_caches[idx] = win_t[:, :, 1:, :].detach()
            freq_pad = self._tf_freq_zeros[idx]
            if freq_pad is not None:
                dw_in = torch.cat([freq_pad, win_t, freq_pad], dim=3)
            else:
                dw_in = win_t
            x = blk.act(x + blk.pw(blk.dw.conv(dw_in)))

        new_gru: list[torch.Tensor] = []
        for blk, st in zip(self.backbone.bottleneck, self.state.gru_states):
            x, next_st = blk(x, st)
            new_gru.append(next_st.detach())
        self.state.gru_states = new_gru

        x = self.backbone.act(self.backbone.pw1(self.backbone.up1(x)) + skip1)
        x = self.backbone.act(self.backbone.pw2(self.backbone.up2(x)))
        y = self.backbone.head(x).permute(0, 2, 3, 1)
        enh_spec = self.backbone.apply_head(
            y, spec, observation_adding=self._observation_adding
        )

        time_frame = torch.fft.irfft(enh_spec[0, 0], n=N_FFT) * self._win
        self.state.ola_y = self.state.ola_y + time_frame
        self.state.ola_w = self.state.ola_w + self._win_sq
        out_hop = self.state.ola_y[:HOP_SAMPLES] / self.state.ola_w[:HOP_SAMPLES].clamp(min=1e-8)
        self.state.ola_y = torch.cat([self.state.ola_y[HOP_SAMPLES:], self._zero_hop])
        self.state.ola_w = torch.cat([self.state.ola_w[HOP_SAMPLES:], self._zero_hop])
        self.state.frames_processed += 1
        return out_hop

    def _step_hop(self, hop_arr: np.ndarray) -> np.ndarray | None:
        """Advance the streaming engine by one validated 256-sample float32 hop."""
        if not self.state.primed:
            # Frame 0 corresponds to the 512-sample causal left-zero burn-in in CausalDsp.analysis().
            self._step_stft_frame(self.state.analysis_buf)
            self.state.primed = True

        hop_t = torch.from_numpy(hop_arr).to(device=self.device, dtype=torch.float32)
        self.state.analysis_buf = torch.cat([self.state.analysis_buf[HOP_SAMPLES:], hop_t])
        out_hop = self._step_stft_frame(self.state.analysis_buf)

        # The first two emitted OLA hops lie inside the 512-sample left-pad region.
        if self.state.frames_processed <= 2:
            return None
        return out_hop.detach().cpu().numpy()

    @torch.inference_mode()
    def process_frame(self, hop_256: np.ndarray | torch.Tensor) -> np.ndarray | None:
        """Process exactly one 256-sample (16 ms) hop.

        Returns ``None`` on the very first input hop (due to the 256-sample causal
        OLA overlap alignment) and a ``(256,)`` ``float32`` NumPy array on every
        subsequent hop. Call :meth:`flush` at end-of-stream to emit the final
        256-sample OLA tail.
        """
        if self.state.flushed:
            raise RuntimeError(
                "Cannot call process_frame() after flush(); call reset() before streaming new audio."
            )
        if self.state.in_queue.size > 0:
            raise RuntimeError(
                "Cannot call process_frame() while process_chunk() holds buffered samples; "
                "continue with process_chunk() or call flush() first."
            )
        hop_arr = _as_finite_float32_1d(hop_256, expected_length=HOP_SAMPLES, name="frame")
        self.state.total_input_samples += HOP_SAMPLES
        out = self._step_hop(hop_arr)
        if out is not None:
            self.state.emitted_samples += out.shape[0]
        return out

    @torch.inference_mode()
    def process_chunk(self, samples: np.ndarray | torch.Tensor) -> np.ndarray:
        """Process an arbitrary-length 1D audio chunk using a bounded `< 256`-sample queue.

        Returns all newly completed enhanced samples as a 1D ``float32`` NumPy array
        (possibly empty when fewer than 256 samples have accumulated or during startup
        alignment). Call :meth:`flush` at end-of-stream to drain any partial hop and
        the final OLA tail trimmed to exact total input length.
        """
        if self.state.flushed:
            raise RuntimeError(
                "Cannot call process_chunk() after flush(); call reset() before streaming new audio."
            )
        chunk = _as_finite_float32_1d(samples, name="chunk")
        if chunk.size == 0:
            return np.zeros(0, dtype=np.float32)

        self.state.total_input_samples += chunk.shape[0]
        if self.state.in_queue.size > 0:
            buf = np.concatenate([self.state.in_queue, chunk])
        else:
            buf = chunk

        out_parts: list[np.ndarray] = []
        pos = 0
        n_buf = buf.shape[0]
        while pos + HOP_SAMPLES <= n_buf:
            res = self._step_hop(buf[pos : pos + HOP_SAMPLES])
            if res is not None:
                out_parts.append(res)
            pos += HOP_SAMPLES

        self.state.in_queue = buf[pos:].copy()
        if not out_parts:
            return np.zeros(0, dtype=np.float32)
        out = np.concatenate(out_parts)
        self.state.emitted_samples += out.shape[0]
        return out

    @torch.inference_mode()
    def flush(self) -> np.ndarray:
        """Drain any buffered partial hop and the final 256-sample OLA tail.

        Output is trimmed to match the exact total number of input samples fed since
        initialization or the last :meth:`reset`. Calling :meth:`flush` a second
        time is idempotent and returns an empty ``float32`` array. Subsequent calls
        to :meth:`process_frame` or :meth:`process_chunk` raise :class:`RuntimeError`
        until :meth:`reset` is called.
        """
        if self.state.flushed:
            return np.zeros(0, dtype=np.float32)

        parts: list[np.ndarray] = []
        if self.state.in_queue.size > 0:
            padded_last = np.zeros(HOP_SAMPLES, dtype=np.float32)
            padded_last[: self.state.in_queue.size] = self.state.in_queue
            res = self._step_hop(padded_last)
            if res is not None:
                parts.append(res)
            self.state.in_queue = np.zeros(0, dtype=np.float32)

        if self.state.primed:
            tail = (
                self.state.ola_y[:HOP_SAMPLES]
                / self.state.ola_w[:HOP_SAMPLES].clamp(min=1e-8)
            ).detach().cpu().numpy()
            parts.append(tail)

        self.state.ola_y = torch.zeros(N_FFT, device=self.device, dtype=torch.float32)
        self.state.ola_w = torch.zeros(N_FFT, device=self.device, dtype=torch.float32)
        self.state.flushed = True

        if not parts:
            return np.zeros(0, dtype=np.float32)

        combined = np.concatenate(parts)
        remaining = max(0, self.state.total_input_samples - self.state.emitted_samples)
        combined = combined[:remaining]
        self.state.emitted_samples += combined.shape[0]
        return combined
