"""Regression tests for the bounded-memory LBMCRN frame streaming API.

Runnable via either:
    python -m unittest tests/test_streaming.py
    python tests/test_streaming.py
"""
from __future__ import annotations

import gc
import sys
import tracemalloc
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lbmcrn import LBMCRN  # noqa: E402
from stream import (  # noqa: E402
    HOP_SAMPLES,
    N_FFT,
    SAMPLE_RATE,
    StreamingLBMCRN,
    StreamingState,
)

EQUIV_TOL = 1e-5


def _make_speech_like_signal(n_samples: int, seed: int = 43) -> np.ndarray:
    """Broadband modulated noisy speech-like test signal (16 kHz, float32)."""
    t = np.arange(n_samples, dtype=np.float32) / float(SAMPLE_RATE)
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 2.5 * t)
    harmonic = (
        0.12 * np.sin(2.0 * np.pi * 210.0 * t)
        + 0.07 * np.sin(2.0 * np.pi * 420.0 * t + 0.4)
        + 0.05 * np.sin(2.0 * np.pi * 880.0 * t + 1.1)
        + 0.03 * np.sin(2.0 * np.pi * 2350.0 * t + 2.0)
    )
    noise = np.random.default_rng(seed).normal(0.0, 0.035, n_samples)
    return (env * harmonic + noise).astype(np.float32)


def _reference_full_file(model: LBMCRN, wav: np.ndarray) -> np.ndarray:
    """Run full-file causal LBMCRN.forward() as ground-truth reference."""
    with torch.inference_mode():
        out = model(torch.from_numpy(wav))
    return out[0].detach().cpu().numpy()


def _stream_via_frames(streamer: StreamingLBMCRN, wav: np.ndarray) -> np.ndarray:
    """Drive StreamingLBMCRN exclusively through fixed 256-sample process_frame()."""
    pad_n = ((len(wav) + HOP_SAMPLES - 1) // HOP_SAMPLES) * HOP_SAMPLES
    padded = np.pad(wav.astype(np.float32, copy=False), (0, pad_n - len(wav)))
    parts: list[np.ndarray] = []
    for pos in range(0, pad_n, HOP_SAMPLES):
        out = streamer.process_frame(padded[pos : pos + HOP_SAMPLES])
        if out is not None:
            parts.append(out)
    tail = streamer.flush()
    if len(tail) > 0:
        parts.append(tail)
    return np.concatenate(parts)[: len(wav)]


def _stream_via_chunks(
    streamer: StreamingLBMCRN,
    wav: np.ndarray,
    chunk_sizes: list[int] | None = None,
) -> np.ndarray:
    """Drive StreamingLBMCRN through process_chunk() + flush()."""
    parts: list[np.ndarray] = []
    if chunk_sizes is None:
        parts.append(streamer.process_chunk(wav))
    else:
        pos = 0
        idx = 0
        while pos < len(wav):
            sz = chunk_sizes[idx % len(chunk_sizes)]
            parts.append(streamer.process_chunk(wav[pos : pos + sz]))
            pos += sz
            idx += 1
    parts.append(streamer.flush())
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


class TestStreamingLBMCRN(unittest.TestCase):
    model: LBMCRN

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)
        cls.model = LBMCRN.from_pretrained(device="cpu")

    def test_public_constants_and_state_type(self) -> None:
        self.assertEqual(SAMPLE_RATE, 16000)
        self.assertEqual(N_FFT, 512)
        self.assertEqual(HOP_SAMPLES, 256)
        streamer = StreamingLBMCRN(self.model)
        self.assertIsInstance(streamer.state, StreamingState)
        self.assertGreater(streamer.state_num_elements(), 0)

    def test_from_pretrained_constructor(self) -> None:
        streamer = StreamingLBMCRN.from_pretrained(device="cpu")
        wav = _make_speech_like_signal(2048, seed=11)
        ref = _reference_full_file(self.model, wav)
        out = _stream_via_chunks(streamer, wav)
        self.assertEqual(out.shape, ref.shape)
        self.assertLess(float(np.max(np.abs(ref - out))), EQUIV_TOL)

    def test_long_stream_513_frames_non_hop_aligned(self) -> None:
        """513 frames (131,199 samples, intentionally non-hop-aligned tail)."""
        n_samples = 512 * HOP_SAMPLES + 127  # 131,199 samples -> 513 hops
        wav = _make_speech_like_signal(n_samples, seed=43)
        ref = _reference_full_file(self.model, wav)

        streamer = StreamingLBMCRN(self.model)
        out_chunk = _stream_via_chunks(streamer, wav)
        self.assertEqual(out_chunk.shape, ref.shape)
        diff_chunk = float(np.max(np.abs(ref - out_chunk)))
        self.assertLess(diff_chunk, EQUIV_TOL, f"Chunk 513-frame diff={diff_chunk:.3e}")

        streamer.reset()
        out_frame = _stream_via_frames(streamer, wav)
        self.assertEqual(out_frame.shape, ref.shape)
        diff_frame = float(np.max(np.abs(ref - out_frame)))
        self.assertLess(diff_frame, EQUIV_TOL, f"Frame 513-frame diff={diff_frame:.3e}")

    def test_short_and_boundary_edge_lengths(self) -> None:
        """Short and boundary lengths: (1, 127, 255, 256, 257, 512, 16000)."""
        base_wav = _make_speech_like_signal(16000, seed=7)
        streamer = StreamingLBMCRN(self.model)
        for length in (1, 127, 255, 256, 257, 512, 16000):
            with self.subTest(length=length):
                wav = base_wav[:length]
                ref = _reference_full_file(self.model, wav)

                streamer.reset()
                out = _stream_via_chunks(streamer, wav)
                self.assertEqual(out.shape, (length,))
                self.assertEqual(out.dtype, np.float32)
                diff = float(np.max(np.abs(ref - out)))
                self.assertLess(diff, EQUIV_TOL, f"length={length} diff={diff:.3e}")

                streamer.reset()
                out_f = _stream_via_frames(streamer, wav)
                self.assertEqual(out_f.shape, (length,))
                diff_f = float(np.max(np.abs(ref - out_f)))
                self.assertLess(diff_f, EQUIV_TOL, f"frame length={length} diff={diff_f:.3e}")

    def test_variable_arbitrary_chunk_sizes(self) -> None:
        """Variable chunk sizes [1, 73, 160, 256, 300, 513, 1000] match full-file."""
        wav = _make_speech_like_signal(8192 + 99, seed=19)
        ref = _reference_full_file(self.model, wav)
        streamer = StreamingLBMCRN(self.model)
        chunk_sizes = [1, 73, 160, 256, 300, 513, 1000]
        out = _stream_via_chunks(streamer, wav, chunk_sizes=chunk_sizes)
        self.assertEqual(out.shape, ref.shape)
        diff = float(np.max(np.abs(ref - out)))
        self.assertLess(diff, EQUIV_TOL, f"Variable chunk diff={diff:.3e}")

    def test_reset_after_flush_utterance_to_utterance(self) -> None:
        """Utterance-to-utterance reset() after flush() matches standalone inference."""
        wav1 = _make_speech_like_signal(6000, seed=101)
        wav2 = _make_speech_like_signal(5321, seed=202)
        ref1 = _reference_full_file(self.model, wav1)
        ref2 = _reference_full_file(self.model, wav2)

        streamer = StreamingLBMCRN(self.model)
        out1 = _stream_via_chunks(streamer, wav1)
        self.assertLess(float(np.max(np.abs(ref1 - out1))), EQUIV_TOL)

        streamer.reset()
        out2 = _stream_via_chunks(streamer, wav2)
        self.assertEqual(out2.shape, ref2.shape)
        diff2 = float(np.max(np.abs(ref2 - out2)))
        self.assertLess(diff2, EQUIV_TOL, f"Post-flush reset diff={diff2:.3e}")

    def test_mid_stream_reset_without_flush(self) -> None:
        """Mid-stream reset() after 50 frames WITHOUT flush() matches standalone."""
        wav1 = _make_speech_like_signal(60 * HOP_SAMPLES, seed=303)
        wav2 = _make_speech_like_signal(8192, seed=404)
        ref2 = _reference_full_file(self.model, wav2)

        streamer = StreamingLBMCRN(self.model)
        for idx in range(50):
            _ = streamer.process_frame(wav1[idx * HOP_SAMPLES : (idx + 1) * HOP_SAMPLES])

        # Reset mid-stream without calling flush()
        streamer.reset()
        out2 = _stream_via_chunks(streamer, wav2)
        self.assertEqual(out2.shape, ref2.shape)
        diff = float(np.max(np.abs(ref2 - out2)))
        self.assertLess(diff, EQUIV_TOL, f"Mid-stream reset diff={diff:.3e}")

    def test_flush_semantics_and_post_flush_guard(self) -> None:
        """Verify partial-hop + OLA tail drain, idempotency, and post-flush RuntimeError."""
        wav = _make_speech_like_signal(3 * HOP_SAMPLES + 77, seed=55)
        ref = _reference_full_file(self.model, wav)

        streamer = StreamingLBMCRN(self.model)
        main_out = streamer.process_chunk(wav)
        # 3 full hops fed -> frame 0 (prime) + hop 1 produce no output, hops 2 & 3 emit 2*256=512 samples
        self.assertEqual(len(main_out), 2 * HOP_SAMPLES)

        tail = streamer.flush()
        # Remaining samples = 3*256 + 77 - 512 = 333 samples (256 from hop 3 + 77 from partial hop 4)
        self.assertEqual(len(tail), len(wav) - len(main_out))
        combined = np.concatenate([main_out, tail])
        self.assertEqual(combined.shape, ref.shape)
        self.assertLess(float(np.max(np.abs(ref - combined))), EQUIV_TOL)

        # Calling flush() a second time is idempotent and returns an empty float32 array
        second_flush = streamer.flush()
        self.assertEqual(second_flush.shape, (0,))
        self.assertEqual(second_flush.dtype, np.float32)

        # Calling process_frame() or process_chunk() after flush() without reset() MUST raise RuntimeError
        with self.assertRaises(RuntimeError):
            streamer.process_frame(np.zeros(HOP_SAMPLES, dtype=np.float32))
        with self.assertRaises(RuntimeError):
            streamer.process_chunk(np.zeros(128, dtype=np.float32))

        # After reset(), streaming works again cleanly
        streamer.reset()
        out_again = _stream_via_chunks(streamer, wav)
        self.assertLess(float(np.max(np.abs(ref - out_again))), EQUIV_TOL)

    def test_multi_instance_interleaved_isolation(self) -> None:
        """Two independent instances processing interleaved streams share zero state."""
        wav_a = _make_speech_like_signal(5000, seed=1)
        wav_b = _make_speech_like_signal(5000, seed=2) * 1.7
        ref_a = _reference_full_file(self.model, wav_a)
        ref_b = _reference_full_file(self.model, wav_b)

        inst_a = StreamingLBMCRN(self.model)
        inst_b = StreamingLBMCRN(self.model)

        parts_a: list[np.ndarray] = []
        parts_b: list[np.ndarray] = []
        step = 173
        for pos in range(0, len(wav_a), step):
            parts_a.append(inst_a.process_chunk(wav_a[pos : pos + step]))
            parts_b.append(inst_b.process_chunk(wav_b[pos : pos + step]))
        parts_a.append(inst_a.flush())
        parts_b.append(inst_b.flush())

        out_a = np.concatenate(parts_a)
        out_b = np.concatenate(parts_b)
        self.assertLess(float(np.max(np.abs(ref_a - out_a))), EQUIV_TOL)
        self.assertLess(float(np.max(np.abs(ref_b - out_b))), EQUIV_TOL)

    def test_bounded_o1_memory_steady_state(self) -> None:
        """Constant state element count and < 64 KB steady-state heap delta across frames 100..500."""
        streamer = StreamingLBMCRN(self.model)
        elems_init = streamer.state_num_elements()
        hop = np.random.default_rng(123).normal(0.0, 0.05, HOP_SAMPLES).astype(np.float32)

        for _ in range(100):
            _ = streamer.process_frame(hop)
        elems_100 = streamer.state_num_elements()
        self.assertEqual(elems_init, elems_100)

        gc.collect()
        tracemalloc.start()
        try:
            snap_100 = tracemalloc.take_snapshot()
            for _ in range(100, 500):
                _ = streamer.process_frame(hop)
            gc.collect()
            snap_500 = tracemalloc.take_snapshot()
        finally:
            tracemalloc.stop()

        elems_500 = streamer.state_num_elements()
        self.assertEqual(elems_100, elems_500)

        growth_bytes = sum(
            stat.size_diff
            for stat in snap_500.compare_to(snap_100, "filename")
            if stat.size_diff > 0
        )
        growth_kb = growth_bytes / 1024.0
        self.assertLess(
            growth_kb,
            64.0,
            f"Steady-state heap grew by {growth_kb:.2f} KB across frames 100..500",
        )

    def test_negative_naive_chunking_and_missing_reset_diverge(self) -> None:
        """Failure-detection proof: naive 256-sample chunking and missing reset() diverge."""
        wav = _make_speech_like_signal(32 * HOP_SAMPLES, seed=77)
        ref = _reference_full_file(self.model, wav)

        # 1. Naive chunking via full-file LBMCRN.forward() on 256-sample chunks MUST diverge (> 1e-2)
        naive_parts: list[np.ndarray] = []
        with torch.inference_mode():
            for pos in range(0, len(wav), HOP_SAMPLES):
                chunk = wav[pos : pos + HOP_SAMPLES]
                naive_parts.append(self.model(torch.from_numpy(chunk))[0].cpu().numpy())
        naive_out = np.concatenate(naive_parts)
        naive_diff = float(np.max(np.abs(ref - naive_out)))
        self.assertGreater(
            naive_diff,
            1e-2,
            f"Expected naive chunking to diverge > 1e-2, got {naive_diff:.3e}",
        )

        # 2. Forgetting reset() between utterances MUST diverge (> 1e-3)
        wav_next = _make_speech_like_signal(32 * HOP_SAMPLES, seed=88)
        ref_next = _reference_full_file(self.model, wav_next)

        streamer = StreamingLBMCRN(self.model)
        _ = streamer.process_chunk(wav)
        # Intentionally omit reset() and feed wav_next into dirty state
        dirty_out = np.concatenate([streamer.process_chunk(wav_next), streamer.flush()])
        dirty_tail = dirty_out[-len(wav_next) :]
        no_reset_diff = float(np.max(np.abs(ref_next - dirty_tail)))
        self.assertGreater(
            no_reset_diff,
            1e-3,
            f"Expected missing reset() to diverge > 1e-3, got {no_reset_diff:.3e}",
        )

    def test_input_validation(self) -> None:
        """Reject malformed shapes, non-finite inputs, and misaligned frame/chunk mixing."""
        streamer = StreamingLBMCRN(self.model)

        with self.assertRaises(ValueError):
            streamer.process_frame(np.zeros(128, dtype=np.float32))
        with self.assertRaises(ValueError):
            streamer.process_frame(np.zeros((1, HOP_SAMPLES), dtype=np.float32))
        with self.assertRaises(ValueError):
            bad = np.zeros(HOP_SAMPLES, dtype=np.float32)
            bad[10] = np.nan
            streamer.process_frame(bad)
        with self.assertRaises(ValueError):
            bad_inf = np.zeros(HOP_SAMPLES, dtype=np.float32)
            bad_inf[0] = np.inf
            streamer.process_frame(bad_inf)

        with self.assertRaises(ValueError):
            streamer.process_chunk(np.zeros((2, 256), dtype=np.float32))
        with self.assertRaises(ValueError):
            bad_chunk = np.array([0.0, float("nan"), 0.1], dtype=np.float32)
            streamer.process_chunk(bad_chunk)

        # Empty chunk is a valid no-op
        empty_out = streamer.process_chunk(np.zeros(0, dtype=np.float32))
        self.assertEqual(empty_out.shape, (0,))
        self.assertEqual(empty_out.dtype, np.float32)

        # Buffered partial hop in process_chunk blocks raw process_frame
        _ = streamer.process_chunk(np.zeros(100, dtype=np.float32))
        with self.assertRaises(RuntimeError):
            streamer.process_frame(np.zeros(HOP_SAMPLES, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
