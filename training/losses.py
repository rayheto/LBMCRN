"""Masked speech-enhancement training losses and supervision-activity guards."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SAMPLE_RATE = 16000
TRAIN_BURN_IN_SAMPLES = 9600   # 0.6 s at 16 kHz
TRAIN_TAIL_EXCLUDE = 480       # 30 ms training tail exclusion
LOW_SNR_THRESHOLD_DB = 6.0
LOW_SNR_MIN_TARGET_RMS = 1e-5
MIN_VALID_SAMPLES = 256
_STFT_EPS = 1e-8


def validate_train_mask(burn_in_samples: int, tail_exclude_samples: int) -> None:
    """Enforce the strict 0.6 s (9600) burn-in and 480-sample tail training mask."""
    if isinstance(burn_in_samples, bool) or not isinstance(burn_in_samples, int):
        raise ValueError(f"burn_in_samples must be an int, got {burn_in_samples!r}")
    if isinstance(tail_exclude_samples, bool) or not isinstance(tail_exclude_samples, int):
        raise ValueError(f"tail_exclude_samples must be an int, got {tail_exclude_samples!r}")
    if burn_in_samples != TRAIN_BURN_IN_SAMPLES or tail_exclude_samples != TRAIN_TAIL_EXCLUDE:
        raise ValueError(
            "Mask-contract violation: training requires "
            f"burn_in_samples={TRAIN_BURN_IN_SAMPLES} and "
            f"tail_exclude_samples={TRAIN_TAIL_EXCLUDE}, "
            f"got ({burn_in_samples}, {tail_exclude_samples})"
        )


def _stft_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Causal-safe uncentered STFT magnitude + complex loss with smooth zero-safe magnitude."""
    length = int(pred.shape[-1])
    n_fft = 512 if length >= 512 else 256
    hop = n_fft // 2
    window = torch.hann_window(n_fft, device=pred.device, dtype=pred.dtype)
    pred_stft = torch.stft(
        pred,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=window,
        center=False,
        return_complex=True,
    )
    tgt_stft = torch.stft(
        target,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=window,
        center=False,
        return_complex=True,
    )
    pred_ri = torch.view_as_real(pred_stft)
    tgt_ri = torch.view_as_real(tgt_stft)
    pred_mag = torch.sqrt(pred_ri[..., 0] ** 2 + pred_ri[..., 1] ** 2 + _STFT_EPS)
    tgt_mag = torch.sqrt(tgt_ri[..., 0] ** 2 + tgt_ri[..., 1] ** 2 + _STFT_EPS)

    mag_loss = torch.mean(torch.abs(torch.log1p(pred_mag) - torch.log1p(tgt_mag)))
    complex_loss = torch.mean((pred_ri - tgt_ri) ** 2)
    return mag_loss + complex_loss


def _pair_term_loss(
    valid_pred: torch.Tensor,
    valid_tgt: torch.Tensor,
    *,
    stft_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    time_mse = torch.mean((valid_pred - valid_tgt) ** 2)
    time_l1 = torch.mean(torch.abs(valid_pred - valid_tgt))
    time_loss = time_mse + 0.1 * time_l1
    if stft_weight > 0.0:
        spec_loss = _stft_loss(valid_pred, valid_tgt)
    else:
        spec_loss = torch.zeros((), device=valid_pred.device, dtype=valid_pred.dtype)
    return time_loss + stft_weight * spec_loss, time_loss, spec_loss


def compute_masked_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    snrs_db: Sequence[float | None],
    *,
    burn_in_samples: int = TRAIN_BURN_IN_SAMPLES,
    tail_exclude_samples: int = TRAIN_TAIL_EXCLUDE,
    low_snr_weight: float = 0.5,
    stft_weight: float = 0.25,
    low_snr_threshold_db: float = LOW_SNR_THRESHOLD_DB,
    min_target_rms: float = LOW_SNR_MIN_TARGET_RMS,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute masked multi-term speech-enhancement loss and mandatory active-unit counts.

    Applies strict 0.6 s (9600-sample) burn-in exclusion and 480-sample tail exclusion,
    combines time-domain and uncentered STFT terms, and adds a dedicated low-SNR (< 6 dB)
    supervision term with explicit unit accounting.
    """
    validate_train_mask(burn_in_samples, tail_exclude_samples)

    if pred.ndim != 2 or target.ndim != 2:
        raise ValueError(
            f"Expected 2D [batch, samples] tensors, got pred={tuple(pred.shape)}, target={tuple(target.shape)}"
        )
    if pred.shape != target.shape:
        raise ValueError(
            f"Shape mismatch: pred={tuple(pred.shape)} != target={tuple(target.shape)}"
        )
    if len(snrs_db) != int(pred.shape[0]):
        raise ValueError(
            f"snrs_db length {len(snrs_db)} does not match batch size {int(pred.shape[0])}"
        )

    min_len = burn_in_samples + tail_exclude_samples + MIN_VALID_SAMPLES
    if int(pred.shape[-1]) < min_len:
        raise ValueError(
            f"Sequence length {int(pred.shape[-1])} too short for training mask; "
            f"need at least {min_len} samples ({burn_in_samples} burn-in + "
            f"{tail_exclude_samples} tail + {MIN_VALID_SAMPLES} valid)"
        )

    valid_pred = pred[:, burn_in_samples:-tail_exclude_samples]
    valid_tgt = target[:, burn_in_samples:-tail_exclude_samples]

    base_loss, base_time_loss, base_spec_loss = _pair_term_loss(
        valid_pred, valid_tgt, stft_weight=stft_weight
    )

    low_snr_idxs: list[int] = []
    for idx, val in enumerate(snrs_db):
        if val is None:
            continue
        fval = float(val)
        if math.isfinite(fval) and fval < low_snr_threshold_db:
            tgt_rms = float(
                torch.sqrt(torch.mean(valid_tgt[idx].detach().float() ** 2)).item()
            )
            if tgt_rms > min_target_rms:
                low_snr_idxs.append(idx)

    if low_snr_idxs and low_snr_weight > 0.0:
        low_loss, _, _ = _pair_term_loss(
            valid_pred[low_snr_idxs],
            valid_tgt[low_snr_idxs],
            stft_weight=stft_weight,
        )
        total_loss = base_loss + low_snr_weight * low_loss
        low_loss_val = float(low_loss.detach().item())
    else:
        total_loss = base_loss
        low_loss_val = 0.0

    valid_samples = int(valid_pred.shape[-1])
    active_units: dict[str, Any] = {
        "total_units": int(len(snrs_db)),
        "low_snr_active_units": int(len(low_snr_idxs)),
        "valid_samples_per_item": valid_samples,
        "active_samples": int(valid_pred.numel()),
        "low_snr_active_samples": int(len(low_snr_idxs) * valid_samples),
        "base_loss": float(base_loss.detach().item()),
        "time_loss": float(base_time_loss.detach().item()),
        "spectral_loss": float(base_spec_loss.detach().item()),
        "low_snr_loss": low_loss_val,
    }
    return total_loss, active_units


def verify_supervision_activity(
    step_logs: Sequence[dict[str, Any]],
    *,
    min_low_snr_units: int = 1,
) -> dict[str, int]:
    """Fail closed when low-SNR supervision units never fire across a training window."""
    if not step_logs:
        raise ValueError("Empty-gradient guard triggered: no training steps logged")

    total_units = 0
    total_low_snr = 0
    for entry in step_logs:
        units = entry.get("active_units", entry)
        total_units += int(units.get("total_units", 0))
        total_low_snr += int(units.get("low_snr_active_units", 0))

    if total_units <= 0:
        raise ValueError("Empty-gradient guard triggered: total_units == 0 across all steps")
    if total_low_snr < min_low_snr_units:
        raise ValueError(
            "Empty-gradient guard triggered: "
            f"low_snr_active_units == {total_low_snr} (< {min_low_snr_units}) "
            f"across {len(step_logs)} step(s)"
        )
    return {
        "steps": len(step_logs),
        "total_units": total_units,
        "low_snr_active_units": total_low_snr,
    }


AB_SDR_SUPPORTED_FILTER_LENGTHS = (1, 2)
ASR_SE_ACTIVE_SCENARIOS = ("noisy", "pause_onset", "reverb", "clean")
ASR_SE_AB_SDR_SCENARIOS = ("noisy", "pause_onset", "reverb")
ASR_SE_NOISE_ONLY_SCENARIO = "noise_only"
ASR_SE_VALID_SCENARIOS = ASR_SE_ACTIVE_SCENARIOS + (ASR_SE_NOISE_ONLY_SCENARIO,)

DEFAULT_ASR_SE_CONFIG: dict[str, Any] = {
    "reverb_target_mode": "rev_speech",
    "ab_sdr_filter_length": 2,
    "alpha_default": 2.0,
    "alpha_low_snr": 2.5,
    "low_snr_threshold_db": LOW_SNR_THRESHOLD_DB,
    "scale_weight": 0.05,
    "fbank_weight": 0.2,
    "clean_id_weight": 2.0,
    "clean_mask_weight": 0.0,
    "noise_only_weight": 0.2,
    "noise_floor_db": -35.0,
    "ab_sdr_eps": 1e-8,
}


def _causal_delay_basis(x: torch.Tensor, filter_length: int) -> torch.Tensor:
    """Return ``[T + filter_length - 1, filter_length]`` causal delayed columns.

    Column ``k`` contains ``x`` in rows ``[k, k + T)``, matching the explicit padded
    basis used by ``evaluation.metrics._block_toeplitz`` (the Gram is formed over the
    full convolution length; the projected output is truncated back to ``T``).
    """
    length = int(x.shape[0])
    padded = length + int(filter_length) - 1
    columns: list[torch.Tensor] = []
    for delay in range(int(filter_length)):
        column = torch.zeros(padded, dtype=x.dtype, device=x.device)
        column[delay : delay + length] = x
        columns.append(column)
    return torch.stack(columns, dim=1)


def _project_onto_causal_basis(
    estimate: torch.Tensor, basis: torch.Tensor, ridge_eps: float
) -> torch.Tensor:
    """Least-squares causal FIR projection with adaptive diagonal ridge."""
    output_length = int(estimate.shape[0])
    gram = basis.transpose(0, 1) @ basis
    dim = int(gram.shape[0])
    if ridge_eps > 0.0:
        diag_mean = torch.diagonal(gram).mean().clamp_min(1.0)
        eye = torch.eye(dim, dtype=gram.dtype, device=gram.device)
        gram = gram + (float(ridge_eps) * diag_mean) * eye
    rhs = basis[:output_length].transpose(0, 1) @ estimate
    taps = torch.linalg.solve(gram, rhs)
    return (basis @ taps)[:output_length]


def compute_ab_sdr_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    noise: torch.Tensor | None,
    interf: torch.Tensor | None = None,
    alpha: float | torch.Tensor = 2.0,
    filter_length: int = 2,
    eps: float = 1e-8,
    apply_train_mask: bool = True,
) -> torch.Tensor:
    """Differentiable scene-aware AB-SDR loss (arXiv:2404.14860v1, Eq. 18).

    ``pred``, ``target``, ``noise`` and ``interf`` are ``[batch, samples]`` tensors.
    When ``apply_train_mask`` is true the full waveforms are sliced internally to the
    strict ``[9600:-480]`` supervision region; pass ``False`` when the caller has
    already sliced them (as :class:`ASRSELoss` does).

    ``alpha`` weights the artifact residual and may be a scalar or a per-item
    ``[batch]`` tensor (SNR-stratified artifact weighting). The returned value is the
    per-item mean ``-10 log10((||s_target||^2 + eps) /
    ||e_interf + e_noise + alpha * e_artif||^2 + eps)``, i.e. Eq. (18) of
    arXiv:2404.14860v1 with the artifact scaled inside the L2 norm (so its energy
    contribution grows as ``alpha^2``).

    With ``alpha == 1.0`` and matching ``eps``, this matches
    ``-evaluation.metrics.compute_orthogonal_decomposition(...)['sdr_db']``.
    """
    if int(filter_length) not in AB_SDR_SUPPORTED_FILTER_LENGTHS:
        raise ValueError(
            f"filter_length must be one of {AB_SDR_SUPPORTED_FILTER_LENGTHS}, "
            f"got {filter_length!r}"
        )
    if pred.ndim != 2 or target.ndim != 2:
        raise ValueError(
            f"Expected 2D [batch, samples] tensors, got pred={tuple(pred.shape)}, "
            f"target={tuple(target.shape)}"
        )
    if pred.shape != target.shape:
        raise ValueError(
            f"Shape mismatch: pred={tuple(pred.shape)} != target={tuple(target.shape)}"
        )
    batch = int(pred.shape[0])
    if noise is not None and noise.shape != pred.shape:
        raise ValueError(
            f"Shape mismatch: noise={tuple(noise.shape)} != pred={tuple(pred.shape)}"
        )
    if interf is not None and interf.shape != pred.shape:
        raise ValueError(
            f"Shape mismatch: interf={tuple(interf.shape)} != pred={tuple(pred.shape)}"
        )
    eps = float(eps)
    if eps < 0.0:
        raise ValueError(f"eps must be non-negative, got {eps}")

    if apply_train_mask:
        validate_train_mask(TRAIN_BURN_IN_SAMPLES, TRAIN_TAIL_EXCLUDE)
        min_len = TRAIN_BURN_IN_SAMPLES + TRAIN_TAIL_EXCLUDE + MIN_VALID_SAMPLES
        if int(pred.shape[-1]) < min_len:
            raise ValueError(
                f"Sequence length {int(pred.shape[-1])} too short for AB-SDR mask; "
                f"need at least {min_len} samples"
            )
        valid = slice(TRAIN_BURN_IN_SAMPLES, int(pred.shape[-1]) - TRAIN_TAIL_EXCLUDE)
        pred = pred[:, valid]
        target = target[:, valid]
        noise = noise[:, valid] if noise is not None else None
        interf = interf[:, valid] if interf is not None else None

    if isinstance(alpha, torch.Tensor):
        if alpha.ndim == 0:
            alpha_values = [float(alpha.detach().item())] * batch
        elif alpha.numel() == batch:
            alpha_values = [float(v) for v in alpha.detach().reshape(-1).tolist()]
        else:
            raise ValueError(
                f"alpha tensor must be scalar or have batch size {batch}, got {tuple(alpha.shape)}"
            )
    else:
        alpha_values = [float(alpha)] * batch
    if any(a < 0.0 for a in alpha_values):
        raise ValueError(f"alpha must be non-negative, got {alpha_values}")

    pred64 = pred.to(torch.float64)
    target64 = target.to(torch.float64)
    noise64 = noise.to(torch.float64) if noise is not None else None
    interf64 = interf.to(torch.float64) if interf is not None else None

    losses: list[torch.Tensor] = []
    for idx in range(batch):
        est = pred64[idx]
        ref_target = target64[idx]
        ref_interf = interf64[idx] if interf64 is not None else None
        ref_noise = noise64[idx] if noise64 is not None else None

        has_interf = ref_interf is not None and float(
            ref_interf.pow(2).sum().detach().item()
        ) > 0.0
        has_noise = ref_noise is not None and float(
            ref_noise.pow(2).sum().detach().item()
        ) > 0.0

        basis_s = _causal_delay_basis(ref_target, filter_length)
        projected_s = _project_onto_causal_basis(est, basis_s, eps)
        if has_interf:
            assert ref_interf is not None
            basis_si = torch.cat(
                [basis_s, _causal_delay_basis(ref_interf, filter_length)], dim=1
            )
            projected_si = _project_onto_causal_basis(est, basis_si, eps)
        else:
            projected_si = projected_s
            basis_si = basis_s
        if has_noise:
            assert ref_noise is not None
            basis_all = torch.cat(
                [basis_si, _causal_delay_basis(ref_noise, filter_length)], dim=1
            )
            projected_all = _project_onto_causal_basis(est, basis_all, eps)
        else:
            projected_all = projected_si

        e_interf_vec = projected_si - projected_s
        e_noise_vec = projected_all - projected_si
        e_artif_vec = est - projected_all
        numerator = projected_s.pow(2).sum() + eps
        denominator = (
            e_interf_vec + e_noise_vec + alpha_values[idx] * e_artif_vec
        ).pow(2).sum() + eps
        losses.append(-10.0 * torch.log10(numerator / denominator))

    return torch.stack(losses).mean().to(pred.dtype)


def _hz_to_mel(freq_hz: float) -> float:
    return 2595.0 * math.log10(1.0 + float(freq_hz) / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (float(mel) / 2595.0) - 1.0)


def _build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float,
    f_max: float,
) -> np.ndarray:
    """Build a triangular HTK-style mel filterbank ``[n_mels, n_fft//2+1]``."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, float(sample_rate) / 2.0, n_freqs, dtype=np.float64)
    mel_min = _hz_to_mel(f_min)
    mel_max = _hz_to_mel(f_max)
    mel_points = np.linspace(mel_min, mel_max, int(n_mels) + 2, dtype=np.float64)
    hz_points = np.array([_mel_to_hz(m) for m in mel_points], dtype=np.float64)
    filters = np.zeros((int(n_mels), n_freqs), dtype=np.float64)
    for m in range(int(n_mels)):
        lower, center, upper = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        rising = np.zeros_like(fft_freqs)
        falling = np.zeros_like(fft_freqs)
        if center > lower:
            rising = (fft_freqs - lower) / (center - lower)
        if upper > center:
            falling = (upper - fft_freqs) / (upper - center)
        filters[m] = np.maximum(0.0, np.minimum(rising, falling))
    return filters.astype(np.float32)


class LogMelFbankLoss(torch.nn.Module):
    """Log-mel L1 loss with no ``torchaudio`` runtime dependency.

    16 kHz, 512-point FFT, 400-sample (25 ms) Hann window, 160-sample (10 ms) hop,
    80 mel bins from 0 to 8 kHz, power spectrum, ``log(clamp(mel, min=1e-6))``.
    """

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        f_min: float = 0.0,
        f_max: float = 8000.0,
        log_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if int(sample_rate) <= 0 or int(n_fft) <= 0 or int(n_mels) <= 0:
            raise ValueError("sample_rate, n_fft and n_mels must be positive")
        if not (0 <= int(win_length) <= int(n_fft)):
            raise ValueError(f"win_length must be in [0, n_fft], got {win_length}")
        if int(hop_length) <= 0:
            raise ValueError(f"hop_length must be positive, got {hop_length}")
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        self.log_eps = float(log_eps)
        filterbank = _build_mel_filterbank(
            self.sample_rate, self.n_fft, self.n_mels, self.f_min, self.f_max
        )
        self.register_buffer(
            "mel_filterbank", torch.from_numpy(filterbank), persistent=False
        )

    def _log_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 2:
            raise ValueError(
                f"Expected [batch, samples] or [samples], got {tuple(waveform.shape)}"
            )
        if int(waveform.shape[-1]) < self.n_fft:
            waveform = F.pad(waveform, (0, self.n_fft - int(waveform.shape[-1])))
        window = torch.hann_window(
            self.win_length, device=waveform.device, dtype=waveform.dtype
        )
        spectrum = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            center=False,
            return_complex=True,
        )
        power = spectrum.real.pow(2) + spectrum.imag.pow(2)
        filterbank = self.mel_filterbank.to(
            device=waveform.device, dtype=waveform.dtype
        )
        mel = torch.matmul(filterbank, power)
        return torch.log(mel.clamp_min(self.log_eps))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(
                f"Shape mismatch: pred={tuple(pred.shape)} != target={tuple(target.shape)}"
            )
        return torch.mean(torch.abs(self._log_mel(pred) - self._log_mel(target)))


class ASRSELoss(torch.nn.Module):
    """Scene-aware ASR speech-enhancement objective for LBMCRN finetuning.

    Routes each sample by scenario:

    * ``noisy`` / ``pause_onset``: 2-subspace AB-SDR against ``clean`` and ``noise``.
    * ``reverb``: ``rev_speech`` mode uses 2-subspace AB-SDR against ``rev_speech`` and
      ``noise``; ``early_50ms`` mode uses 3-subspace AB-SDR with ``early_rev_speech``
      as target, ``late_rev_speech`` as interference and ``noise`` as noise.
    * ``clean``: paired waveform + STFT fidelity only (AB-SDR skipped; singular Gram).
    * ``noise_only``: bounded smooth energy-attenuation loss (AB-SDR skipped).

    Time-domain scale anchoring and log-mel terms are applied to every active speech
    scenario. ``alpha`` is raised for low-SNR items to down-weight artifact residual.
    """

    def __init__(self, config: dict[str, Any] | None = None, **overrides: Any) -> None:
        super().__init__()
        cfg = dict(DEFAULT_ASR_SE_CONFIG)
        if config is not None:
            if not isinstance(config, dict):
                raise ValueError("ASRSELoss config must be a dict")
            cfg.update(config)
        cfg.update(overrides)

        mode = str(cfg["reverb_target_mode"])
        if mode not in ("rev_speech", "early_50ms"):
            raise ValueError(
                f"reverb_target_mode must be 'rev_speech' or 'early_50ms', got {mode!r}"
            )
        filter_length = int(cfg["ab_sdr_filter_length"])
        if filter_length not in AB_SDR_SUPPORTED_FILTER_LENGTHS:
            raise ValueError(
                f"ab_sdr_filter_length must be one of {AB_SDR_SUPPORTED_FILTER_LENGTHS}, "
                f"got {filter_length!r}"
            )
        for key in (
            "alpha_default",
            "alpha_low_snr",
            "scale_weight",
            "fbank_weight",
            "clean_id_weight",
            "clean_mask_weight",
            "noise_only_weight",
        ):
            if float(cfg[key]) < 0.0:
                raise ValueError(f"{key} must be non-negative, got {cfg[key]}")
        if float(cfg["ab_sdr_eps"]) < 0.0:
            raise ValueError(f"ab_sdr_eps must be non-negative, got {cfg['ab_sdr_eps']}")

        self.reverb_target_mode = mode
        self.ab_sdr_filter_length = filter_length
        self.alpha_default = float(cfg["alpha_default"])
        self.alpha_low_snr = float(cfg["alpha_low_snr"])
        self.low_snr_threshold_db = float(cfg["low_snr_threshold_db"])
        self.scale_weight = float(cfg["scale_weight"])
        self.fbank_weight = float(cfg["fbank_weight"])
        self.clean_id_weight = float(cfg["clean_id_weight"])
        self.clean_mask_weight = float(cfg["clean_mask_weight"])
        self.noise_only_weight = float(cfg["noise_only_weight"])
        self.noise_floor_db = float(cfg["noise_floor_db"])
        self.ab_sdr_eps = float(cfg["ab_sdr_eps"])
        self.fbank = LogMelFbankLoss()

    @staticmethod
    def _rms(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        return torch.sqrt(torch.mean(x.pow(2), dim=-1) + eps)

    def forward(
        self,
        pred: torch.Tensor,
        batch: dict[str, Any],
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if pred.ndim != 2:
            raise ValueError(
                f"Expected pred [batch, samples], got {tuple(pred.shape)}"
            )
        batch_size, total = int(pred.shape[0]), int(pred.shape[-1])
        min_len = TRAIN_BURN_IN_SAMPLES + TRAIN_TAIL_EXCLUDE + MIN_VALID_SAMPLES
        if total < min_len:
            raise ValueError(
                f"Sequence length {total} too short for ASR-SE loss; need at least {min_len}"
            )
        scenarios = [str(s) for s in batch.get("scenario", ["unknown"] * batch_size)]
        if len(scenarios) != batch_size:
            raise ValueError(
                f"scenario length {len(scenarios)} does not match batch size {batch_size}"
            )
        snrs_raw = batch.get("snr_db")
        if snrs_raw is None:
            snrs = [float("nan")] * batch_size
        else:
            snrs = [float(v) for v in snrs_raw]

        def _tensor(name: str) -> torch.Tensor:
            if name not in batch:
                raise ValueError(f"ASRSELoss batch is missing required key {name!r}")
            value = batch[name]
            if not isinstance(value, torch.Tensor):
                value = torch.as_tensor(value, dtype=pred.dtype, device=pred.device)
            return value.to(device=pred.device, dtype=pred.dtype)

        valid = slice(TRAIN_BURN_IN_SAMPLES, total - TRAIN_TAIL_EXCLUDE)
        pred_v = pred[:, valid]
        pred_loss = pred_v.float()
        clean_v = _tensor("clean")[:, valid]
        noise_v = _tensor("noise")[:, valid]
        rev_v = _tensor("rev_speech")[:, valid]
        early_v = _tensor("early_rev_speech")[:, valid]
        late_v = _tensor("late_rev_speech")[:, valid]
        mix_tensor = batch.get("mix")
        mix_v = (
            _tensor("mix")[:, valid]
            if mix_tensor is not None
            else noise_v
        )

        active_idx = [
            i for i, s in enumerate(scenarios) if s in ASR_SE_ACTIVE_SCENARIOS
        ]
        ab_idx = [i for i, s in enumerate(scenarios) if s in ASR_SE_AB_SDR_SCENARIOS]
        reverb_idx = [i for i, s in enumerate(scenarios) if s == "reverb"]
        clean_idx = [i for i, s in enumerate(scenarios) if s == "clean"]
        noise_only_idx = [
            i for i, s in enumerate(scenarios) if s == ASR_SE_NOISE_ONLY_SCENARIO
        ]

        zero = torch.zeros((), device=pred.device, dtype=pred_loss.dtype)
        total_loss = zero

        # Reference streams per scenario / reverb target mode.
        reference = clean_v.clone()
        if reverb_idx:
            if self.reverb_target_mode == "early_50ms":
                reference[reverb_idx] = early_v[reverb_idx]
            else:
                reference[reverb_idx] = rev_v[reverb_idx]

        stats: dict[str, Any] = {
            "total_units": batch_size,
            "low_snr_active_units": 0,
            "num_active": len(active_idx),
            "num_noisy": sum(1 for s in scenarios if s == "noisy"),
            "num_pause_onset": sum(1 for s in scenarios if s == "pause_onset"),
            "num_reverb": len(reverb_idx),
            "num_clean": len(clean_idx),
            "num_noise_only": len(noise_only_idx),
            "ab_sdr": 0.0,
            "scale": 0.0,
            "fbank": 0.0,
            "clean_id": 0.0,
            "clean_mask": 0.0,
            "noise_only": 0.0,
        }

        # 1) Scene-aware AB-SDR on noisy / pause_onset / reverb.
        if ab_idx and self.ab_sdr_filter_length in AB_SDR_SUPPORTED_FILTER_LENGTHS:
            ab_target = clean_v[ab_idx].clone()
            ab_interf = torch.zeros_like(ab_target)
            for row, orig in enumerate(ab_idx):
                if scenarios[orig] == "reverb":
                    if self.reverb_target_mode == "early_50ms":
                        ab_target[row] = early_v[orig]
                        ab_interf[row] = late_v[orig]
                    else:
                        ab_target[row] = rev_v[orig]
            ab_noise = noise_v[ab_idx]
            alpha_values = []
            for orig in ab_idx:
                snr = snrs[orig]
                use_low = math.isfinite(snr) and snr < self.low_snr_threshold_db
                alpha_values.append(self.alpha_low_snr if use_low else self.alpha_default)
                if use_low:
                    stats["low_snr_active_units"] += 1
            alpha_tensor = torch.tensor(
                alpha_values, dtype=torch.float64, device=pred.device
            )
            ab_term = compute_ab_sdr_loss(
                pred_v[ab_idx],
                ab_target,
                ab_noise,
                interf=ab_interf,
                alpha=alpha_tensor,
                filter_length=self.ab_sdr_filter_length,
                eps=self.ab_sdr_eps,
                apply_train_mask=False,
            )
            total_loss = total_loss + ab_term
            stats["ab_sdr"] = float(ab_term.detach().item())

        # 2) Time-domain scale anchor + log-mel on active speech scenarios.
        if active_idx:
            scale_term = (
                torch.mean((pred_loss[active_idx] - reference[active_idx]) ** 2)
                + 0.1
                * torch.mean(
                    torch.abs(pred_loss[active_idx] - reference[active_idx])
                )
            )
            total_loss = total_loss + self.scale_weight * scale_term
            stats["scale"] = float(scale_term.detach().item())

            if self.fbank_weight > 0.0:
                fbank_term = self.fbank(
                    pred_loss[active_idx], reference[active_idx]
                )
                total_loss = total_loss + self.fbank_weight * fbank_term
                stats["fbank"] = float(fbank_term.detach().item())

        # 3) Clean-target paired waveform + STFT identity fidelity.
        if clean_idx and self.clean_id_weight > 0.0:
            p_clean = pred_loss[clean_idx]
            c_clean = clean_v[clean_idx]
            clean_term = (
                torch.mean((p_clean - c_clean) ** 2)
                + 0.1 * torch.mean(torch.abs(p_clean - c_clean))
                + 0.25 * _stft_loss(p_clean, c_clean)
            )
            total_loss = total_loss + self.clean_id_weight * clean_term
            stats["clean_id"] = float(clean_term.detach().item())

        # 4) Optional mask regularisation (only on clean rows when supplied).
        if (
            clean_idx
            and mask is not None
            and self.clean_mask_weight > 0.0
        ):
            mask_t = mask
            if not isinstance(mask_t, torch.Tensor):
                mask_t = torch.as_tensor(mask_t, device=pred.device)
            mask_t = mask_t.float()
            if mask_t.ndim == 1:
                mask_t = mask_t.unsqueeze(0)
            if mask_t.shape[0] != batch_size:
                raise ValueError(
                    f"mask batch {int(mask_t.shape[0])} does not match {batch_size}"
                )
            mask_reg = mask_t[clean_idx].abs().mean()
            total_loss = total_loss + self.clean_mask_weight * mask_reg
            stats["clean_mask"] = float(mask_reg.detach().item())

        # 5) Noise-only bounded smooth energy attenuation.
        if noise_only_idx and self.noise_only_weight > 0.0:
            input_signal = mix_v[noise_only_idx]
            input_rms = self._rms(input_signal)
            floor_rms = input_rms * (10.0 ** (self.noise_floor_db / 20.0))
            pred_rms = self._rms(pred_loss[noise_only_idx])
            noise_term = torch.clamp_min(pred_rms - floor_rms, 0.0).mean()
            total_loss = total_loss + self.noise_only_weight * noise_term
            stats["noise_only"] = float(noise_term.detach().item())

        stats["total"] = float(total_loss.detach().item())
        return total_loss, stats
