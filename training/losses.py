"""Masked speech-enhancement training losses and supervision-activity guards."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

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
