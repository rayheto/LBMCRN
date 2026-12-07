"""Production M2 training, exact multi-worker resume, finetune, TBPTT & CLI engine."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from _backbone import NS3STNet
from evaluation.metrics import compute_orthogonal_decomposition, compute_si_sdr_db
from training.asr_perceptual import SUPPORTED_SSL_BACKENDS, FrozenSSLFeatureLoss
from training.dataset import (
    PairedAudioDataset,
    ResumableOrderSampler,
    build_deterministic_order,
    seed_worker,
)
from training.losses import (
    ASRSELoss,
    DEFAULT_ASR_SE_CONFIG,
    MIN_VALID_SAMPLES,
    SAMPLE_RATE,
    TRAIN_BURN_IN_SAMPLES,
    TRAIN_TAIL_EXCLUDE,
    compute_masked_loss,
    validate_train_mask,
    verify_supervision_activity,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
VALID_MODES = ("scratch", "finetune", "resume")
VALID_LOSS_MODES = ("legacy", "asr_se")
VALID_REVERB_TARGET_MODES = ("rev_speech", "early_50ms")
DEV_METRIC_KEYS = ("si_sdr_db", "sdr_db", "snr_db", "sar_db", "output_rms_ratio")
REQUIRED_FINETUNE_RESETS = frozenset({"optimizer", "scheduler", "step", "exposure_clock"})
CHECKPOINT_SCHEMA_VERSION = "m2-checkpoint-v1"
SUMMARY_SCHEMA_VERSION = "m2-train-summary-v1"


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _sha256_json(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value.lower())
    )


def _get_git_head() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _assert_safe_output_dir(output_dir: Path, parent_checkpoint: Path | None = None) -> None:
    resolved_out = output_dir.resolve()
    frozen_dir = (REPO_ROOT / "checkpoints").resolve()
    if resolved_out == frozen_dir or frozen_dir in resolved_out.parents:
        raise PermissionError(
            "Refusing to write training outputs inside the frozen checkpoints directory"
        )
    if parent_checkpoint is not None:
        resolved_parent = parent_checkpoint.resolve()
        if resolved_parent.parent == resolved_out and resolved_parent.name in ("last.pt", "best.pt"):
            raise PermissionError(
                "Refusing to overwrite parent_checkpoint in-place during finetune"
            )


def _atomic_torch_save(payload: dict[str, Any], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dest)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def _weight_sha256(model: torch.nn.Module) -> str:
    flat = torch.cat([p.detach().cpu().float().flatten() for p in model.parameters()])
    return hashlib.sha256(flat.numpy().astype(np.float32).tobytes()).hexdigest()


def _global_grad_norm(model: torch.nn.Module) -> float:
    total_sq = 0.0
    for param in model.parameters():
        if param.grad is not None:
            total_sq += float(param.grad.detach().float().pow(2).sum().item())
    return math.sqrt(total_sq)


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    lr: float,
    lr_min: float,
    warmup_steps: int,
    scheduler_t_max: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    min_ratio = max(0.0, min(1.0, lr_min / lr))
    t_max = max(1, int(scheduler_t_max))
    warmup = max(0, int(warmup_steps))

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return max(min_ratio, float(step + 1) / float(warmup))
        decay_steps = max(1, t_max - warmup)
        progress = min(1.0, max(0.0, float(step - warmup) / float(decay_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def resolve_device(device_spec: str = "auto") -> torch.device:
    """Resolve CLI device specifier ('auto', 'cpu', 'cuda') into a torch.device."""
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_spec == "cpu":
        return torch.device("cpu")
    if device_spec == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but CUDA is not available")
        return torch.device("cuda")
    raise ValueError(f"Unsupported device specifier: {device_spec!r}")


def validate_training_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate training configuration, mode separation, and strict 9600/480 mask contract."""
    if not isinstance(cfg, dict):
        raise ValueError("Training config must be a JSON object / dict")

    mode = str(cfg.get("mode", "scratch"))
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid training mode {mode!r}; expected one of {VALID_MODES}")

    burn_in = cfg.get("burn_in_samples", TRAIN_BURN_IN_SAMPLES)
    tail = cfg.get("tail_exclude_samples", TRAIN_TAIL_EXCLUDE)
    validate_train_mask(burn_in, tail)

    seq_len = int(cfg.get("seq_len", 12800))
    min_seq = burn_in + tail + MIN_VALID_SAMPLES
    if seq_len < min_seq:
        raise ValueError(f"seq_len={seq_len} is smaller than minimum masked length {min_seq}")

    sample_rate = int(cfg.get("sample_rate", SAMPLE_RATE))
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Only 16 kHz audio is supported, got sample_rate={sample_rate}")

    batch_size = int(cfg.get("batch_size", 2))
    total_steps = int(cfg.get("total_steps", 4))
    lr = float(cfg.get("lr", 2e-4))
    lr_min = float(cfg.get("lr_min", lr * 0.01))
    weight_decay = float(cfg.get("weight_decay", 1e-5))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    warmup_steps = int(cfg.get("warmup_steps", 0))
    scheduler_t_max = int(cfg.get("scheduler_t_max", max(total_steps, 10)))
    num_workers = int(cfg.get("num_workers", 0))

    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    if lr <= 0.0 or lr_min < 0.0 or lr_min > lr:
        raise ValueError(f"Invalid learning rate range: lr={lr}, lr_min={lr_min}")
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
    if grad_clip <= 0.0:
        raise ValueError(f"grad_clip must be > 0, got {grad_clip}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")

    loss_mode = str(cfg.get("loss_mode", "legacy"))
    if loss_mode not in VALID_LOSS_MODES:
        raise ValueError(
            f"Invalid loss_mode {loss_mode!r}; expected one of {VALID_LOSS_MODES}"
        )
    asr_se_cfg: dict[str, Any] = {}
    if cfg.get("asr_se") is not None:
        if not isinstance(cfg["asr_se"], dict):
            raise ValueError("asr_se config must be a dict")
        asr_se_cfg.update(cfg["asr_se"])
    for key, default_value in DEFAULT_ASR_SE_CONFIG.items():
        if key in cfg:
            asr_se_cfg[key] = cfg[key]
        else:
            asr_se_cfg.setdefault(key, default_value)
    reverb_target_mode = str(asr_se_cfg["reverb_target_mode"])
    if reverb_target_mode not in VALID_REVERB_TARGET_MODES:
        raise ValueError(
            f"reverb_target_mode must be one of {VALID_REVERB_TARGET_MODES}, "
            f"got {reverb_target_mode!r}"
        )
    ab_sdr_filter_length = int(asr_se_cfg["ab_sdr_filter_length"])
    if ab_sdr_filter_length not in (1, 2):
        raise ValueError(
            f"ab_sdr_filter_length must be 1 or 2, got {ab_sdr_filter_length}"
        )
    for weight_key in (
        "alpha_default",
        "alpha_low_snr",
        "scale_weight",
        "fbank_weight",
        "clean_id_weight",
        "clean_mask_weight",
        "noise_only_weight",
    ):
        if float(asr_se_cfg[weight_key]) < 0.0:
            raise ValueError(
                f"{weight_key} must be non-negative, got {asr_se_cfg[weight_key]}"
            )

    ssl_cfg_raw = cfg.get("perceptual_ssl")
    ssl_cfg: dict[str, Any] | None = None
    if ssl_cfg_raw is not None:
        if not isinstance(ssl_cfg_raw, dict):
            raise ValueError("perceptual_ssl config must be a dict")
        ssl_cfg = dict(ssl_cfg_raw)
        ssl_backend = str(ssl_cfg.get("backend", "mock"))
        if ssl_backend not in SUPPORTED_SSL_BACKENDS:
            raise ValueError(
                f"Unsupported perceptual_ssl backend {ssl_backend!r}; "
                f"expected one of {SUPPORTED_SSL_BACKENDS}"
            )
        if float(ssl_cfg.get("weight", 0.0)) < 0.0:
            raise ValueError("perceptual_ssl weight must be non-negative")
        if "layers" in ssl_cfg and not isinstance(ssl_cfg["layers"], (list, tuple)):
            raise ValueError("perceptual_ssl layers must be a list of ints")
    dev_sar_filter_length = int(cfg.get("dev_sar_filter_length", 512))
    if dev_sar_filter_length < 1:
        raise ValueError(
            f"dev_sar_filter_length must be >= 1, got {dev_sar_filter_length}"
        )

    parent_ckpt = cfg.get("parent_checkpoint")
    parent_sha = cfg.get("parent_checkpoint_sha256")
    resume_ckpt = cfg.get("resume_checkpoint")
    reset_items = list(cfg.get("reset_items") or [])
    initial_step = int(cfg.get("initial_step", 0))
    initial_readin = float(cfg.get("initial_readin_hours", 0.0))
    initial_eff = float(cfg.get("initial_eff_sup_hours", 0.0))

    if mode == "scratch":
        if parent_ckpt is not None or parent_sha is not None:
            raise ValueError(
                "Mode violation: 'scratch' cannot load a parent_checkpoint; use mode='finetune'"
            )
        if resume_ckpt is not None:
            raise ValueError(
                "Mode violation: 'scratch' cannot set resume_checkpoint; use mode='resume'"
            )
    elif mode == "finetune":
        if resume_ckpt is not None:
            raise ValueError("Mode violation: 'finetune' cannot set resume_checkpoint")
        if parent_ckpt is None and not _is_sha256_hex(parent_sha):
            raise ValueError("finetune requires parent_checkpoint (or verified 64-char SHA-256)")
        if parent_ckpt is not None:
            p_path = Path(parent_ckpt)
            if not p_path.is_file():
                raise FileNotFoundError(f"parent_checkpoint not found: {p_path}")
            actual_sha = _sha256_file(p_path)
            if parent_sha is not None and str(parent_sha).lower() != actual_sha:
                raise ValueError(
                    f"parent_checkpoint SHA-256 mismatch: expected {parent_sha}, got {actual_sha}"
                )
            parent_sha = actual_sha
        missing_resets = REQUIRED_FINETUNE_RESETS - set(reset_items)
        if missing_resets:
            raise ValueError(
                f"Finetune reset violation: missing mandatory reset_items {sorted(missing_resets)}"
            )
        if initial_step != 0 or initial_readin != 0.0 or initial_eff != 0.0:
            raise ValueError(
                "Finetune reset violation: stale step or exposure_clock carried into finetune "
                f"(initial_step={initial_step}, initial_readin_hours={initial_readin}, "
                f"initial_eff_sup_hours={initial_eff})"
            )
    elif mode == "resume":
        if not resume_ckpt:
            raise ValueError("Mode violation: 'resume' requires resume_checkpoint")
        r_path = Path(resume_ckpt)
        if not r_path.is_file():
            raise FileNotFoundError(f"resume_checkpoint not found: {r_path}")

    resolved: dict[str, Any] = {
        "schema_version": str(cfg.get("schema_version", "m2-train-config-v1")),
        "mode": mode,
        "seed": int(cfg.get("seed", 17)),
        "deterministic": bool(cfg.get("deterministic", True)),
        "seq_len": seq_len,
        "sample_rate": sample_rate,
        "burn_in_samples": int(burn_in),
        "tail_exclude_samples": int(tail),
        "batch_size": batch_size,
        "total_steps": total_steps,
        "lr": lr,
        "lr_min": lr_min,
        "warmup_steps": warmup_steps,
        "scheduler_t_max": scheduler_t_max,
        "weight_decay": weight_decay,
        "grad_clip": grad_clip,
        "low_snr_weight": float(cfg.get("low_snr_weight", 0.5)),
        "stft_weight": float(cfg.get("stft_weight", 0.25)),
        "input_jitter_std": float(cfg.get("input_jitter_std", 0.0)),
        "num_workers": num_workers,
        "use_amp": bool(cfg.get("use_amp", False)),
        "eval_every": max(1, int(cfg.get("eval_every", total_steps))),
        "parent_checkpoint": str(parent_ckpt) if parent_ckpt is not None else None,
        "parent_checkpoint_sha256": str(parent_sha) if parent_sha is not None else None,
        "reset_items": sorted(set(reset_items)) if mode == "finetune" else [],
        "resume_checkpoint": str(resume_ckpt) if resume_ckpt is not None else None,
    }
    # Preserve the exact legacy resolved-config surface (and config_sha256) unless the
    # caller opts into the ASR-SE pipeline.
    if (
        "loss_mode" in cfg
        or "asr_se" in cfg
        or any(key in cfg for key in DEFAULT_ASR_SE_CONFIG)
    ):
        resolved["loss_mode"] = loss_mode
        resolved["asr_se"] = asr_se_cfg
    if ssl_cfg is not None:
        resolved["perceptual_ssl"] = ssl_cfg
    if "dev_sar_filter_length" in cfg:
        resolved["dev_sar_filter_length"] = dev_sar_filter_length
    return resolved


def advance_tbptt_state(
    prev_state: list[torch.Tensor] | None,
    prev_recording_id: str | None,
    curr_recording_id: str,
    model: NS3STNet,
    batch_size: int = 1,
    device: torch.device | None = None,
) -> list[torch.Tensor]:
    """Advance recurrent state for TBPTT: detach within a recording, zero-reset across recordings."""
    if (
        prev_state is None
        or prev_recording_id is None
        or str(prev_recording_id) != str(curr_recording_id)
    ):
        return model.init_state(batch_size, device=device)
    return [tensor.detach() for tensor in prev_state]


def verify_tbptt_isolation(
    prev_recording_id: str | None,
    curr_recording_id: str,
    next_state: list[torch.Tensor],
) -> None:
    """Assert TBPTT detach invariant and zero cross-recording state leakage."""
    for idx, tensor in enumerate(next_state):
        if tensor.requires_grad:
            raise ValueError(
                f"TBPTT detach violation: state tensor {idx} still requires_grad=True"
            )
    if prev_recording_id is not None and str(prev_recording_id) != str(curr_recording_id):
        max_abs = max((float(t.detach().abs().max().item()) for t in next_state), default=0.0)
        if max_abs != 0.0:
            raise ValueError(
                f"Cross-recording state leak: non-zero state ({max_abs:.4e}) carried "
                f"from {prev_recording_id!r} to {curr_recording_id!r}"
            )


def _scene_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Move a collated scene batch to ``device`` and normalise Python metadata."""
    scene: dict[str, Any] = {}
    for key in (
        "mix",
        "clean",
        "noise",
        "rev_speech",
        "early_rev_speech",
        "late_rev_speech",
    ):
        if key in batch:
            scene[key] = batch[key].to(device)
    scene["scenario"] = [str(s) for s in batch["scenario"]]
    scene["snr_db"] = [float(v) for v in batch["snr_db"]]
    return scene


def _select_ssl_reference(
    scene: dict[str, Any], reverb_target_mode: str
) -> torch.Tensor:
    """Reference waveform per scenario for frozen-SSL distillation."""
    reference = scene["clean"].clone()
    reverb_idx = [
        i for i, scenario in enumerate(scene["scenario"]) if scenario == "reverb"
    ]
    if reverb_idx:
        key = (
            "early_rev_speech"
            if reverb_target_mode == "early_50ms"
            else "rev_speech"
        )
        if key in scene:
            reference[reverb_idx] = scene[key][reverb_idx]
    return reference


def _accumulate_dev_metrics(
    pred: torch.Tensor,
    batch: dict[str, Any],
    *,
    burn_in_samples: int,
    tail_exclude_samples: int,
    filter_length: int,
    reverb_target_mode: str,
    accum: dict[str, list[float]],
    rms_ratios: list[float],
) -> None:
    """Accumulate per-utterance BSSEval / SI-SDR / gain-drift metrics on valid slices."""
    valid = slice(
        burn_in_samples, int(pred.shape[-1]) - tail_exclude_samples
    )
    pred_np_all = pred.detach().cpu().float().numpy().astype(np.float64)
    for idx, scenario_raw in enumerate(batch["scenario"]):
        scenario = str(scenario_raw)
        pred_np = pred_np_all[idx, valid]
        clean_np = (
            batch["clean"][idx].detach().cpu().float().numpy().astype(np.float64)[valid]
        )
        noise_np = (
            batch["noise"][idx].detach().cpu().float().numpy().astype(np.float64)[valid]
            if "noise" in batch
            else np.zeros_like(clean_np)
        )
        if scenario == "reverb":
            if reverb_target_mode == "early_50ms":
                ref_np = (
                    batch["early_rev_speech"][idx]
                    .detach()
                    .cpu()
                    .float()
                    .numpy()
                    .astype(np.float64)[valid]
                )
                interf_np: np.ndarray | None = (
                    batch["late_rev_speech"][idx]
                    .detach()
                    .cpu()
                    .float()
                    .numpy()
                    .astype(np.float64)[valid]
                )
            else:
                ref_np = (
                    batch["rev_speech"][idx]
                    .detach()
                    .cpu()
                    .float()
                    .numpy()
                    .astype(np.float64)[valid]
                )
                interf_np = None
        else:
            ref_np = clean_np
            interf_np = None

        if scenario in ("noisy", "pause_onset", "reverb") and float(
            np.dot(ref_np, ref_np)
        ) > 0.0:
            result = compute_orthogonal_decomposition(
                pred_np,
                ref_np,
                noise_ref=noise_np,
                interf_ref=interf_np,
                filter_length=filter_length,
            )
            for key in ("sdr_db", "snr_db", "sar_db"):
                value = result.get(key)
                if value is not None and math.isfinite(float(value)):
                    accum[key].append(float(value))
            si_sdr = compute_si_sdr_db(pred_np, ref_np)
            if math.isfinite(si_sdr):
                accum["si_sdr_db"].append(float(si_sdr))

        if scenario != "noise_only":
            target_rms = float(np.sqrt(np.mean(ref_np.astype(np.float64) ** 2)))
            if target_rms > 1e-6:
                pred_rms = float(np.sqrt(np.mean(pred_np.astype(np.float64) ** 2)))
                rms_ratios.append(pred_rms / target_rms)


def _evaluate_dev_split(
    model: NS3STNet,
    dev_dataset: PairedAudioDataset,
    *,
    device: torch.device,
    batch_size: int,
    burn_in_samples: int,
    tail_exclude_samples: int,
    low_snr_weight: float,
    stft_weight: float,
    criterion: torch.nn.Module | None = None,
    ssl_loss: torch.nn.Module | None = None,
    ssl_weight: float = 0.0,
    reverb_target_mode: str = "rev_speech",
    collect_metrics: bool = False,
    dev_sar_filter_length: int = 512,
) -> float | tuple[float, dict[str, float]]:
    was_training = model.training
    model.eval()
    loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    losses: list[float] = []
    accum: dict[str, list[float]] = {key: [] for key in DEV_METRIC_KEYS[:-1]}
    rms_ratios: list[float] = []
    with torch.no_grad():
        for batch in loader:
            mix = batch["mix"].to(device)
            target = batch["clean"].to(device)
            snrs = [float(v) for v in batch["snr_db"]]
            spec = model.dsp.analysis(mix)
            enh, _ = model(spec)
            pred = model.dsp.render(enh, length=int(mix.shape[-1]))
            if criterion is None:
                loss, _ = compute_masked_loss(
                    pred,
                    target,
                    snrs,
                    burn_in_samples=burn_in_samples,
                    tail_exclude_samples=tail_exclude_samples,
                    low_snr_weight=low_snr_weight,
                    stft_weight=stft_weight,
                )
            else:
                scene = _scene_batch(batch, device)
                loss, _ = criterion(pred.float(), scene)
                if ssl_loss is not None and ssl_weight > 0.0:
                    reference = _select_ssl_reference(scene, reverb_target_mode)
                    loss = loss + ssl_weight * ssl_loss(
                        pred.float(), reference, scene["scenario"]
                    )
            losses.append(float(loss.item()))
            if collect_metrics:
                _accumulate_dev_metrics(
                    pred,
                    batch,
                    burn_in_samples=burn_in_samples,
                    tail_exclude_samples=tail_exclude_samples,
                    filter_length=dev_sar_filter_length,
                    reverb_target_mode=reverb_target_mode,
                    accum=accum,
                    rms_ratios=rms_ratios,
                )
    if was_training:
        model.train()
    val_loss = float(sum(losses) / max(len(losses), 1))
    if not collect_metrics:
        return val_loss
    metrics: dict[str, float] = {}
    for key in DEV_METRIC_KEYS[:-1]:
        values = accum[key]
        metrics[f"dev_{key}"] = (
            float(sum(values) / len(values)) if values else float("nan")
        )
    metrics["dev_output_rms_ratio"] = (
        float(sum(rms_ratios) / len(rms_ratios)) if rms_ratios else float("nan")
    )
    return val_loss, metrics


def _load_existing_best_metric(best_path: Path) -> float:
    if not best_path.is_file():
        return float("inf")
    try:
        prev = torch.load(best_path, map_location="cpu", weights_only=False)
        val = prev.get("best_metric")
        return float(val) if val is not None and math.isfinite(float(val)) else float("inf")
    except Exception:
        return float("inf")


def train(
    config: dict[str, Any],
    *,
    data_dir: Path | str,
    output_dir: Path | str,
    device: str = "auto",
    restore_rng: bool = True,
    enforce_supervision_activity: bool = True,
) -> dict[str, Any]:
    """Run deterministic M2 training (scratch, finetune, or exact multi-worker resume)."""
    cfg = validate_training_config(config)
    data_path = Path(data_dir)
    out_path = Path(output_dir)
    parent_path = Path(cfg["parent_checkpoint"]) if cfg["parent_checkpoint"] else None
    _assert_safe_output_dir(out_path, parent_checkpoint=parent_path)
    out_path.mkdir(parents=True, exist_ok=True)

    dev_obj = resolve_device(device)
    seed = int(cfg["seed"])
    if cfg["deterministic"]:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if dev_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    loss_mode = str(cfg.get("loss_mode", "legacy"))
    criterion: torch.nn.Module | None = None
    ssl_loss: torch.nn.Module | None = None
    ssl_weight = 0.0
    reverb_target_mode = str(
        (cfg.get("asr_se") or {}).get("reverb_target_mode", "rev_speech")
    )
    dev_sar_filter_length = int(cfg.get("dev_sar_filter_length", 512))
    if loss_mode == "asr_se":
        criterion = ASRSELoss(cfg.get("asr_se") or {}).to(dev_obj)
        ssl_cfg = dict(cfg.get("perceptual_ssl") or {})
        ssl_weight = float(ssl_cfg.pop("weight", 0.0))
        if ssl_weight > 0.0:
            ssl_loss = FrozenSSLFeatureLoss(**ssl_cfg).to(dev_obj)
    collect_dev_metrics = loss_mode == "asr_se"

    train_ds = PairedAudioDataset(
        data_path,
        split="train",
        seq_len=cfg["seq_len"],
        expected_sr=cfg["sample_rate"],
    )
    dev_ds: PairedAudioDataset | None = None
    has_dev = (
        int(
            (train_ds.manifest.get("online_mix_spec", {}).get("split_num_mixes") or {}).get(
                "dev", 0
            )
        )
        > 0
        if train_ds.online_mix
        else bool(train_ds.manifest.get("splits", {}).get("dev"))
    )
    if has_dev:
        dev_ds = PairedAudioDataset(
            data_path,
            split="dev",
            seq_len=cfg["seq_len"],
            expected_sr=cfg["sample_rate"],
        )

    model = NS3STNet("S-M")
    if cfg["mode"] == "scratch":
        with torch.no_grad():
            for blk in model.bottleneck:
                torch.nn.init.normal_(blk.mix.w1, mean=0.0, std=0.05)
                torch.nn.init.normal_(blk.mix.w2, mean=0.0, std=0.05)
    elif cfg["mode"] == "finetune" and parent_path is not None:
        state = torch.load(parent_path, map_location="cpu", weights_only=True)
        model_state = state["model"] if isinstance(state, dict) and "model" in state else state
        model.load_state_dict(model_state, strict=True)

    model = model.to(dev_obj)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = _build_scheduler(
        optimizer,
        lr=cfg["lr"],
        lr_min=cfg["lr_min"],
        warmup_steps=cfg["warmup_steps"],
        scheduler_t_max=cfg["scheduler_t_max"],
    )
    amp_enabled = bool(cfg["use_amp"] and dev_obj.type == "cuda")
    scaler: torch.amp.GradScaler | None = (
        torch.amp.GradScaler("cuda", enabled=True) if amp_enabled else None
    )

    start_step = 0
    sampler_cursor = 0
    readin_hours = 0.0
    eff_sup_hours = 0.0
    best_metric = _load_existing_best_metric(out_path / "best.pt")
    step_logs: list[dict[str, Any]] = []
    parent_sha = cfg["parent_checkpoint_sha256"]
    order_seed = seed

    if cfg["mode"] == "resume":
        resume_path = Path(cfg["resume_checkpoint"])
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        ckpt_mask = ckpt.get("loss_mask") or {}
        validate_train_mask(
            int(ckpt_mask.get("burn_in_samples", -1)),
            int(ckpt_mask.get("tail_exclude_samples", -1)),
        )
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        if restore_rng:
            for rng_key in ("py_rng", "np_rng", "torch_rng"):
                if rng_key not in ckpt or ckpt[rng_key] is None:
                    raise ValueError(
                        f"Incomplete resume checkpoint: missing required RNG state {rng_key!r}"
                    )
            random.setstate(ckpt["py_rng"])
            np.random.set_state(ckpt["np_rng"])
            torch.set_rng_state(ckpt["torch_rng"])
            if dev_obj.type == "cuda" and ckpt.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all(ckpt["cuda_rng"])

        start_step = int(ckpt["step"])
        sampler_cursor = int(ckpt["sampler_cursor"])
        readin_hours = float(ckpt["readin_hours"])
        eff_sup_hours = float(ckpt["eff_sup_hours"])
        best_metric = min(best_metric, float(ckpt.get("best_metric", float("inf"))))
        step_logs = list(ckpt.get("step_logs", []))
        if parent_sha is None:
            parent_sha = ckpt.get("parent_checkpoint_sha256")
        ckpt_cfg = ckpt.get("config") or {}
        if "seed" in ckpt_cfg:
            order_seed = int(ckpt_cfg["seed"])

    total_steps = int(cfg["total_steps"])
    if start_step > total_steps:
        raise ValueError(
            f"Resume checkpoint step ({start_step}) exceeds requested total_steps ({total_steps})"
        )

    # Canonical config hash excluding ephemeral local resume/parent file paths when comparing provenance
    config_sha256 = _sha256_json(cfg)
    git_head = _get_git_head()
    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "soundfile": sf.__version__,
    }

    log_path = out_path / "train_log.jsonl"
    _append_jsonl(
        log_path,
        {
            "event": "run_start",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": cfg["mode"],
            "start_step": start_step,
            "total_steps": total_steps,
            "config_sha256": config_sha256,
            "parent_checkpoint_sha256": parent_sha,
            "dataset_manifest_sha256": train_ds.manifest_sha256,
            "loss_mask": {
                "burn_in_samples": cfg["burn_in_samples"],
                "tail_exclude_samples": cfg["tail_exclude_samples"],
            },
            "device": str(dev_obj),
            "git_head": git_head,
            "versions": versions,
        },
    )

    batch_size = int(cfg["batch_size"])
    seq_len = int(cfg["seq_len"])
    eff_len = seq_len - cfg["burn_in_samples"] - cfg["tail_exclude_samples"]
    total_samples = total_steps * batch_size
    order = build_deterministic_order(len(train_ds), total_samples=total_samples, seed=order_seed)
    sampler = ResumableOrderSampler(order, start_index=sampler_cursor)

    loader_gen = torch.Generator()
    loader_gen.manual_seed(order_seed + start_step)
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=int(cfg["num_workers"]),
        worker_init_fn=seed_worker,
        generator=loader_gen,
    )

    w_before = torch.cat([p.detach().cpu().float().flatten() for p in model.parameters()]).clone()
    model.train()
    loader_iter = iter(loader)
    jitter_std = float(cfg["input_jitter_std"])
    eval_every = int(cfg["eval_every"])
    last_path = out_path / "last.pt"
    best_path = out_path / "best.pt"
    stop_reason = "completed"
    steps_executed = 0
    best_updated_any = False

    def _make_checkpoint_payload(
        current_step: int,
        py_rng: Any,
        np_rng: Any,
        torch_rng: torch.Tensor,
        cuda_rng: list[torch.Tensor] | None,
    ) -> dict[str, Any]:
        return {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "mode": cfg["mode"],
            "config": cfg,
            "config_sha256": config_sha256,
            "parent_checkpoint_sha256": parent_sha,
            "dataset_manifest_sha256": train_ds.manifest_sha256,
            "loss_mask": {
                "burn_in_samples": cfg["burn_in_samples"],
                "tail_exclude_samples": cfg["tail_exclude_samples"],
            },
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "py_rng": py_rng,
            "np_rng": np_rng,
            "torch_rng": torch_rng,
            "cuda_rng": cuda_rng,
            "step": current_step,
            "sampler_cursor": sampler_cursor,
            "readin_hours": readin_hours,
            "eff_sup_hours": eff_sup_hours,
            "best_metric": best_metric,
            "best_metric_name": "dev_masked_loss",
            "step_logs": step_logs,
            "versions": versions,
            "git_head": git_head,
        }

    for step_idx in range(start_step, total_steps):
        batch = next(loader_iter)
        sample_ids = list(batch["id"])
        sampler_cursor += len(sample_ids)

        mix = batch["mix"].to(dev_obj)
        if jitter_std > 0.0:
            mix = mix + torch.randn_like(mix) * jitter_std
        target = batch["clean"].to(dev_obj)
        snrs = [float(v) for v in batch["snr_db"]]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev_obj.type, enabled=amp_enabled):
            spec = model.dsp.analysis(mix)
            enh, _ = model(spec)
            pred = model.dsp.render(enh, length=seq_len)
            if criterion is None:
                loss, active_units = compute_masked_loss(
                    pred,
                    target,
                    snrs,
                    burn_in_samples=cfg["burn_in_samples"],
                    tail_exclude_samples=cfg["tail_exclude_samples"],
                    low_snr_weight=cfg["low_snr_weight"],
                    stft_weight=cfg["stft_weight"],
                )
            else:
                scene = _scene_batch(batch, dev_obj)
                loss, active_units = criterion(pred.float(), scene)
                if ssl_loss is not None and ssl_weight > 0.0:
                    reference = _select_ssl_reference(scene, reverb_target_mode)
                    ssl_term = ssl_loss(
                        pred.float(), reference, scene["scenario"]
                    )
                    loss = loss + ssl_weight * ssl_term
                    active_units["perceptual_ssl"] = float(
                        ssl_term.detach().item()
                    )

        if not torch.isfinite(loss):
            stop_reason = f"non_finite_loss_step_{step_idx + 1}"
            _append_jsonl(
                log_path,
                {"event": "run_end", "stop_reason": stop_reason, "step": step_idx},
            )
            raise FloatingPointError(f"Non-finite loss detected at step {step_idx + 1}")

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            pre_clip_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"]))
            post_clip_norm = _global_grad_norm(model)
            if not math.isfinite(pre_clip_norm):
                stop_reason = f"non_finite_grad_step_{step_idx + 1}"
                raise FloatingPointError(f"Non-finite gradient norm at step {step_idx + 1}")
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            pre_clip_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"]))
            post_clip_norm = _global_grad_norm(model)
            if not math.isfinite(pre_clip_norm):
                stop_reason = f"non_finite_grad_step_{step_idx + 1}"
                raise FloatingPointError(f"Non-finite gradient norm at step {step_idx + 1}")
            optimizer.step()

        scheduler.step()
        steps_executed += 1

        readin_hours += (int(mix.shape[0]) * seq_len) / float(cfg["sample_rate"]) / 3600.0
        eff_sup_hours += (int(mix.shape[0]) * eff_len) / float(cfg["sample_rate"]) / 3600.0

        step_record = {
            "step": step_idx + 1,
            "sample_ids": sample_ids,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "loss": float(loss.detach().item()),
            "grad_norm": pre_clip_norm,
            "pre_clip_grad_norm": pre_clip_norm,
            "post_clip_grad_norm": post_clip_norm,
            "active_units": active_units,
            "readin_hours": round(readin_hours, 10),
            "eff_sup_hours": round(eff_sup_hours, 10),
        }
        step_logs.append(step_record)
        _append_jsonl(log_path, {"event": "train_step", **step_record})

        # Periodic validation & checkpointing during long runs (preserving training RNG)
        if (step_idx + 1) < total_steps and (step_idx + 1) % eval_every == 0:
            mid_py = random.getstate()
            mid_np = np.random.get_state()
            mid_torch = torch.get_rng_state()
            mid_cuda = torch.cuda.get_rng_state_all() if dev_obj.type == "cuda" else None
            if dev_ds is not None:
                mid_result = _evaluate_dev_split(
                    model,
                    dev_ds,
                    device=dev_obj,
                    batch_size=batch_size,
                    burn_in_samples=cfg["burn_in_samples"],
                    tail_exclude_samples=cfg["tail_exclude_samples"],
                    low_snr_weight=cfg["low_snr_weight"],
                    stft_weight=cfg["stft_weight"],
                    criterion=criterion,
                    ssl_loss=ssl_loss,
                    ssl_weight=ssl_weight,
                    reverb_target_mode=reverb_target_mode,
                    collect_metrics=collect_dev_metrics,
                    dev_sar_filter_length=dev_sar_filter_length,
                )
                if collect_dev_metrics:
                    mid_val, mid_metrics = mid_result
                else:
                    mid_val, mid_metrics = float(mid_result), {}
            else:
                mid_val = float(step_record["loss"])
                mid_metrics = {}
            mid_improved = math.isfinite(mid_val) and mid_val < best_metric
            if mid_improved:
                best_metric = mid_val
                best_updated_any = True
            _append_jsonl(
                log_path,
                {
                    "event": "validation",
                    "step": step_idx + 1,
                    "metric_name": "dev_masked_loss",
                    "val_loss": mid_val,
                    "best_metric": best_metric,
                    "best_updated": mid_improved,
                    **mid_metrics,
                },
            )
            mid_payload = _make_checkpoint_payload(
                step_idx + 1, mid_py, mid_np, mid_torch, mid_cuda
            )
            _atomic_torch_save(mid_payload, last_path)
            if mid_improved:
                _atomic_torch_save(mid_payload, best_path)
            random.setstate(mid_py)
            np.random.set_state(mid_np)
            torch.set_rng_state(mid_torch)
            if mid_cuda is not None:
                torch.cuda.set_rng_state_all(mid_cuda)

    # Capture RNG states right after the training loop so validation never perturbs resume RNG
    saved_py_rng = random.getstate()
    saved_np_rng = np.random.get_state()
    saved_torch_rng = torch.get_rng_state()
    saved_cuda_rng = torch.cuda.get_rng_state_all() if dev_obj.type == "cuda" else None

    if enforce_supervision_activity and step_logs:
        agg_activity = verify_supervision_activity(step_logs)
    else:
        agg_activity = {
            "steps": len(step_logs),
            "total_units": sum(int(s["active_units"]["total_units"]) for s in step_logs),
            "low_snr_active_units": sum(
                int(s["active_units"]["low_snr_active_units"]) for s in step_logs
            ),
        }

    # Evaluate dev split to decide whether best.pt improves (never overwrite historical best otherwise)
    t_val_start = time.monotonic()
    dev_metrics: dict[str, float] = {}
    if dev_ds is not None:
        val_result = _evaluate_dev_split(
            model,
            dev_ds,
            device=dev_obj,
            batch_size=batch_size,
            burn_in_samples=cfg["burn_in_samples"],
            tail_exclude_samples=cfg["tail_exclude_samples"],
            low_snr_weight=cfg["low_snr_weight"],
            stft_weight=cfg["stft_weight"],
            criterion=criterion,
            ssl_loss=ssl_loss,
            ssl_weight=ssl_weight,
            reverb_target_mode=reverb_target_mode,
            collect_metrics=collect_dev_metrics,
            dev_sar_filter_length=dev_sar_filter_length,
        )
        if collect_dev_metrics:
            val_loss, dev_metrics = val_result
        else:
            val_loss = float(val_result)
    else:
        val_loss = float(step_logs[-1]["loss"]) if step_logs else float("inf")
    last_val_elapsed_s = round(time.monotonic() - t_val_start, 4)

    best_updated = False
    if math.isfinite(val_loss) and val_loss < best_metric:
        best_metric = val_loss
        best_updated = True
        best_updated_any = True

    _append_jsonl(
        log_path,
        {
            "event": "validation",
            "step": total_steps,
            "metric_name": "dev_masked_loss",
            "val_loss": val_loss,
            "val_elapsed_s": last_val_elapsed_s,
            "best_metric": best_metric,
            "best_updated": best_updated,
            **dev_metrics,
        },
    )

    ckpt_payload = _make_checkpoint_payload(
        total_steps, saved_py_rng, saved_np_rng, saved_torch_rng, saved_cuda_rng
    )
    _atomic_torch_save(ckpt_payload, last_path)
    if best_updated:
        _atomic_torch_save(ckpt_payload, best_path)

    w_after = torch.cat([p.detach().cpu().float().flatten() for p in model.parameters()])
    param_delta = float((w_after - w_before).abs().max().item())
    weight_sha = _weight_sha256(model)

    summary: dict[str, Any] = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "mode": cfg["mode"],
        "stop_reason": stop_reason,
        "steps_executed_this_run": steps_executed,
        "step": total_steps,
        "sampler_cursor": sampler_cursor,
        "config": cfg,
        "config_sha256": config_sha256,
        "parent_checkpoint_sha256": parent_sha,
        "dataset_manifest_sha256": train_ds.manifest_sha256,
        "loss_mask": {
            "burn_in_samples": cfg["burn_in_samples"],
            "tail_exclude_samples": cfg["tail_exclude_samples"],
        },
        "readin_hours": round(readin_hours, 10),
        "eff_sup_hours": round(eff_sup_hours, 10),
        "active_units": agg_activity,
        "last_val_loss": val_loss,
        "last_val_elapsed_s": last_val_elapsed_s,
        "last_dev_metrics": dev_metrics,
        "best_metric": best_metric,
        "best_metric_name": "dev_masked_loss",
        "best_updated": best_updated_any,
        "quality_note": (
            "Validation masked loss is used only for best.pt checkpoint selection; "
            "formal speech quality claims require STOI/ESTOI/WB-PESQ/SI-SDR evaluation."
        ),
        "param_delta": param_delta,
        "weight_sha256": weight_sha,
        "last_ckpt_sha256": _sha256_file(last_path),
        "best_ckpt_sha256": _sha256_file(best_path) if best_path.is_file() else None,
        "step_logs": step_logs,
        "versions": versions,
        "git_head": git_head,
    }
    (out_path / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _append_jsonl(
        log_path,
        {
            "event": "run_end",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "stop_reason": stop_reason,
            "step": total_steps,
            "weight_sha256": weight_sha,
            "best_metric": best_metric,
            "best_updated": best_updated,
        },
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m training.trainer",
        description="LBMCRN M2 training, finetuning, and exact multi-worker resume CLI.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to JSON training config.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing frozen_splits.json and audio WAVs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for last.pt, best.pt, train_log.jsonl, and summary.json.",
    )
    parser.add_argument(
        "--mode",
        choices=list(VALID_MODES),
        default=None,
        help="Training mode: scratch, finetune, or resume.",
    )
    parser.add_argument(
        "--parent-checkpoint",
        type=Path,
        default=None,
        help="Read-only parent weights checkpoint for finetune mode.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Full resumable checkpoint (last.pt) for resume mode.",
    )
    parser.add_argument(
        "--total-steps",
        type=int,
        default=None,
        help="Override total_steps from config.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Execution device.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Override DataLoader num_workers.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override RNG seed.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg: dict[str, Any] = {}
    if args.config is not None:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))

    if args.resume is not None:
        cfg["resume_checkpoint"] = str(args.resume)
        if args.mode is None:
            cfg["mode"] = "resume"
    if args.parent_checkpoint is not None:
        cfg["parent_checkpoint"] = str(args.parent_checkpoint)
        if args.mode is None:
            cfg["mode"] = "finetune"
        if "reset_items" not in cfg or not cfg["reset_items"]:
            cfg["reset_items"] = sorted(REQUIRED_FINETUNE_RESETS)
    if args.mode is not None:
        cfg["mode"] = args.mode
    if args.total_steps is not None:
        cfg["total_steps"] = int(args.total_steps)
    if args.num_workers is not None:
        cfg["num_workers"] = int(args.num_workers)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)

    summary = train(
        cfg,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device=args.device,
    )
    compact = {
        "mode": summary["mode"],
        "stop_reason": summary["stop_reason"],
        "step": summary["step"],
        "sampler_cursor": summary["sampler_cursor"],
        "readin_hours": summary["readin_hours"],
        "eff_sup_hours": summary["eff_sup_hours"],
        "active_units": summary["active_units"],
        "last_val_loss": summary["last_val_loss"],
        "best_metric": summary["best_metric"],
        "best_updated": summary["best_updated"],
        "param_delta": summary["param_delta"],
        "weight_sha256": summary["weight_sha256"],
        "config_sha256": summary["config_sha256"],
        "dataset_manifest_sha256": summary["dataset_manifest_sha256"],
    }
    print(json.dumps(compact, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
