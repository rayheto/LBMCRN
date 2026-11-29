"""LBMCRN M2 training, masked loss, deterministic multi-worker dataset, and exact resume."""
from __future__ import annotations

import importlib
from typing import Any

from training.dataset import (
    PairedAudioDataset,
    ResumableOrderSampler,
    build_deterministic_order,
    seed_worker,
)
from training.losses import (
    LOW_SNR_THRESHOLD_DB,
    MIN_VALID_SAMPLES,
    SAMPLE_RATE,
    TRAIN_BURN_IN_SAMPLES,
    TRAIN_TAIL_EXCLUDE,
    compute_masked_loss,
    validate_train_mask,
    verify_supervision_activity,
)

_TRAINER_EXPORTS = frozenset(
    {
        "CHECKPOINT_SCHEMA_VERSION",
        "REQUIRED_FINETUNE_RESETS",
        "SUMMARY_SCHEMA_VERSION",
        "VALID_MODES",
        "advance_tbptt_state",
        "resolve_device",
        "train",
        "validate_training_config",
        "verify_tbptt_isolation",
    }
)

__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "LOW_SNR_THRESHOLD_DB",
    "MIN_VALID_SAMPLES",
    "REQUIRED_FINETUNE_RESETS",
    "SAMPLE_RATE",
    "SUMMARY_SCHEMA_VERSION",
    "TRAIN_BURN_IN_SAMPLES",
    "TRAIN_TAIL_EXCLUDE",
    "VALID_MODES",
    "PairedAudioDataset",
    "ResumableOrderSampler",
    "advance_tbptt_state",
    "build_deterministic_order",
    "compute_masked_loss",
    "resolve_device",
    "seed_worker",
    "train",
    "validate_train_mask",
    "validate_training_config",
    "verify_supervision_activity",
    "verify_tbptt_isolation",
]


def __getattr__(name: str) -> Any:
    if name in _TRAINER_EXPORTS:
        module = importlib.import_module("training.trainer")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
