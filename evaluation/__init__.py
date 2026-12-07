"""LBMCRN M3 fast & full evaluation package."""
from __future__ import annotations

import importlib
from typing import Any

from evaluation.cache import (
    CACHE_KEY_SCHEMA,
    EvalRowCache,
    is_valid_sha256,
    make_cache_key,
    make_eval_cache_key,
    sha256_bytes,
    sha256_file,
)
from evaluation.metrics import (
    EVAL_BURN_IN_SAMPLES,
    EVAL_TAIL_SAMPLES,
    FROZEN_LOW_SNR_SUBSET_BASELINE,
    IMPL_VERSION,
    PROTOCOL_VERSION,
    SAMPLE_RATE,
    VALID_PROFILES,
    VALID_SPLIT_ROLES,
    bin_snr_1db,
    compute_optional_dnsmos,
    compute_optional_estoi,
    compute_optional_stoi,
    compute_optional_wb_pesq,
    compute_orthogonal_decomposition,
    compute_si_sdr_db,
    compute_snr_db,
    evaluate_waveform_pair,
    load_frozen_1792_baseline,
    pcm16_to_float64,
    quantize_pcm16_exact,
    scoring_region,
    validate_eval_report,
)

_RUNNER_EXPORTS = frozenset(
    {
        "DEFAULT_CHECKPOINT",
        "EVAL_PROFILES",
        "compare_checkpoints",
        "format_comparison_summary",
        "format_terminal_summary",
        "load_checkpoint_model",
        "render_html_report",
        "run_evaluation",
    }
)


def __getattr__(name: str) -> Any:
    if name in _RUNNER_EXPORTS:
        mod = importlib.import_module("evaluation.runner")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CACHE_KEY_SCHEMA",
    "DEFAULT_CHECKPOINT",
    "EVAL_BURN_IN_SAMPLES",
    "EVAL_PROFILES",
    "EVAL_TAIL_SAMPLES",
    "EvalRowCache",
    "FROZEN_LOW_SNR_SUBSET_BASELINE",
    "IMPL_VERSION",
    "PROTOCOL_VERSION",
    "SAMPLE_RATE",
    "VALID_PROFILES",
    "VALID_SPLIT_ROLES",
    "bin_snr_1db",
    "compare_checkpoints",
    "compute_optional_dnsmos",
    "compute_optional_estoi",
    "compute_optional_stoi",
    "compute_optional_wb_pesq",
    "compute_orthogonal_decomposition",
    "compute_si_sdr_db",
    "compute_snr_db",
    "evaluate_waveform_pair",
    "format_comparison_summary",
    "format_terminal_summary",
    "is_valid_sha256",
    "load_checkpoint_model",
    "load_frozen_1792_baseline",
    "make_cache_key",
    "make_eval_cache_key",
    "pcm16_to_float64",
    "quantize_pcm16_exact",
    "render_html_report",
    "run_evaluation",
    "scoring_region",
    "sha256_bytes",
    "sha256_file",
    "validate_eval_report",
]
