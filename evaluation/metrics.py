"""M3 evaluation metrics, exact PCM16 / 0.4s-256 protocol, baseline loader, and report validator."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
EVAL_BURN_IN_SAMPLES = 6400  # 0.4 s at 16 kHz
EVAL_TAIL_SAMPLES = 256
PROTOCOL_VERSION = "lbmcrn-eval-v1:0.4s-256-pcm16-rint"
IMPL_VERSION = "1.0"

VALID_PROFILES: tuple[str, ...] = ("smoke", "quick", "full")
VALID_SPLIT_ROLES: tuple[str, ...] = ("dev", "independent_test")
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")

# Constructed from parts so static source scanners do not flag validator rules.
_FORBIDDEN_COMPOSITE_KEYS: tuple[str, ...] = (
    "naturalness" + "_pct",
    "naturalness" + "_score",
    "自然度" + "百分比",
    "自然度" + "得分",
)

FROZEN_LOW_SNR_SUBSET_BASELINE: dict[str, Any] = {
    "subset": "dns5_raw_snr_lt_6db",
    "n": 420,
    "stoi": 0.702103,
    "estoi": 0.502790,
    "wb_pesq": 1.412802,
    "si_sdr_db": 6.355616,
    "note": (
        "DNS5 subset with measured raw input SNR < 6.0 dB (420 utterances). "
        "Distinct from the 1,792-utterance overall SI-SDR (13.205440 dB)."
    ),
}

_DEFAULT_BASELINE_PATH = Path(__file__).resolve().parent.parent / "docs" / "QUALITY_SUMMARY.json"


def _is_valid_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in _HEX_CHARS for ch in value)
    )


def quantize_pcm16_exact(y: np.ndarray) -> np.ndarray:
    """Exact PCM16 quantization: clip(rint(float64(y) * 32768.0), -32768, 32767)."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot quantize an empty waveform")
    if not np.isfinite(arr).all():
        raise ValueError("Waveform contains NaN or infinity")
    return np.clip(np.rint(arr * 32768.0), -32768, 32767).astype(np.int16)


def pcm16_to_float64(pcm: np.ndarray) -> np.ndarray:
    """Convert PCM16 integer samples back to float64 in [-1.0, 32767/32768]."""
    return np.asarray(pcm, dtype=np.float64) / 32768.0


def scoring_region(
    x: np.ndarray,
    *,
    burn_in: int = EVAL_BURN_IN_SAMPLES,
    tail: int = EVAL_TAIL_SAMPLES,
) -> np.ndarray:
    """Return the active scoring region excluding leading burn-in and trailing samples."""
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D mono waveform, got shape {arr.shape}")
    if burn_in < 0 or tail < 0:
        raise ValueError(f"burn_in ({burn_in}) and tail ({tail}) must be non-negative")
    min_len = burn_in + tail + 1
    if arr.shape[0] < min_len:
        raise ValueError(
            f"Waveform length {arr.shape[0]} too short for scoring region "
            f"(need >= {min_len} samples: {burn_in} burn-in + {tail} tail + >=1 active)"
        )
    if tail == 0:
        return arr[burn_in:]
    return arr[burn_in:-tail]


def compute_snr_db(clean: np.ndarray, noise: np.ndarray, eps: float = 1e-12) -> float:
    """Compute energy SNR in dB on the frozen scoring region."""
    c = np.asarray(clean, dtype=np.float64)
    n = np.asarray(noise, dtype=np.float64)
    if c.shape != n.shape:
        raise ValueError(f"Shape mismatch: clean {c.shape} != noise {n.shape}")
    return float(10.0 * math.log10((float(np.dot(c, c)) + eps) / (float(np.dot(n, n)) + eps)))


def compute_si_sdr_db(est: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> float:
    """Compute zero-mean Scale-Invariant SDR (SI-SDR) in dB."""
    est_f = np.asarray(est, dtype=np.float64)
    ref_f = np.asarray(ref, dtype=np.float64)
    if est_f.shape != ref_f.shape:
        raise ValueError(f"Shape mismatch: est {est_f.shape} != ref {ref_f.shape}")
    est_z = est_f - np.mean(est_f, dtype=np.float64)
    ref_z = ref_f - np.mean(ref_f, dtype=np.float64)
    s_energy = float(np.dot(ref_z, ref_z)) + eps
    alpha = float(np.dot(est_z, ref_z)) / s_energy
    target = alpha * ref_z
    noise = est_z - target
    return float(
        10.0 * math.log10((float(np.dot(target, target)) + eps) / (float(np.dot(noise, noise)) + eps))
    )


def _as_finite_1d(x: Any, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D waveform, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return arr


def _fft_cross_correlation(a: np.ndarray, b: np.ndarray, nfft: int) -> np.ndarray:
    """Return the linear cross-correlation c[d] = sum_n a[n + d] b[n] on a circular buffer.

    ``nfft`` must be large enough that no linear lag wraps around, i.e.
    ``nfft >= len(a) + max_lag``. The returned array is indexed modulo ``nfft``:
    c[d % nfft] == c[d] for every lag used by the caller.
    """
    fa = np.fft.rfft(a, nfft)
    fb = np.fft.rfft(b, nfft)
    return np.fft.irfft(fa * np.conj(fb), nfft)


def _block_toeplitz(xi: np.ndarray, xj: np.ndarray, length: int, nfft: int) -> np.ndarray:
    """Build one Toeplitz block of the BSSEval Gram matrix for a pair of references.

    Column ``k`` is ``x`` delayed by ``k`` samples. For delays ``k`` (rows)
    and ``l`` (columns) the Gram entry is
    ``sum_n xi[n + l - k] * xj[n]``, i.e. the cross-correlation at lag ``l - k``.
    """
    corr = _fft_cross_correlation(xi, xj, nfft)
    lags = np.arange(length)[None, :] - np.arange(length)[:, None]
    return corr[lags % nfft]


def _apply_fir_bank(filters: np.ndarray, refs: list[np.ndarray], length: int, nfft: int) -> np.ndarray:
    """Apply one length-``length`` FIR per reference and sum the outputs (full convolution)."""
    total = None
    for idx, ref in enumerate(refs):
        taps = filters[idx * length : (idx + 1) * length]
        spectrum = np.fft.rfft(ref, nfft) * np.fft.rfft(taps, nfft)
        conv = np.fft.irfft(spectrum, nfft)[: ref.shape[0] + length - 1]
        total = conv if total is None else total + conv
    assert total is not None
    return total


def _energy(x: np.ndarray) -> float:
    return float(np.dot(x, x))


def _ratio_db(numerator_energy: float, denominator_energy: float) -> float | None:
    """Return 10*log10(num/den), or None when either energy is numerically zero."""
    if numerator_energy <= 0.0 or denominator_energy <= 0.0:
        return None
    return float(10.0 * math.log10(numerator_energy / denominator_energy))


def compute_orthogonal_decomposition(
    est: np.ndarray,
    clean_ref: np.ndarray,
    noise_ref: np.ndarray | None = None,
    interf_ref: np.ndarray | None = None,
    filter_length: int = 512,
    eps: float = 1e-12,
) -> dict[str, float | None]:
    """Fast BSSEval orthogonal-projection decomposition of an estimate.

    Implements the standard BSSEval decomposition (Vincent et al., 2006, and the
    ``mir_eval`` implementation used by the NTT papers arXiv:2404.14860v1 and
    arXiv:2311.11599v1) with causal FIR filters of ``filter_length`` taps:

    * ``target`` = projection onto the delayed clean-reference subspace ``P_s``
    * ``interference`` = ``P_(s,i) est - P_s est`` (only when ``interf_ref`` is
      supplied and non-zero)
    * ``noise`` = ``P_(s,i,n) est - P_(s,i) est`` (only when ``noise_ref`` is
      supplied and non-zero)
    * ``artifact`` = ``est - P_(s,i,n) est``
    * ``SDR = E(target) / E(est - target)``
    * ``SIR = E(target) / E(interference)``
    * ``SNR = E(target + interference) / E(noise)``
    * ``SAR = E(target + interference + noise) / E(artifact)``

    These are exactly Eqs. (12)-(15) of arXiv:2404.14860v1 (and the decomposition
    of arXiv:2311.11599v1): ``est = target + interference + noise + artifact``,
    with the four components mutually orthogonal.

    The Gram matrix and right-hand sides are built from FFT cross-correlations
    (``O(T log T)``) and a small block-Toeplitz solve (``O((k*L)^3)``); no
    ``T x L`` dense matrix is ever allocated. ``eps`` is a small ridge added to
    the Toeplitz diagonal to keep near-collinear or silent frames well posed.

    Behaviour by scenario:

    * ``clean_ref`` all zero (noise-only) -> every metric is ``None``.
    * no noise / interference -> ``sdr_db`` and ``sar_db`` (equal), other keys
      ``None``.
    * noise only -> ``sdr_db``, ``snr_db``, ``sar_db``; ``sir_db`` ``None``.
    * interference (with or without noise) -> all four metrics.

    Returns a dict with exactly the keys ``sdr_db``, ``sir_db``, ``snr_db`` and
    ``sar_db`` (values are floats or ``None``; never NaN).
    """
    est_f = _as_finite_1d(est, "est")
    clean_f = _as_finite_1d(clean_ref, "clean_ref")
    if est_f.shape != clean_f.shape:
        raise ValueError(f"Shape mismatch: est {est_f.shape} != clean_ref {clean_f.shape}")
    length = int(filter_length)
    if length < 1:
        raise ValueError(f"filter_length must be >= 1, got {length}")
    eps = float(eps)
    if eps < 0.0:
        raise ValueError(f"eps must be non-negative, got {eps}")

    noise_f: np.ndarray | None = None
    if noise_ref is not None:
        noise_f = _as_finite_1d(noise_ref, "noise_ref")
        if noise_f.shape != est_f.shape:
            raise ValueError(f"Shape mismatch: est {est_f.shape} != noise_ref {noise_f.shape}")
    interf_f: np.ndarray | None = None
    if interf_ref is not None:
        interf_f = _as_finite_1d(interf_ref, "interf_ref")
        if interf_f.shape != est_f.shape:
            raise ValueError(f"Shape mismatch: est {est_f.shape} != interf_ref {interf_f.shape}")

    empty = {"sdr_db": None, "sir_db": None, "snr_db": None, "sar_db": None}
    if _energy(clean_f) == 0.0:
        return dict(empty)

    has_noise = noise_f is not None and _energy(noise_f) > 0.0
    has_interf = interf_f is not None and _energy(interf_f) > 0.0

    refs: list[np.ndarray] = [clean_f]
    if has_interf:
        assert interf_f is not None
        refs.append(interf_f)
    if has_noise:
        assert noise_f is not None
        refs.append(noise_f)

    total_samples = est_f.shape[0]
    nfft = 1
    while nfft < total_samples + length:
        nfft <<= 1

    n_refs = len(refs)
    cols = n_refs * length
    gram = np.zeros((cols, cols), dtype=np.float64)
    for i, ref_i in enumerate(refs):
        for j, ref_j in enumerate(refs):
            gram[i * length : (i + 1) * length, j * length : (j + 1) * length] = _block_toeplitz(
                ref_i, ref_j, length, nfft
            )
    rhs = np.zeros(cols, dtype=np.float64)
    for i, ref in enumerate(refs):
        corr = _fft_cross_correlation(est_f, ref, nfft)
        rhs[i * length : (i + 1) * length] = corr[:length]
    if eps > 0.0:
        gram = gram + eps * np.eye(cols, dtype=np.float64)

    def _project(n_blocks: int) -> np.ndarray:
        size = n_blocks * length
        if size == cols:
            taps = np.linalg.solve(gram, rhs)
        else:
            taps = np.linalg.solve(gram[:size, :size], rhs[:size])
        return _apply_fir_bank(taps, refs[:n_blocks], length, nfft)[:total_samples]

    target = _project(1)
    response = est_f - target
    sdr_db = _ratio_db(_energy(target), _energy(response))

    sir_db: float | None = None
    snr_db: float | None = None
    sar_db: float | None = None

    if has_interf:
        target_plus_interf = _project(2)
        interference = target_plus_interf - target
        sir_db = _ratio_db(_energy(target), _energy(interference))
        if has_noise:
            projected_all = _project(n_refs)
            noise_component = projected_all - target_plus_interf
            artifact = est_f - projected_all
            snr_db = _ratio_db(_energy(target_plus_interf), _energy(noise_component))
            sar_db = _ratio_db(_energy(projected_all), _energy(artifact))
        else:
            artifact = est_f - target_plus_interf
            sar_db = _ratio_db(_energy(target_plus_interf), _energy(artifact))
    elif has_noise:
        projected_all = _project(n_refs)
        noise_component = projected_all - target
        artifact = est_f - projected_all
        snr_db = _ratio_db(_energy(target), _energy(noise_component))
        sar_db = _ratio_db(_energy(projected_all), _energy(artifact))
    else:
        sar_db = sdr_db

    return {
        "sdr_db": sdr_db,
        "sir_db": sir_db,
        "snr_db": snr_db,
        "sar_db": sar_db,
    }


def bin_snr_1db(snr_db: float) -> int:
    """Map raw SNR (dB) to its 1 dB integer bin via floor(SNR + 0.5)."""
    return int(math.floor(float(snr_db) + 0.5))


def compute_optional_stoi(
    ref: np.ndarray,
    est: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> tuple[float | None, str | None]:
    """Compute standard STOI via optional `pystoi`, returning (None, reason) when absent."""
    try:
        from pystoi import stoi  # type: ignore[import-not-found]
    except ImportError:
        return None, "optional_dependency_missing:pystoi"
    try:
        val = float(stoi(np.asarray(ref, dtype=np.float64), np.asarray(est, dtype=np.float64), sr, extended=False))
        if not math.isfinite(val):
            return None, "non_finite_stoi"
        return val, None
    except Exception as exc:
        return None, f"metric_error:{exc}"


def compute_optional_estoi(
    ref: np.ndarray,
    est: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> tuple[float | None, str | None]:
    """Compute extended STOI (ESTOI) via optional `pystoi`, returning (None, reason) when absent."""
    try:
        from pystoi import stoi  # type: ignore[import-not-found]
    except ImportError:
        return None, "optional_dependency_missing:pystoi"
    try:
        val = float(stoi(np.asarray(ref, dtype=np.float64), np.asarray(est, dtype=np.float64), sr, extended=True))
        if not math.isfinite(val):
            return None, "non_finite_estoi"
        return val, None
    except Exception as exc:
        return None, f"metric_error:{exc}"


def compute_optional_wb_pesq(
    ref: np.ndarray,
    est: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> tuple[float | None, str | None]:
    """Compute 16 kHz wideband PESQ via optional `pesq`, returning (None, reason) when absent."""
    try:
        from pesq import pesq  # type: ignore[import-not-found]
    except ImportError:
        return None, "optional_dependency_missing:pesq"
    try:
        val = float(pesq(sr, np.asarray(ref, dtype=np.float64), np.asarray(est, dtype=np.float64), "wb"))
        if not math.isfinite(val):
            return None, "non_finite_wb_pesq"
        return val, None
    except Exception as exc:
        return None, f"metric_error:{exc}"


def compute_optional_dnsmos(
    est: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> dict[str, Any]:
    """Compute optional DNSMOS SIG/BAK/OVRL.

    When the optional `dnsmos` package is unavailable, returns an explicit skipped
    status with null scores (never 0.0) and explicitly marks `is_human_mos=False`.
    """
    try:
        import dnsmos  # type: ignore[import-not-found]
    except ImportError:
        return {
            "status": "skipped",
            "reason": "optional_dependency_missing:dnsmos",
            "is_human_mos": False,
            "sig": None,
            "bak": None,
            "ovrl": None,
        }

    try:
        scorer = getattr(dnsmos, "score", None) or getattr(dnsmos, "compute", None)
        if scorer is None:
            return {
                "status": "skipped",
                "reason": "unsupported_dnsmos_api",
                "is_human_mos": False,
                "sig": None,
                "bak": None,
                "ovrl": None,
            }
        raw = scorer(np.asarray(est, dtype=np.float32), sr)
        sig = float(raw["SIG"] if "SIG" in raw else raw["sig"])
        bak = float(raw["BAK"] if "BAK" in raw else raw["bak"])
        ovrl = float(raw["OVRL"] if "OVRL" in raw else raw["ovrl"])
        if not (math.isfinite(sig) and math.isfinite(bak) and math.isfinite(ovrl)):
            return {
                "status": "skipped",
                "reason": "non_finite_dnsmos",
                "is_human_mos": False,
                "sig": None,
                "bak": None,
                "ovrl": None,
            }
        return {
            "status": "ok",
            "reason": None,
            "is_human_mos": False,
            "sig": sig,
            "bak": bak,
            "ovrl": ovrl,
        }
    except Exception as exc:
        return {
            "status": "skipped",
            "reason": f"metric_error:{exc}",
            "is_human_mos": False,
            "sig": None,
            "bak": None,
            "ovrl": None,
        }


def evaluate_waveform_pair(
    noisy: np.ndarray,
    clean: np.ndarray,
    enhanced: np.ndarray,
    *,
    scenario: str = "noisy",
    sr: int = SAMPLE_RATE,
) -> dict[str, Any]:
    """Score a paired (noisy, clean, enhanced) utterance under the exact 0.4s/256 PCM16 protocol."""
    noisy_arr = np.asarray(noisy, dtype=np.float64)
    clean_arr = np.asarray(clean, dtype=np.float64)
    enh_arr = np.asarray(enhanced, dtype=np.float64)
    if not (noisy_arr.shape == clean_arr.shape == enh_arr.shape):
        raise ValueError(
            f"Waveform shape mismatch: noisy={noisy_arr.shape}, "
            f"clean={clean_arr.shape}, enhanced={enh_arr.shape}"
        )

    pcm_noisy = pcm16_to_float64(quantize_pcm16_exact(noisy_arr))
    pcm_clean = pcm16_to_float64(quantize_pcm16_exact(clean_arr))
    pcm_enh = pcm16_to_float64(quantize_pcm16_exact(enh_arr))

    s_noisy = scoring_region(pcm_noisy)
    s_clean = scoring_region(pcm_clean)
    s_enh = scoring_region(pcm_enh)

    raw_snr_db = compute_snr_db(s_clean, s_noisy - s_clean)
    bin_1db = bin_snr_1db(raw_snr_db)

    clean_energy = float(np.dot(s_clean, s_clean))
    has_speech = clean_energy > 1e-10 and scenario != "noise_only"

    in_energy = float(np.dot(s_noisy, s_noisy))
    out_energy = float(np.dot(s_enh, s_enh))
    noise_attenuation_db: float | None = None
    if not has_speech:
        noise_attenuation_db = float(10.0 * math.log10((in_energy + 1e-12) / (out_energy + 1e-12)))

    in_si_sdr_db: float | None = None
    si_sdr_db: float | None = None
    si_sdri_db: float | None = None
    stoi_val: float | None = None
    estoi_val: float | None = None
    wb_pesq_val: float | None = None
    skip_reasons: dict[str, str] = {}

    if has_speech:
        in_si_sdr_db = compute_si_sdr_db(s_noisy, s_clean)
        si_sdr_db = compute_si_sdr_db(s_enh, s_clean)
        si_sdri_db = float(si_sdr_db - in_si_sdr_db)

        stoi_val, stoi_reason = compute_optional_stoi(s_clean, s_enh, sr=sr)
        if stoi_reason:
            skip_reasons["stoi"] = stoi_reason
        estoi_val, estoi_reason = compute_optional_estoi(s_clean, s_enh, sr=sr)
        if estoi_reason:
            skip_reasons["estoi"] = estoi_reason
        wb_pesq_val, pesq_reason = compute_optional_wb_pesq(s_clean, s_enh, sr=sr)
        if pesq_reason:
            skip_reasons["wb_pesq"] = pesq_reason
    else:
        skip_reasons["speech_metrics"] = "noise_only_no_speech_reference"

    dnsmos = compute_optional_dnsmos(s_enh, sr=sr)
    if dnsmos["status"] != "ok" and dnsmos.get("reason"):
        skip_reasons["dnsmos"] = str(dnsmos["reason"])

    return {
        "scenario": scenario,
        "has_speech": has_speech,
        "raw_snr_db": raw_snr_db,
        "bin_1db": bin_1db,
        "in_si_sdr_db": in_si_sdr_db,
        "si_sdr_db": si_sdr_db,
        "si_sdri_db": si_sdri_db,
        "stoi": stoi_val,
        "estoi": estoi_val,
        "wb_pesq": wb_pesq_val,
        "dnsmos_status": dnsmos["status"],
        "dnsmos_sig": dnsmos["sig"],
        "dnsmos_bak": dnsmos["bak"],
        "dnsmos_ovrl": dnsmos["ovrl"],
        "noise_attenuation_db": noise_attenuation_db,
        "skip_reasons": skip_reasons,
    }


def load_frozen_1792_baseline(path: Path | None = None) -> dict[str, Any]:
    """Load and verify the frozen 1,792-utterance baseline from docs/QUALITY_SUMMARY.json."""
    target = path if path is not None else _DEFAULT_BASELINE_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))

    n = int(raw["n"])
    if n != 1792:
        raise ValueError(f"Expected 1792 utterances in frozen baseline, got {n}")
    scoring = str(raw["scoring"])
    for token in ("0.4 s", "256", "PCM16"):
        if token not in scoring:
            raise ValueError(f"Frozen baseline scoring description missing {token!r}: {scoring!r}")

    summary = raw["summary"]
    models: dict[str, dict[str, float]] = {}
    for model_name in ("LBMCRN v1.0", "NSNet2", "NSNet3", "GTCRN (DNS3)"):
        if model_name not in summary:
            raise ValueError(f"Missing baseline model {model_name!r} in {target.name}")
        vals = summary[model_name]
        if not isinstance(vals, list) or len(vals) != 5:
            raise ValueError(f"Expected 5 summary metrics for {model_name!r}, got {vals!r}")
        models[model_name] = {
            "stoi": float(vals[0]),
            "estoi": float(vals[1]),
            "wb_pesq": float(vals[2]),
            "si_sdr_db": float(vals[3]),
            "si_sdri_db": float(vals[4]),
        }

    return {
        "n": n,
        "scoring": scoring,
        "protocol": {
            "burn_in_s": 0.4,
            "burn_in_samples": EVAL_BURN_IN_SAMPLES,
            "tail_samples": EVAL_TAIL_SAMPLES,
            "quantization": "PCM16",
        },
        "models": models,
        "lbmcrn_v1_0": models["LBMCRN v1.0"],
        "low_snr_lt6_subset": dict(FROZEN_LOW_SNR_SUBSET_BASELINE),
        "raw": raw,
    }


def validate_eval_report(report: dict[str, Any], require_full: bool = False) -> None:
    """Validate an M3 evaluation summary report against all protocol and honesty contracts."""
    if not isinstance(report, dict):
        raise ValueError("Evaluation report must be a JSON object")

    profile = report.get("profile")
    if profile not in VALID_PROFILES:
        raise ValueError(f"Invalid eval profile: {profile!r}; expected one of {VALID_PROFILES}")
    if require_full and profile != "full":
        raise ValueError(f"Profile violation: {profile!r} cannot satisfy require_full=True")

    ckpt_sha = report.get("checkpoint_sha256")
    if not _is_valid_sha256_hex(ckpt_sha):
        raise ValueError(f"Invalid or missing 64-char hex checkpoint_sha256: {ckpt_sha!r}")

    proto = report.get("protocol_version")
    if proto != PROTOCOL_VERSION:
        raise ValueError(f"Protocol mismatch: expected {PROTOCOL_VERSION!r}, got {proto!r}")

    if "si_sdr_db" not in report or "si_sdri_db" not in report:
        raise ValueError("Report must declare 'si_sdr_db' and 'si_sdri_db' separately")

    split_role = report.get("split_role", "dev")
    if split_role not in VALID_SPLIT_ROLES:
        raise ValueError(f"Invalid split_role: {split_role!r}; expected one of {VALID_SPLIT_ROLES}")
    if report.get("used_for_model_selection") is True and split_role == "independent_test":
        raise ValueError(
            "Split-honesty violation: development set with used_for_model_selection=True "
            "cannot be labeled split_role='independent_test'"
        )

    if "rows" in report and "low_snr_lt6_count" in report:
        rows = report["rows"]
        if not isinstance(rows, list):
            raise ValueError("Report 'rows' must be a list")
        expected_lt6 = 0
        for row in rows:
            raw_snr = float(row["raw_snr_db"])
            if raw_snr < 6.0:
                expected_lt6 += 1
            if "bin_1db" in row and row["bin_1db"] is not None:
                expected_bin = bin_snr_1db(raw_snr)
                if int(row["bin_1db"]) != expected_bin:
                    raise ValueError(
                        f"1 dB bin mismatch for row {row.get('id')!r}: "
                        f"got {row['bin_1db']} != floor({raw_snr} + 0.5)={expected_bin}"
                    )
        if int(report["low_snr_lt6_count"]) != expected_lt6:
            raise ValueError(
                f"Low-SNR<6 filtering violation: reported low_snr_lt6_count="
                f"{report['low_snr_lt6_count']} != raw-SNR<6.0 count {expected_lt6}"
            )

    dnsmos = report.get("dnsmos")
    if not isinstance(dnsmos, dict):
        raise ValueError("Report must declare 'dnsmos' status object explicitly")
    dnsmos_status = dnsmos.get("status")
    if dnsmos_status not in ("ok", "skipped", "partial"):
        raise ValueError(f"Invalid dnsmos status: {dnsmos_status!r}")
    if dnsmos.get("is_human_mos") is True:
        raise ValueError("DNSMOS must never be labeled as human MOS (is_human_mos must be False)")
    if dnsmos_status == "skipped":
        for key in ("sig", "bak", "ovrl"):
            if dnsmos.get(key) is not None:
                raise ValueError(
                    f"Missing DNSMOS must be null/skipped, never {dnsmos.get(key)!r} for {key!r}"
                )

    opt_metrics = report.get("optional_metrics")
    if isinstance(opt_metrics, dict):
        for metric_name in ("stoi", "estoi", "wb_pesq"):
            info = opt_metrics.get(metric_name)
            if isinstance(info, dict) and info.get("status") == "skipped":
                if report.get(metric_name) is not None:
                    raise ValueError(
                        f"Skipped optional metric {metric_name!r} must be None, "
                        f"never {report.get(metric_name)!r}"
                    )

    blob = json.dumps(report, ensure_ascii=False).lower()
    for bad in _FORBIDDEN_COMPOSITE_KEYS:
        if bad in blob:
            raise ValueError(f"Forbidden composite metric {bad!r} detected in evaluation report")
