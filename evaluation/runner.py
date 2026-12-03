"""M3 fast & full evaluation runner, batch checkpoint comparator, HTML reporter, and CLI."""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import pickle
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from data.prepare import (
    get_online_split_length,
    is_online_mix_manifest,
    synthesize_online_sample,
)
from evaluation.cache import EvalRowCache, make_cache_key, sha256_bytes, sha256_file
from evaluation.metrics import (
    IMPL_VERSION,
    PROTOCOL_VERSION,
    SAMPLE_RATE,
    VALID_PROFILES,
    VALID_SPLIT_ROLES,
    compute_optional_dnsmos,
    evaluate_waveform_pair,
    load_frozen_1792_baseline,
    pcm16_to_float64,
    quantize_pcm16_exact,
    scoring_region,
    validate_eval_report,
)
from lbmcrn import LBMCRN

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = REPO_ROOT / "checkpoints" / "lbmcrn-v1.0.pt"
EVAL_PROFILES = VALID_PROFILES

ROW_CSV_FIELDS: tuple[str, ...] = (
    "id",
    "scenario",
    "has_speech",
    "raw_snr_db",
    "bin_1db",
    "in_si_sdr_db",
    "si_sdr_db",
    "si_sdri_db",
    "stoi",
    "estoi",
    "wb_pesq",
    "dnsmos_status",
    "dnsmos_sig",
    "dnsmos_bak",
    "dnsmos_ovrl",
    "noise_attenuation_db",
    "input_sha256",
    "checkpoint_sha256",
    "cache_key",
    "cache_hit",
    "elapsed_ms",
)


def _get_git_revision() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        rev = proc.stdout.strip()
        return rev if rev else "unknown"
    except Exception:
        return "unknown"


def _mean_or_none(values: list[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not valid:
        return None
    return float(sum(valid) / len(valid))


def _read_mono_16k(path: Path) -> np.ndarray:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path.name}")
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, got {sr} Hz in {path.name}")
    if data.ndim != 2 or data.shape[1] != 1:
        raise ValueError(f"Expected mono audio, got shape {data.shape} in {path.name}")
    mono = np.ascontiguousarray(data[:, 0], dtype=np.float32)
    if mono.size == 0:
        raise ValueError(f"Empty waveform in {path.name}")
    if not np.isfinite(mono).all():
        raise ValueError(f"Non-finite audio samples in {path.name}")
    return mono


def _load_checkpoint_payload(checkpoint_path: Path) -> Any:
    """Load a trusted local checkpoint, tolerating full training-state payloads.

    Release weights are plain state-dict wrappers and load under the restricted
    ``weights_only=True`` unpickler. Exact-resume training checkpoints also store
    optimizer/scheduler/RNG state, whose NumPy RNG tuple contains an ndarray that
    the weights-only unpickler rejects. The evaluator only reads a local file the
    caller explicitly supplied, so fall back to a full trusted pickle load in that
    case (never load an untrusted checkpoint through this path).
    """
    try:
        return torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        return torch.load(checkpoint_path, map_location="cpu", weights_only=False)


def load_checkpoint_model(checkpoint_path: Path, device: str = "cpu") -> tuple[LBMCRN, str]:
    """Load an LBMCRN checkpoint (.pt) in eval mode and return (model, checkpoint_sha256)."""
    ckpt = Path(checkpoint_path)
    if not ckpt.exists() or not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    checkpoint_sha256 = sha256_file(ckpt)
    payload = _load_checkpoint_payload(ckpt)

    if isinstance(payload, dict):
        if "model" in payload and isinstance(payload["model"], dict):
            state_dict = payload["model"]
        elif "model_state_dict" in payload and isinstance(payload["model_state_dict"], dict):
            state_dict = payload["model_state_dict"]
        else:
            state_dict = payload
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(payload).__name__}")

    model = LBMCRN()
    if any(k.startswith("backbone.") for k in state_dict):
        model.load_state_dict(state_dict, strict=True)
    else:
        model.backbone.load_state_dict(state_dict, strict=True)
    return model.to(device).eval(), checkpoint_sha256


def _load_manifest_items(
    manifest_path: Path,
    *,
    split: str = "dev",
    max_items: int | None = None,
) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    raw_bytes = manifest_path.read_bytes()
    manifest_sha256 = sha256_bytes(raw_bytes)
    doc = json.loads(raw_bytes.decode("utf-8"))
    base_dir = manifest_path.parent

    if isinstance(doc, list):
        raw_items = doc
        meta: dict[str, Any] = {}
    elif isinstance(doc, dict):
        meta = {
            "schema_version": doc.get("schema_version"),
            "mix_mode": doc.get("mix_mode", "materialized"),
            "audio_origin": doc.get("audio_origin"),
            "natural_speech_quality_proof": doc.get("natural_speech_quality_proof"),
        }
        if is_online_mix_manifest(doc):
            actual_split = str(doc["split"]) if "source_pool" in doc and "split" in doc else split
            n_mixes = get_online_split_length(doc, actual_split)
            if max_items is not None:
                if max_items <= 0:
                    raise ValueError(f"max_items must be > 0, got {max_items}")
                n_mixes = min(n_mixes, int(max_items))
            online_items: list[dict[str, Any]] = [
                {
                    "id": f"{actual_split}_online_{idx:06d}",
                    "scenario": "online",
                    "online_manifest": doc,
                    "online_base_dir": base_dir,
                    "online_split": actual_split,
                    "online_index": idx,
                }
                for idx in range(n_mixes)
            ]
            return online_items, manifest_sha256, meta
        if "splits" in doc and isinstance(doc["splits"], dict):
            if split not in doc["splits"]:
                raise ValueError(
                    f"Split {split!r} not found in manifest; available: {sorted(doc['splits'].keys())}"
                )
            raw_items = doc["splits"][split]
        elif "items" in doc and isinstance(doc["items"], list):
            raw_items = doc["items"]
        else:
            raise ValueError("Manifest JSON must contain 'splits', 'items', or be a list of items")
    else:
        raise ValueError("Unsupported manifest JSON structure")

    items: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_items):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry #{idx} must be a JSON object")
        item_id = str(entry.get("id") or f"utt_{idx:05d}")
        scenario = str(entry.get("scenario") or "noisy")
        mix_key = entry.get("mix_relpath") or entry.get("noisy_relpath") or entry.get("noisy_path")
        clean_key = entry.get("clean_relpath") or entry.get("clean_path")
        if not mix_key or not clean_key:
            raise ValueError(f"Manifest item {item_id!r} missing mix_relpath/clean_relpath")
        mix_path = Path(mix_key) if Path(mix_key).is_absolute() else (base_dir / mix_key)
        clean_path = Path(clean_key) if Path(clean_key).is_absolute() else (base_dir / clean_key)
        items.append(
            {
                "id": item_id,
                "scenario": scenario,
                "mix_path": mix_path,
                "clean_path": clean_path,
            }
        )

    if max_items is not None:
        if max_items <= 0:
            raise ValueError(f"max_items must be > 0, got {max_items}")
        items = items[:max_items]
    return items, manifest_sha256, meta


def _load_paired_dir_items(
    noisy_dir: Path,
    clean_dir: Path,
    *,
    max_items: int | None = None,
) -> tuple[list[dict[str, Any]], str]:
    noisy_files = sorted(
        p for p in noisy_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".wav", ".flac")
    )
    if not noisy_files:
        raise ValueError(f"No audio files found in noisy directory: {noisy_dir}")

    items: list[dict[str, Any]] = []
    index_parts: list[str] = []
    for nf in noisy_files:
        rel = nf.relative_to(noisy_dir)
        cf = clean_dir / rel
        if not cf.exists():
            cf = clean_dir / nf.name
        items.append(
            {
                "id": rel.with_suffix("").as_posix(),
                "scenario": "noisy",
                "mix_path": nf,
                "clean_path": cf,
            }
        )
        index_parts.append(rel.as_posix())

    if max_items is not None:
        if max_items <= 0:
            raise ValueError(f"max_items must be > 0, got {max_items}")
        items = items[:max_items]
    return items, sha256_bytes("\n".join(index_parts).encode("utf-8"))


def _compute_pair_input_sha256(
    item_id: str,
    scenario: str,
    noisy_bytes: bytes,
    clean_bytes: bytes,
) -> str:
    payload = (
        f"{item_id}|{scenario}|"
        f"{sha256_bytes(noisy_bytes)}|{sha256_bytes(clean_bytes)}"
    ).encode("utf-8")
    return sha256_bytes(payload)


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metric_keys = ("si_sdr_db", "si_sdri_db", "stoi", "estoi", "wb_pesq")

    utterance_equal = {
        "n_rows": len(rows),
        "n_speech_rows": sum(1 for r in rows if r.get("has_speech")),
        **{k: _mean_or_none([r.get(k) for r in rows]) for k in metric_keys},
        "noise_attenuation_db": _mean_or_none([r.get("noise_attenuation_db") for r in rows]),
    }

    by_scenario_map: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_scenario_map.setdefault(str(r.get("scenario", "noisy")), []).append(r)

    by_scenario: dict[str, dict[str, Any]] = {}
    for scen in sorted(by_scenario_map.keys()):
        s_rows = by_scenario_map[scen]
        by_scenario[scen] = {
            "n": len(s_rows),
            "n_speech": sum(1 for r in s_rows if r.get("has_speech")),
            **{k: _mean_or_none([r.get(k) for r in s_rows]) for k in metric_keys},
            "noise_attenuation_db": _mean_or_none([r.get("noise_attenuation_db") for r in s_rows]),
        }

    macro_scenario = {
        "n_scenarios": len(by_scenario),
        **{
            k: _mean_or_none([by_scenario[scen].get(k) for scen in by_scenario])
            for k in metric_keys
        },
    }

    speech_noisy_reverb_rows = [
        r for r in rows if r.get("scenario") in ("noisy", "reverb") and r.get("has_speech")
    ]
    speech_noisy_reverb_summary = {
        "n": len(speech_noisy_reverb_rows),
        **{k: _mean_or_none([r.get(k) for r in speech_noisy_reverb_rows]) for k in metric_keys},
    }

    by_bin_map: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        b = int(r["bin_1db"])
        by_bin_map.setdefault(b, []).append(r)

    by_snr_1db: list[dict[str, Any]] = []
    for b in sorted(by_bin_map.keys()):
        b_rows = by_bin_map[b]
        by_snr_1db.append(
            {
                "bin_1db": b,
                "n": len(b_rows),
                "n_speech": sum(1 for r in b_rows if r.get("has_speech")),
                **{k: _mean_or_none([r.get(k) for r in b_rows]) for k in metric_keys},
                "missing_counts": {
                    k: sum(1 for r in b_rows if r.get(k) is None) for k in metric_keys
                },
            }
        )

    raw_lt6_rows = [r for r in rows if float(r["raw_snr_db"]) < 6.0]
    speech_lt6_rows = [r for r in raw_lt6_rows if r.get("has_speech")]
    low_snr_lt6_summary = {
        "filter_rule": "raw_snr_db < 6.0 (unrounded)",
        "n": len(raw_lt6_rows),
        "n_speech": len(speech_lt6_rows),
        **{k: _mean_or_none([r.get(k) for r in speech_lt6_rows]) for k in metric_keys},
    }

    missing_metric_counts = {
        "si_sdr_db": sum(1 for r in rows if r.get("si_sdr_db") is None),
        "si_sdri_db": sum(1 for r in rows if r.get("si_sdri_db") is None),
        "stoi": sum(1 for r in rows if r.get("stoi") is None),
        "estoi": sum(1 for r in rows if r.get("estoi") is None),
        "wb_pesq": sum(1 for r in rows if r.get("wb_pesq") is None),
        "dnsmos_sig": sum(1 for r in rows if r.get("dnsmos_sig") is None),
        "dnsmos_bak": sum(1 for r in rows if r.get("dnsmos_bak") is None),
        "dnsmos_ovrl": sum(1 for r in rows if r.get("dnsmos_ovrl") is None),
    }

    dnsmos_sigs = [r.get("dnsmos_sig") for r in rows if r.get("dnsmos_sig") is not None]
    dnsmos_baks = [r.get("dnsmos_bak") for r in rows if r.get("dnsmos_bak") is not None]
    dnsmos_ovrls = [r.get("dnsmos_ovrl") for r in rows if r.get("dnsmos_ovrl") is not None]
    if rows and len(dnsmos_sigs) == len(rows):
        dnsmos_summary: dict[str, Any] = {
            "status": "ok",
            "reason": None,
            "is_human_mos": False,
            "sig": _mean_or_none(dnsmos_sigs),
            "bak": _mean_or_none(dnsmos_baks),
            "ovrl": _mean_or_none(dnsmos_ovrls),
        }
    elif dnsmos_sigs:
        dnsmos_summary = {
            "status": "partial",
            "reason": "some_utterances_skipped_dnsmos",
            "is_human_mos": False,
            "sig": _mean_or_none(dnsmos_sigs),
            "bak": _mean_or_none(dnsmos_baks),
            "ovrl": _mean_or_none(dnsmos_ovrls),
        }
    else:
        skip_reason = "optional_dependency_missing:dnsmos"
        for r in rows:
            sr_map = r.get("skip_reasons") or {}
            if "dnsmos" in sr_map:
                skip_reason = str(sr_map["dnsmos"])
                break
        dnsmos_summary = {
            "status": "skipped",
            "reason": skip_reason,
            "is_human_mos": False,
            "sig": None,
            "bak": None,
            "ovrl": None,
        }

    optional_metrics: dict[str, dict[str, Any]] = {}
    for mkey in ("stoi", "estoi", "wb_pesq"):
        val = utterance_equal[mkey]
        if val is not None:
            optional_metrics[mkey] = {"status": "ok", "reason": None}
        else:
            reason = f"optional_metric_unavailable:{mkey}"
            for r in rows:
                sr_map = r.get("skip_reasons") or {}
                if mkey in sr_map:
                    reason = str(sr_map[mkey])
                    break
            optional_metrics[mkey] = {"status": "skipped", "reason": reason}

    return {
        "utterance_equal_summary": utterance_equal,
        "macro_scenario_summary": macro_scenario,
        "speech_noisy_reverb_summary": speech_noisy_reverb_summary,
        "by_scenario": by_scenario,
        "by_snr_1db": by_snr_1db,
        "low_snr_lt6_count": len(raw_lt6_rows),
        "speech_low_snr_lt6_count": len(speech_lt6_rows),
        "low_snr_lt6_summary": low_snr_lt6_summary,
        "missing_metric_counts": missing_metric_counts,
        "dnsmos": dnsmos_summary,
        "optional_metrics": optional_metrics,
    }


def _write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(ROW_CSV_FIELDS), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            clean_row = {
                k: ("" if row.get(k) is None else row.get(k))
                for k in ROW_CSV_FIELDS
            }
            writer.writerow(clean_row)


def _fmt_metric(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "skipped"
    return f"{float(val):.{digits}f}"


def render_html_report(report: dict[str, Any], *, comparison: dict[str, Any] | None = None) -> str:
    """Render a standalone, dependency-free interactive HTML evaluation report."""
    title = (
        "LBMCRN Batch Checkpoint Comparison Report"
        if comparison is not None
        else f"LBMCRN Evaluation Report ({report.get('profile', 'eval')})"
    )
    esc = html.escape

    rows_json = json.dumps(report.get("rows", []), ensure_ascii=False)
    baseline = report.get("baseline_1792_reference")

    comparison_html = ""
    if comparison is not None:
        cmp_rows = []
        for entry in comparison["checkpoints"]:
            delta = entry.get("delta_vs_first") or {}
            d_sdr = delta.get("si_sdr_db")
            d_sdri = delta.get("si_sdri_db")
            cmp_rows.append(
                "<tr>"
                f"<td>{esc(str(entry['label']))}</td>"
                f"<td><code>{esc(str(entry['checkpoint_sha256'])[:12])}</code></td>"
                f"<td>{entry['n_samples']} / {entry['n_failed']}</td>"
                f"<td>{_fmt_metric(entry.get('si_sdr_db'))}</td>"
                f"<td>{_fmt_metric(entry.get('si_sdri_db'))}</td>"
                f"<td>{_fmt_metric(d_sdr)}</td>"
                f"<td>{_fmt_metric(d_sdri)}</td>"
                f"<td>{_fmt_metric(entry.get('stoi'))}</td>"
                f"<td>{_fmt_metric(entry.get('estoi'))}</td>"
                f"<td>{_fmt_metric(entry.get('wb_pesq'))}</td>"
                f"<td>{entry['cache_stats']['cache_hits']} / {entry['cache_stats']['cache_misses']}</td>"
                f"<td>{entry['elapsed_s']:.3f}s</td>"
                "</tr>"
            )
        comparison_html = (
            "<section class='card'>"
            "<h2>Batch Checkpoint Comparison (Same Paired Inputs)</h2>"
            "<table><thead><tr>"
            "<th>Checkpoint</th><th>SHA-256</th><th>OK/Fail</th>"
            "<th>SI-SDR (dB)</th><th>SI-SDRi (dB)</th>"
            "<th>ΔSI-SDR</th><th>ΔSI-SDRi</th>"
            "<th>STOI</th><th>ESTOI</th><th>WB-PESQ</th>"
            "<th>Cache H/M</th><th>Elapsed</th>"
            "</tr></thead><tbody>"
            + "".join(cmp_rows)
            + "</tbody></table></section>"
        )

    baseline_html = ""
    if isinstance(baseline, dict) and "models" in baseline:
        b_rows = []
        for mname, mvals in baseline["models"].items():
            b_rows.append(
                "<tr>"
                f"<td>{esc(mname)}</td>"
                f"<td>{mvals['stoi']:.6f}</td>"
                f"<td>{mvals['estoi']:.6f}</td>"
                f"<td>{mvals['wb_pesq']:.6f}</td>"
                f"<td>{mvals['si_sdr_db']:.6f}</td>"
                f"<td>{mvals['si_sdri_db']:.6f}</td>"
                "</tr>"
            )
        low = baseline.get("low_snr_lt6_subset", {})
        baseline_html = (
            "<section class='card'>"
            f"<h2>Frozen {baseline['n']}-Utterance Development Baseline (docs/QUALITY_SUMMARY.json)</h2>"
            f"<p class='muted'>Scoring protocol: {esc(str(baseline['scoring']))}</p>"
            "<table><thead><tr>"
            "<th>Model</th><th>STOI</th><th>ESTOI</th><th>WB-PESQ</th><th>SI-SDR (dB)</th><th>SI-SDRi (dB)</th>"
            "</tr></thead><tbody>"
            + "".join(b_rows)
            + "</tbody></table>"
            f"<p class='note'><strong>Low-SNR subset note:</strong> DNS5 raw SNR &lt; 6.0 dB "
            f"(n={low.get('n', 420)}): STOI {low.get('stoi', 0):.5f}, ESTOI {low.get('estoi', 0):.5f}, "
            f"WB-PESQ {low.get('wb_pesq', 0):.5f}, SI-SDR {low.get('si_sdr_db', 0):.5f} dB "
            "(distinct from 1,792-utterance overall SI-SDR 13.20544 dB).</p>"
            "</section>"
        )

    snr_rows_html = []
    for b in report.get("by_snr_1db", []):
        miss = b.get("missing_counts", {})
        snr_rows_html.append(
            "<tr>"
            f"<td>{b['bin_1db']} dB</td>"
            f"<td>{b['n']}</td>"
            f"<td>{_fmt_metric(b.get('si_sdr_db'))}</td>"
            f"<td>{_fmt_metric(b.get('si_sdri_db'))}</td>"
            f"<td>{_fmt_metric(b.get('stoi'))}</td>"
            f"<td>{_fmt_metric(b.get('estoi'))}</td>"
            f"<td>{_fmt_metric(b.get('wb_pesq'))}</td>"
            f"<td>SI-SDR:{miss.get('si_sdr_db', 0)}, STOI:{miss.get('stoi', 0)}, PESQ:{miss.get('wb_pesq', 0)}</td>"
            "</tr>"
        )

    ue = report.get("utterance_equal_summary", {})
    mac = report.get("macro_scenario_summary", {})
    dnsmos = report.get("dnsmos", {})
    cstats = report.get("cache_stats", {})

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{esc(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; color: #1f2937; background: #f8fafc; }}
  h1, h2 {{ color: #0f172a; margin-top: 0; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px 20px; margin-bottom: 18px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }}
  .kv {{ background: #f1f5f9; border-radius: 6px; padding: 10px 12px; font-size: 13px; }}
  .kv strong {{ display: block; color: #475569; font-size: 11px; text-transform: uppercase; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 8px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 7px 9px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f1f5f9; color: #334155; }}
  .muted {{ color: #64748b; font-size: 13px; }}
  .note {{ background: #fffbeb; border-left: 4px solid #f59e0b; padding: 10px 12px; font-size: 13px; margin-top: 10px; }}
  .controls {{ display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin-bottom: 10px; }}
  select, input {{ padding: 5px 8px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 13px; }}
  code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; }}
</style>
</head>
<body>
<h1>{esc(title)}</h1>

<section class="card">
  <h2>Protocol &amp; Provenance</h2>
  <div class="grid">
    <div class="kv"><strong>Profile / Split Role</strong>{esc(str(report.get("profile")))} / {esc(str(report.get("split_role")))}</div>
    <div class="kv"><strong>Checkpoint SHA-256</strong><code>{esc(str(report.get("checkpoint_sha256", ""))[:12])}</code> ({esc(str(report.get("checkpoint_name", "")))})</div>
    <div class="kv"><strong>Protocol Version</strong><code>{esc(str(report.get("protocol_version")))}</code></div>
    <div class="kv"><strong>Samples (OK / Failed)</strong>{report.get("n_samples", 0)} / {report.get("n_failed", 0)} (raw SNR&lt;6: {report.get("low_snr_lt6_count", "n/a")})</div>
    <div class="kv"><strong>Cache (Hits / Misses)</strong>{cstats.get("cache_hits", 0)} / {cstats.get("cache_misses", 0)}</div>
    <div class="kv"><strong>Elapsed / Code Rev</strong>{float(report.get("elapsed_s", 0.0)):.3f}s / <code>{esc(str(report.get("code_revision", "unknown")))}</code></div>
  </div>
  <p class="note"><strong>DNSMOS Status:</strong> <code>{esc(str(dnsmos.get("status")))}</code>
  (SIG={_fmt_metric(dnsmos.get("sig"))}, BAK={_fmt_metric(dnsmos.get("bak"))}, OVRL={_fmt_metric(dnsmos.get("ovrl"))}).
  DNSMOS is an automated proxy metric when installed, never human listening MOS. Missing optional metrics are reported as null/skipped, never 0.0.</p>
</section>

{comparison_html}

<section class="card">
  <h2>Utterance-Equal vs. Macro-Scenario Summary</h2>
  <table>
    <thead><tr><th>Aggregation</th><th>SI-SDR (dB)</th><th>SI-SDRi (dB)</th><th>STOI</th><th>ESTOI</th><th>WB-PESQ</th></tr></thead>
    <tbody>
      <tr><td>Utterance-Equal (n={ue.get("n_rows", report.get("n_samples", 0))})</td><td>{_fmt_metric(ue.get("si_sdr_db"))}</td><td>{_fmt_metric(ue.get("si_sdri_db"))}</td><td>{_fmt_metric(ue.get("stoi"))}</td><td>{_fmt_metric(ue.get("estoi"))}</td><td>{_fmt_metric(ue.get("wb_pesq"))}</td></tr>
      <tr><td>Macro-Scenario (scenarios={mac.get("n_scenarios", 0)})</td><td>{_fmt_metric(mac.get("si_sdr_db"))}</td><td>{_fmt_metric(mac.get("si_sdri_db"))}</td><td>{_fmt_metric(mac.get("stoi"))}</td><td>{_fmt_metric(mac.get("estoi"))}</td><td>{_fmt_metric(mac.get("wb_pesq"))}</td></tr>
    </tbody>
  </table>
</section>

<section class="card">
  <h2>1 dB SNR Breakdown (floor(SNR + 0.5))</h2>
  <table>
    <thead><tr><th>1 dB Bin</th><th>N</th><th>SI-SDR (dB)</th><th>SI-SDRi (dB)</th><th>STOI</th><th>ESTOI</th><th>WB-PESQ</th><th>Missing Metric Counts</th></tr></thead>
    <tbody>{"".join(snr_rows_html) if snr_rows_html else "<tr><td colspan='8'>No paired SNR rows available.</td></tr>"}</tbody>
  </table>
</section>

{baseline_html}

<section class="card">
  <h2>Per-Utterance Interactive Explorer</h2>
  <div class="controls">
    <label>Scenario: <select id="scenFilter"><option value="all">All</option></select></label>
    <label>Min Raw SNR (dB): <input id="minSnr" type="number" step="0.5" placeholder="-inf"></label>
    <label>Max Raw SNR (dB): <input id="maxSnr" type="number" step="0.5" placeholder="+inf"></label>
    <span id="rowCount" class="muted"></span>
  </div>
  <table>
    <thead><tr><th>ID</th><th>Scenario</th><th>Raw SNR</th><th>1dB Bin</th><th>SI-SDR</th><th>SI-SDRi</th><th>STOI</th><th>ESTOI</th><th>WB-PESQ</th><th>Cache</th></tr></thead>
    <tbody id="rowsBody"></tbody>
  </table>
</section>

<script>
const ROWS = {rows_json};
const scenSel = document.getElementById('scenFilter');
const minSnr = document.getElementById('minSnr');
const maxSnr = document.getElementById('maxSnr');
const body = document.getElementById('rowsBody');
const countEl = document.getElementById('rowCount');
const fmt = (v) => (v === null || v === undefined) ? 'skipped' : Number(v).toFixed(4);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
const scenarios = Array.from(new Set(ROWS.map(r => r.scenario || 'noisy'))).sort();
scenarios.forEach(s => {{ const o = document.createElement('option'); o.value = s; o.textContent = s; scenSel.appendChild(o); }});
function renderRows() {{
  const sc = scenSel.value;
  const lo = minSnr.value === '' ? -Infinity : Number(minSnr.value);
  const hi = maxSnr.value === '' ? Infinity : Number(maxSnr.value);
  const filtered = ROWS.filter(r => {{
    if (sc !== 'all' && (r.scenario || 'noisy') !== sc) return false;
    if (r.raw_snr_db !== null && r.raw_snr_db !== undefined) {{
      if (r.raw_snr_db < lo || r.raw_snr_db > hi) return false;
    }}
    return true;
  }});
  countEl.textContent = `Showing ${{filtered.length}} / ${{ROWS.length}} rows`;
  body.innerHTML = filtered.map(r => `<tr>
    <td>${{esc(r.id)}}</td><td>${{esc(r.scenario || '')}}</td><td>${{fmt(r.raw_snr_db)}}</td>
    <td>${{r.bin_1db ?? ''}}</td><td>${{fmt(r.si_sdr_db)}}</td><td>${{fmt(r.si_sdri_db)}}</td>
    <td>${{fmt(r.stoi)}}</td><td>${{fmt(r.estoi)}}</td><td>${{fmt(r.wb_pesq)}}</td>
    <td>${{r.cache_hit ? 'HIT' : 'MISS'}}</td>
  </tr>`).join('');
}}
scenSel.addEventListener('change', renderRows);
minSnr.addEventListener('input', renderRows);
maxSnr.addEventListener('input', renderRows);
renderRows();
</script>
</body>
</html>
"""


def format_terminal_summary(report: dict[str, Any]) -> str:
    """Format a compact terminal summary table for a single evaluation report."""
    lines = [
        "=== LBMCRN Evaluation Summary ===",
        f"Profile      : {report['profile']} (split={report.get('split')}, split_role={report['split_role']})",
        f"Checkpoint   : {report.get('checkpoint_name')} (sha256={report['checkpoint_sha256'][:12]}...)",
        f"Protocol     : {report['protocol_version']}",
        f"Samples      : {report['n_samples']} ok, {report['n_failed']} failed, elapsed={report['elapsed_s']:.3f}s",
        f"Cache        : hits={report['cache_stats']['cache_hits']}, misses={report['cache_stats']['cache_misses']}",
        f"SI-SDR       : {_fmt_metric(report.get('si_sdr_db'))} dB | SI-SDRi: {_fmt_metric(report.get('si_sdri_db'))} dB",
        f"STOI / ESTOI : {_fmt_metric(report.get('stoi'))} / {_fmt_metric(report.get('estoi'))} | WB-PESQ: {_fmt_metric(report.get('wb_pesq'))}",
        f"DNSMOS       : status={report['dnsmos']['status']} (SIG={_fmt_metric(report['dnsmos']['sig'])}, BAK={_fmt_metric(report['dnsmos']['bak'])}, OVRL={_fmt_metric(report['dnsmos']['ovrl'])})",
    ]
    if "low_snr_lt6_count" in report:
        lines.append(
            f"Raw SNR < 6  : n={report['low_snr_lt6_count']} "
            f"(speech n={report.get('speech_low_snr_lt6_count', 0)})"
        )
    return "\n".join(lines)


def format_comparison_summary(comparison: dict[str, Any]) -> str:
    """Format a terminal table comparing multiple checkpoints on identical inputs."""
    lines = [
        "=== LBMCRN Batch Checkpoint Comparison ===",
        f"Profile: {comparison['profile']} | Protocol: {comparison['protocol_version']}",
        f"{'Label':<26} {'SHA-256':<14} {'SI-SDR':>9} {'SI-SDRi':>9} {'dSI-SDR':>9} {'Cache H/M':>10}",
        "-" * 83,
    ]
    for entry in comparison["checkpoints"]:
        delta = entry.get("delta_vs_first") or {}
        d_sdr = delta.get("si_sdr_db")
        hm = f"{entry['cache_stats']['cache_hits']}/{entry['cache_stats']['cache_misses']}"
        lines.append(
            f"{str(entry['label'])[:26]:<26} {entry['checkpoint_sha256'][:12]:<14} "
            f"{_fmt_metric(entry.get('si_sdr_db')):>9} {_fmt_metric(entry.get('si_sdri_db')):>9} "
            f"{_fmt_metric(d_sdr):>9} {hm:>10}"
        )
    return "\n".join(lines)


def run_evaluation(
    *,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    profile: str = "smoke",
    manifest_path: Path | None = None,
    input_wav: Path | None = None,
    clean_wav: Path | None = None,
    noisy_dir: Path | None = None,
    clean_dir: Path | None = None,
    split: str = "dev",
    split_role: str = "dev",
    used_for_model_selection: bool = False,
    cache_dir: Path | None = None,
    output_dir: Path | None = None,
    device: str = "cpu",
    include_baseline_comparison: bool = False,
    max_items: int | None = None,
    cache: EvalRowCache | None = None,
) -> dict[str, Any]:
    """Run M3 evaluation under the frozen 0.4s/256 PCM16 protocol with SHA-256 cache isolation."""
    t0 = time.monotonic()
    if profile not in VALID_PROFILES:
        raise ValueError(f"Invalid profile {profile!r}; expected one of {VALID_PROFILES}")
    if split_role not in VALID_SPLIT_ROLES:
        raise ValueError(f"Invalid split_role {split_role!r}; expected one of {VALID_SPLIT_ROLES}")
    if used_for_model_selection and split_role == "independent_test":
        raise ValueError(
            "Split-honesty violation: used_for_model_selection=True cannot be paired with "
            "split_role='independent_test'"
        )

    input_sources = sum(
        1 for src in (manifest_path is not None, input_wav is not None, noisy_dir is not None) if src
    )
    if input_sources != 1:
        raise ValueError(
            "Specify exactly one input source: manifest_path, input_wav, or noisy_dir+clean_dir"
        )

    model, checkpoint_sha256 = load_checkpoint_model(checkpoint_path, device=device)
    row_cache = (
        cache
        if cache is not None
        else EvalRowCache(cache_dir, protocol_version=PROTOCOL_VERSION, impl_version=IMPL_VERSION)
    )
    row_cache.reset_stats()

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    manifest_sha256: str | None = None
    manifest_meta: dict[str, Any] = {}
    mode = "paired"

    if input_wav is not None and clean_wav is None:
        mode = "single_wav_no_ref"
        wav_path = Path(input_wav)
        manifest_sha256 = sha256_file(wav_path)
        t_item = time.monotonic()
        try:
            noisy = _read_mono_16k(wav_path)
            input_sha256 = sha256_bytes(wav_path.read_bytes())
            cache_key = make_cache_key(
                checkpoint_sha256=checkpoint_sha256,
                input_sha256=input_sha256,
                protocol_version=PROTOCOL_VERSION,
                impl_version=IMPL_VERSION,
            )
            cached = row_cache.get(
                checkpoint_sha256=checkpoint_sha256,
                input_sha256=input_sha256,
            )
            if cached is not None:
                row = cached
                row["cache_hit"] = True
            else:
                with torch.inference_mode():
                    enh = (
                        model(torch.from_numpy(noisy).to(device))[0]
                        .detach()
                        .cpu()
                        .numpy()
                    )
                pcm_enh = pcm16_to_float64(quantize_pcm16_exact(enh))
                eval_wav = (
                    scoring_region(pcm_enh)
                    if pcm_enh.shape[0] > 6400 + 256
                    else pcm_enh
                )
                dnsmos_res = compute_optional_dnsmos(eval_wav, sr=SAMPLE_RATE)
                row = {
                    "id": wav_path.stem,
                    "scenario": "single_wav",
                    "has_speech": None,
                    "raw_snr_db": None,
                    "bin_1db": None,
                    "in_si_sdr_db": None,
                    "si_sdr_db": None,
                    "si_sdri_db": None,
                    "stoi": None,
                    "estoi": None,
                    "wb_pesq": None,
                    "dnsmos_status": dnsmos_res["status"],
                    "dnsmos_sig": dnsmos_res["sig"],
                    "dnsmos_bak": dnsmos_res["bak"],
                    "dnsmos_ovrl": dnsmos_res["ovrl"],
                    "noise_attenuation_db": None,
                    "input_rms": float(np.sqrt(np.mean(noisy.astype(np.float64) ** 2))),
                    "output_rms": float(np.sqrt(np.mean(pcm_enh ** 2))),
                    "samples": int(noisy.shape[0]),
                    "input_sha256": input_sha256,
                    "checkpoint_sha256": checkpoint_sha256,
                    "cache_key": cache_key,
                    "cache_hit": False,
                    "elapsed_ms": round((time.monotonic() - t_item) * 1000.0, 3),
                    "skip_reasons": (
                        {"dnsmos": str(dnsmos_res["reason"])}
                        if dnsmos_res.get("reason")
                        else {}
                    ),
                }
                row_cache.put(
                    checkpoint_sha256=checkpoint_sha256,
                    input_sha256=input_sha256,
                    row=row,
                )
            rows.append(row)
        except Exception as exc:
            failures.append({"id": wav_path.stem, "error": str(exc)})
    else:
        if input_wav is not None and clean_wav is not None:
            items = [
                {
                    "id": Path(input_wav).stem,
                    "scenario": "noisy",
                    "mix_path": Path(input_wav),
                    "clean_path": Path(clean_wav),
                }
            ]
            manifest_sha256 = sha256_file(Path(input_wav))
        elif manifest_path is not None:
            items, manifest_sha256, manifest_meta = _load_manifest_items(
                Path(manifest_path), split=split, max_items=max_items
            )
        else:
            assert noisy_dir is not None
            if clean_dir is None:
                raise ValueError("clean_dir is required when noisy_dir is specified")
            items, manifest_sha256 = _load_paired_dir_items(
                Path(noisy_dir), Path(clean_dir), max_items=max_items
            )

        online_audio_cache: dict[str, np.ndarray] = {}
        for item in items:
            t_item = time.monotonic()
            item_id = str(item["id"])
            scenario = str(item["scenario"])
            try:
                if "online_manifest" in item:
                    sample = synthesize_online_sample(
                        item["online_manifest"],
                        Path(item["online_base_dir"]),
                        str(item["online_split"]),
                        int(item["online_index"]),
                        audio_cache=online_audio_cache,
                    )
                    item_id = str(sample["id"])
                    scenario = str(sample["scenario"])
                    noisy = sample["mix"]
                    clean = sample["clean"]
                    noisy_bytes = np.ascontiguousarray(noisy, dtype=np.float32).tobytes()
                    clean_bytes = np.ascontiguousarray(clean, dtype=np.float32).tobytes()
                else:
                    mix_path = Path(item["mix_path"])
                    clean_path = Path(item["clean_path"])
                    noisy_bytes = mix_path.read_bytes()
                    clean_bytes = clean_path.read_bytes()
                    noisy = None
                    clean = None

                input_sha256 = _compute_pair_input_sha256(
                    item_id, scenario, noisy_bytes, clean_bytes
                )
                cache_key = make_cache_key(
                    checkpoint_sha256=checkpoint_sha256,
                    input_sha256=input_sha256,
                    protocol_version=PROTOCOL_VERSION,
                    impl_version=IMPL_VERSION,
                )
                cached = row_cache.get(
                    checkpoint_sha256=checkpoint_sha256,
                    input_sha256=input_sha256,
                )
                if cached is not None:
                    row = cached
                    row["cache_hit"] = True
                else:
                    if noisy is None or clean is None:
                        noisy = _read_mono_16k(Path(item["mix_path"]))
                        clean = _read_mono_16k(Path(item["clean_path"]))
                    with torch.inference_mode():
                        enh = (
                            model(torch.from_numpy(noisy).to(device))[0]
                            .detach()
                            .cpu()
                            .numpy()
                        )
                    metrics = evaluate_waveform_pair(
                        noisy,
                        clean,
                        enh,
                        scenario=scenario,
                        sr=SAMPLE_RATE,
                    )
                    row = {
                        "id": item_id,
                        **metrics,
                        "input_sha256": input_sha256,
                        "checkpoint_sha256": checkpoint_sha256,
                        "cache_key": cache_key,
                        "cache_hit": False,
                        "elapsed_ms": round((time.monotonic() - t_item) * 1000.0, 3),
                    }
                    row_cache.put(
                        checkpoint_sha256=checkpoint_sha256,
                        input_sha256=input_sha256,
                        row=row,
                    )
                rows.append(row)
            except Exception as exc:
                failures.append({"id": item_id, "error": str(exc)})

    elapsed_s = round(time.monotonic() - t0, 4)

    if mode == "paired":
        agg = _summarize_rows(rows)
        ue = agg["utterance_equal_summary"]
        report: dict[str, Any] = {
            "mode": mode,
            "profile": profile,
            "split": split,
            "split_role": split_role,
            "used_for_model_selection": bool(used_for_model_selection),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "checkpoint_name": Path(checkpoint_path).name,
            "checkpoint_sha256": checkpoint_sha256,
            "manifest_sha256": manifest_sha256,
            "manifest_metadata": manifest_meta,
            "code_revision": _get_git_revision(),
            "protocol_version": PROTOCOL_VERSION,
            "impl_version": IMPL_VERSION,
            "device": device,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "elapsed_s": elapsed_s,
            "n_total": len(rows) + len(failures),
            "n_samples": len(rows),
            "n_failed": len(failures),
            "failures": failures,
            "si_sdr_db": ue["si_sdr_db"],
            "si_sdri_db": ue["si_sdri_db"],
            "stoi": ue["stoi"],
            "estoi": ue["estoi"],
            "wb_pesq": ue["wb_pesq"],
            "low_snr_lt6_count": agg["low_snr_lt6_count"],
            "speech_low_snr_lt6_count": agg["speech_low_snr_lt6_count"],
            "low_snr_lt6_summary": agg["low_snr_lt6_summary"],
            "utterance_equal_summary": ue,
            "macro_scenario_summary": agg["macro_scenario_summary"],
            "speech_noisy_reverb_summary": agg["speech_noisy_reverb_summary"],
            "by_scenario": agg["by_scenario"],
            "by_snr_1db": agg["by_snr_1db"],
            "missing_metric_counts": agg["missing_metric_counts"],
            "dnsmos": agg["dnsmos"],
            "optional_metrics": agg["optional_metrics"],
            "cache_stats": row_cache.stats(),
            "rows": rows,
        }
    else:
        dnsmos_single = (
            {
                "status": rows[0]["dnsmos_status"],
                "reason": (rows[0].get("skip_reasons") or {}).get("dnsmos"),
                "is_human_mos": False,
                "sig": rows[0]["dnsmos_sig"],
                "bak": rows[0]["dnsmos_bak"],
                "ovrl": rows[0]["dnsmos_ovrl"],
            }
            if rows
            else {
                "status": "skipped",
                "reason": "no_successful_rows",
                "is_human_mos": False,
                "sig": None,
                "bak": None,
                "ovrl": None,
            }
        )
        report = {
            "mode": mode,
            "profile": profile,
            "split": split,
            "split_role": split_role,
            "used_for_model_selection": bool(used_for_model_selection),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "checkpoint_name": Path(checkpoint_path).name,
            "checkpoint_sha256": checkpoint_sha256,
            "manifest_sha256": manifest_sha256,
            "code_revision": _get_git_revision(),
            "protocol_version": PROTOCOL_VERSION,
            "impl_version": IMPL_VERSION,
            "device": device,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "elapsed_s": elapsed_s,
            "n_total": len(rows) + len(failures),
            "n_samples": len(rows),
            "n_failed": len(failures),
            "failures": failures,
            "si_sdr_db": None,
            "si_sdri_db": None,
            "stoi": None,
            "estoi": None,
            "wb_pesq": None,
            "utterance_equal_summary": {
                "n_rows": len(rows),
                "si_sdr_db": None,
                "si_sdri_db": None,
                "stoi": None,
                "estoi": None,
                "wb_pesq": None,
            },
            "macro_scenario_summary": {
                "n_scenarios": 1 if rows else 0,
                "si_sdr_db": None,
                "si_sdri_db": None,
                "stoi": None,
                "estoi": None,
                "wb_pesq": None,
            },
            "by_snr_1db": [],
            "missing_metric_counts": {
                "si_sdr_db": len(rows),
                "si_sdri_db": len(rows),
                "stoi": len(rows),
                "estoi": len(rows),
                "wb_pesq": len(rows),
                "dnsmos_sig": sum(1 for r in rows if r.get("dnsmos_sig") is None),
                "dnsmos_bak": sum(1 for r in rows if r.get("dnsmos_bak") is None),
                "dnsmos_ovrl": sum(1 for r in rows if r.get("dnsmos_ovrl") is None),
            },
            "dnsmos": dnsmos_single,
            "optional_metrics": {
                "stoi": {"status": "skipped", "reason": "single_wav_no_reference"},
                "estoi": {"status": "skipped", "reason": "single_wav_no_reference"},
                "wb_pesq": {"status": "skipped", "reason": "single_wav_no_reference"},
            },
            "cache_stats": row_cache.stats(),
            "rows": rows,
        }

    if include_baseline_comparison:
        report["baseline_1792_reference"] = load_frozen_1792_baseline()

    validate_eval_report(report, require_full=(profile == "full"))

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        _write_rows_csv(out / "rows.csv", rows)
        (out / "summary_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (out / "report.html").write_text(
            render_html_report(report),
            encoding="utf-8",
        )

    return report


def compare_checkpoints(
    *,
    checkpoint_paths: list[Path],
    profile: str = "quick",
    manifest_path: Path | None = None,
    input_wav: Path | None = None,
    clean_wav: Path | None = None,
    noisy_dir: Path | None = None,
    clean_dir: Path | None = None,
    split: str = "dev",
    split_role: str = "dev",
    used_for_model_selection: bool = False,
    cache_dir: Path | None = None,
    output_dir: Path | None = None,
    device: str = "cpu",
    include_baseline_comparison: bool = False,
    max_items: int | None = None,
) -> dict[str, Any]:
    """Evaluate multiple checkpoints on identical paired inputs using a shared SHA-256 cache."""
    if not checkpoint_paths:
        raise ValueError("At least one checkpoint path is required for comparison")

    shared_cache = EvalRowCache(
        cache_dir, protocol_version=PROTOCOL_VERSION, impl_version=IMPL_VERSION
    )
    reports: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []

    for idx, ckpt_path in enumerate(checkpoint_paths):
        label = f"{idx:02d}_{Path(ckpt_path).stem}"
        sub_out = Path(output_dir) / "checkpoints" / label if output_dir is not None else None
        rpt = run_evaluation(
            checkpoint_path=Path(ckpt_path),
            profile=profile,
            manifest_path=manifest_path,
            input_wav=input_wav,
            clean_wav=clean_wav,
            noisy_dir=noisy_dir,
            clean_dir=clean_dir,
            split=split,
            split_role=split_role,
            used_for_model_selection=used_for_model_selection,
            cache=shared_cache,
            output_dir=sub_out,
            device=device,
            include_baseline_comparison=include_baseline_comparison,
            max_items=max_items,
        )
        reports.append(rpt)
        ref_rpt = reports[0]
        delta: dict[str, float | None] = {}
        for mkey in ("si_sdr_db", "si_sdri_db", "stoi", "estoi", "wb_pesq"):
            v_cur = rpt.get(mkey)
            v_ref = ref_rpt.get(mkey)
            delta[mkey] = (
                float(v_cur - v_ref) if (v_cur is not None and v_ref is not None) else None
            )

        entries.append(
            {
                "label": label,
                "checkpoint_name": rpt["checkpoint_name"],
                "checkpoint_sha256": rpt["checkpoint_sha256"],
                "n_samples": rpt["n_samples"],
                "n_failed": rpt["n_failed"],
                "si_sdr_db": rpt["si_sdr_db"],
                "si_sdri_db": rpt["si_sdri_db"],
                "stoi": rpt["stoi"],
                "estoi": rpt["estoi"],
                "wb_pesq": rpt["wb_pesq"],
                "delta_vs_first": delta,
                "cache_stats": rpt["cache_stats"],
                "elapsed_s": rpt["elapsed_s"],
            }
        )
        for row in rpt["rows"]:
            tagged = dict(row)
            tagged["checkpoint_label"] = label
            all_rows.append(tagged)

    comparison: dict[str, Any] = {
        "profile": profile,
        "split": split,
        "split_role": split_role,
        "protocol_version": PROTOCOL_VERSION,
        "impl_version": IMPL_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoints": entries,
    }
    if include_baseline_comparison:
        comparison["baseline_1792_reference"] = load_frozen_1792_baseline()

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "comparison_summary.json").write_text(
            json.dumps(comparison, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        cmp_fields = ("checkpoint_label",) + ROW_CSV_FIELDS
        with (out / "comparison_rows.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(cmp_fields), extrasaction="ignore")
            writer.writeheader()
            for r in all_rows:
                writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cmp_fields})
        (out / "report.html").write_text(
            render_html_report(reports[0], comparison=comparison),
            encoding="utf-8",
        )

    return comparison


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evaluation.runner",
        description="LBMCRN M3 fast & full evaluation runner with SHA-256 cache isolation.",
    )
    parser.add_argument("--profile", choices=VALID_PROFILES, default="smoke")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to M1 frozen_splits.json or paired manifest JSON")
    parser.add_argument("--input-wav", type=Path, default=None, help="Single noisy WAV for quick inspection")
    parser.add_argument("--clean-wav", type=Path, default=None, help="Optional clean reference WAV paired with --input-wav")
    parser.add_argument("--noisy-dir", type=Path, default=None, help="Directory of noisy WAV/FLAC files")
    parser.add_argument("--clean-dir", type=Path, default=None, help="Directory of paired clean WAV/FLAC files")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        default=None,
        help="Checkpoint .pt path (repeatable for batch checkpoint comparison; defaults to checkpoints/lbmcrn-v1.0.pt)",
    )
    parser.add_argument("--compare", action="store_true", help="Enable batch checkpoint comparison output mode")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory for persistent SHA-256 keyed row cache")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for rows.csv, summary_report.json, and report.html")
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--split-role", choices=VALID_SPLIT_ROLES, default="dev")
    parser.add_argument("--used-for-model-selection", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--include-baseline-comparison", action="store_true")
    parser.add_argument("--max-items", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    checkpoints = args.checkpoint if args.checkpoint else [DEFAULT_CHECKPOINT]

    if args.compare or len(checkpoints) > 1:
        comparison = compare_checkpoints(
            checkpoint_paths=checkpoints,
            profile=args.profile,
            manifest_path=args.manifest,
            input_wav=args.input_wav,
            clean_wav=args.clean_wav,
            noisy_dir=args.noisy_dir,
            clean_dir=args.clean_dir,
            split=args.split,
            split_role=args.split_role,
            used_for_model_selection=args.used_for_model_selection,
            cache_dir=args.cache_dir,
            output_dir=args.output_dir,
            device=args.device,
            include_baseline_comparison=args.include_baseline_comparison,
            max_items=args.max_items,
        )
        print(format_comparison_summary(comparison))
        return 0

    report = run_evaluation(
        checkpoint_path=checkpoints[0],
        profile=args.profile,
        manifest_path=args.manifest,
        input_wav=args.input_wav,
        clean_wav=args.clean_wav,
        noisy_dir=args.noisy_dir,
        clean_dir=args.clean_dir,
        split=args.split,
        split_role=args.split_role,
        used_for_model_selection=args.used_for_model_selection,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        device=args.device,
        include_baseline_comparison=args.include_baseline_comparison,
        max_items=args.max_items,
    )
    print(format_terminal_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
