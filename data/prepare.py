"""M1 data ingestion, audio hygiene, anti-leakage splitting, deterministic mixing, and CLI."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from data.registry import (
    HISTORICAL_EXCLUSION_SHA256,
    VALID_AUDIO_ORIGINS,
    contains_private_path,
    is_valid_sha256_hex,
    list_datasets,
    load_registry,
)

EXPECTED_SAMPLE_RATE = 16000
REQUIRED_SCENARIOS = ("noisy", "reverb", "clean", "noise_only", "pause_onset")
MIN_PAUSE_PREFIX_SECONDS = 3.0
SUPPORTED_AUDIO_SUFFIXES = (".wav", ".flac")


def sha256_bytes(data: bytes) -> str:
    """Return lowercase SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Stream-hash a file on disk and return its lowercase SHA-256 hex digest."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _check_relative_path(relpath: str, field_name: str) -> None:
    if not isinstance(relpath, str) or not relpath.strip():
        raise ValueError(f"Empty path forbidden in {field_name}")
    p = Path(relpath)
    if p.is_absolute() or relpath.startswith(("/", "\\")) or ":" in relpath:
        raise ValueError(f"Absolute path forbidden in {field_name}: {relpath!r}")
    if ".." in p.parts:
        raise ValueError(f"Parent traversal forbidden in {field_name}: {relpath!r}")


def validate_audio_clip(
    path: Path,
    expected_sr: int = EXPECTED_SAMPLE_RATE,
    *,
    allow_silence: bool = False,
) -> dict[str, Any]:
    """Validate audio hygiene (existence, integrity, 16 kHz mono, finite, unclipped, non-silent)."""
    if not path.exists() or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Empty or missing audio file: {path.name}")

    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception as exc:
        raise ValueError(f"Corrupt or unreadable audio file {path.name}: {exc}") from exc

    if sr != expected_sr:
        raise ValueError(
            f"Invalid sample rate {sr} != {expected_sr} in {path.name}"
        )
    if data.ndim != 2 or data.shape[1] != 1:
        raise ValueError(
            f"Expected mono audio, got {data.shape[1] if data.ndim == 2 else data.ndim} channels in {path.name}"
        )

    mono = np.ascontiguousarray(data[:, 0], dtype=np.float32)
    if mono.size == 0:
        raise ValueError(f"Zero-length waveform: {path.name}")
    if not np.isfinite(mono).all():
        raise ValueError(f"Non-finite samples (NaN/Inf) in {path.name}")

    peak = float(np.max(np.abs(mono)))
    if peak >= 0.999:
        raise ValueError(f"Clipped audio detected (peak={peak:.4f}) in {path.name}")

    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    if not allow_silence and rms <= 1e-5:
        raise ValueError(f"Dead/silent audio detected (rms={rms:.2e}) in {path.name}")

    return {
        "file_sha256": sha256_file(path),
        "content_sha256": sha256_bytes(mono.tobytes()),
        "samples": int(mono.size),
        "duration_s": round(float(mono.size) / float(sr), 6),
        "sr": int(sr),
        "rms": rms,
        "peak": peak,
    }


@dataclass(frozen=True)
class ExclusionList:
    """Loaded EXCLUSION.json supporting both clip-ID and file/content SHA-256 matching."""

    exclusion_sha256: str
    excluded_ids: frozenset[str]
    excluded_file_shas: frozenset[str]
    excluded_content_shas: frozenset[str]

    def match_reason(
        self,
        clip_id: str,
        *,
        file_sha256: str | None = None,
        content_sha256: str | None = None,
    ) -> str | None:
        if clip_id in self.excluded_ids:
            return f"clip_id:{clip_id}"
        if file_sha256 and file_sha256 in self.excluded_file_shas:
            return f"file_sha256:{file_sha256}"
        if content_sha256 and content_sha256 in self.excluded_content_shas:
            return f"content_sha256:{content_sha256}"
        return None


def load_exclusion_list(path: Path) -> ExclusionList:
    """Load an EXCLUSION.json file and compute its exact SHA-256 digest."""
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Exclusion file not found: {path}")
    raw = path.read_bytes()
    digest = sha256_bytes(raw)
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("EXCLUSION.json must be a JSON object")

    ids: set[str] = set()
    for field in ("utterances", "noise_recordings", "exclusion_ids", "clip_ids"):
        vals = doc.get(field)
        if vals is not None:
            if not isinstance(vals, list):
                raise ValueError(f"EXCLUSION.json field {field!r} must be a list")
            ids.update(str(v) for v in vals)

    file_shas: set[str] = set()
    for field in ("file_sha256s", "exclusion_shas"):
        vals = doc.get(field)
        if vals is not None:
            if not isinstance(vals, list):
                raise ValueError(f"EXCLUSION.json field {field!r} must be a list")
            file_shas.update(str(v).lower() for v in vals)

    content_shas: set[str] = set()
    for field in ("content_sha256s", "exclusion_shas"):
        vals = doc.get(field)
        if vals is not None:
            if not isinstance(vals, list):
                raise ValueError(f"EXCLUSION.json field {field!r} must be a list")
            content_shas.update(str(v).lower() for v in vals)

    return ExclusionList(
        exclusion_sha256=digest,
        excluded_ids=frozenset(ids),
        excluded_file_shas=frozenset(file_shas),
        excluded_content_shas=frozenset(content_shas),
    )


def validate_splits_and_exclusion(
    splits: dict[str, list[dict[str, Any]]],
    exclusion_ids: set[str] | frozenset[str],
    exclusion_sha256: str,
    exclusion_content_shas: set[str] | frozenset[str] | None = None,
    exclusion_file_shas: set[str] | frozenset[str] | None = None,
) -> None:
    """Enforce zero train/dev/test entity leakage, EXCLUSION.json ID+SHA blocking, and path hygiene."""
    if not is_valid_sha256_hex(exclusion_sha256):
        raise ValueError(f"Invalid exclusion SHA-256: {exclusion_sha256!r}")

    excl_content = set(exclusion_content_shas or ())
    excl_files = set(exclusion_file_shas or ()) | excl_content
    seen_entities: dict[str, dict[str, str]] = {
        "speaker_id": {},
        "noise_id": {},
        "rir_id": {},
        "file_sha256": {},
        "content_sha256": {},
        "speech_content_sha256": {},
        "noise_content_sha256": {},
    }

    for split_name in ("train", "dev", "test"):
        if split_name not in splits or not isinstance(splits[split_name], list) or len(splits[split_name]) == 0:
            raise ValueError(f"Missing or empty split: {split_name}")

        for row in splits[split_name]:
            leaked = contains_private_path(json.dumps(row, sort_keys=True))
            if leaked is not None:
                raise ValueError(
                    f"Private path {leaked!r} leaked into split {split_name}"
                )
            for pkey in (
                "mix_relpath",
                "clean_relpath",
                "speech_relpath",
                "noise_relpath",
                "rir_relpath",
            ):
                if row.get(pkey):
                    _check_relative_path(row[pkey], pkey)

            clip_id = str(row["id"])
            if clip_id in exclusion_ids:
                raise ValueError(
                    f"Exclusion violation: {clip_id} in EXCLUSION.json entered {split_name}"
                )
            for candidate_id_key in ("source_speech_id", "source_noise_id"):
                cid = row.get(candidate_id_key)
                if cid and str(cid) in exclusion_ids:
                    raise ValueError(
                        f"Exclusion violation: {cid} ({candidate_id_key}) in EXCLUSION.json entered {split_name}"
                    )

            for sha_field in ("file_sha256", "speech_file_sha256", "noise_file_sha256"):
                val = row.get(sha_field)
                if val and str(val).lower() in excl_files:
                    raise ValueError(
                        f"Exclusion SHA violation: clip {clip_id} matches blacklisted {sha_field} in {split_name}"
                    )
            for sha_field in ("content_sha256", "speech_content_sha256", "noise_content_sha256"):
                val = row.get(sha_field)
                if val and str(val).lower() in excl_content:
                    raise ValueError(
                        f"Exclusion SHA violation: renamed clip {clip_id} matches blacklisted {sha_field} in {split_name}"
                    )

            for ent_key, seen_map in seen_entities.items():
                val = row.get(ent_key)
                if not val:
                    continue
                val_str = str(val)
                prev = seen_map.get(val_str)
                if prev is not None and prev != split_name:
                    raise ValueError(
                        f"Data leakage detected: {ent_key}={val_str!r} shared between {prev} and {split_name}"
                    )
                seen_map[val_str] = split_name


@dataclass
class FrozenSplitWriter:
    """Canonical manifest writer that refuses to overwrite frozen dev/test manifests."""

    manifest_path: Path

    def write(self, payload: dict[str, Any]) -> str:
        serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        digest = sha256_bytes(serialized.encode("utf-8"))
        if self.manifest_path.exists():
            existing = self.manifest_path.read_text(encoding="utf-8")
            if sha256_bytes(existing.encode("utf-8")) != digest:
                raise PermissionError(
                    f"Frozen dev/test manifest overwrite blocked: {self.manifest_path.name}"
                )
            return digest
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(serialized, encoding="utf-8")
        return digest


def _write_frozen_manifests(output_dir: Path, manifest: dict[str, Any]) -> str:
    """Write frozen_splits.json plus immutable dev_manifest.json and test_manifest.json."""
    dev_payload = {
        "schema_version": manifest["schema_version"],
        "split": "dev",
        "seed": manifest["seed"],
        "audio_origin": manifest["audio_origin"],
        "natural_speech_quality_proof": manifest["natural_speech_quality_proof"],
        "exclusion_sha256": manifest["exclusion_sha256"],
        "items": manifest["splits"]["dev"],
    }
    test_payload = {
        "schema_version": manifest["schema_version"],
        "split": "test",
        "seed": manifest["seed"],
        "audio_origin": manifest["audio_origin"],
        "natural_speech_quality_proof": manifest["natural_speech_quality_proof"],
        "exclusion_sha256": manifest["exclusion_sha256"],
        "items": manifest["splits"]["test"],
    }
    FrozenSplitWriter(output_dir / "dev_manifest.json").write(dev_payload)
    FrozenSplitWriter(output_dir / "test_manifest.json").write(test_payload)
    return FrozenSplitWriter(output_dir / "frozen_splits.json").write(manifest)


def _fit_waveform(wav: np.ndarray, target_len: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministically crop or tile a waveform to exact target_len samples."""
    n = wav.size
    if n == target_len:
        return wav.copy()
    if n > target_len:
        start = int(rng.integers(0, n - target_len + 1))
        return wav[start : start + target_len].copy()
    reps = (target_len + n - 1) // n
    return np.tile(wav, reps)[:target_len].copy()


def _scale_noise_to_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale noise so active speech-to-noise ratio equals snr_db."""
    speech_energy = float(np.mean(speech.astype(np.float64) ** 2))
    noise_energy = float(np.mean(noise.astype(np.float64) ** 2))
    if speech_energy <= 1e-12 or noise_energy <= 1e-12:
        return noise.copy()
    target_noise_energy = speech_energy / (10.0 ** (snr_db / 10.0))
    scale = float(np.sqrt(target_noise_energy / noise_energy))
    return (noise * scale).astype(np.float32)


def _apply_peak_headroom(
    mix: np.ndarray, clean: np.ndarray, max_peak: float = 0.85
) -> tuple[np.ndarray, np.ndarray, float]:
    """Scale mix and clean identically if either exceeds max_peak, preventing PCM16 clipping."""
    peak = max(float(np.max(np.abs(mix))), float(np.max(np.abs(clean))))
    if peak <= max_peak or peak <= 1e-12:
        return mix.astype(np.float32), clean.astype(np.float32), 1.0
    gain = max_peak / peak
    return (mix * gain).astype(np.float32), (clean * gain).astype(np.float32), float(gain)


def _make_synthetic_rir(decay_samples: float, length: int = 400) -> np.ndarray:
    ir = np.exp(-np.arange(length, dtype=np.float32) / float(decay_samples))
    ir /= float(np.sum(ir))
    return ir.astype(np.float32)


def _convolve_rir(speech: np.ndarray, rir: np.ndarray) -> np.ndarray:
    ir = rir.astype(np.float32)
    denom = float(np.sum(np.abs(ir)))
    if denom > 1e-12:
        ir = ir / denom
    rev = np.convolve(speech, ir, mode="full")[: speech.size]
    return rev.astype(np.float32)


def build_deterministic_micro_package(
    output_dir: Path,
    seed: int = 43,
    *,
    exclusion_list: ExclusionList | None = None,
    pause_prefix_seconds: float = 3.2,
) -> tuple[dict[str, Any], str]:
    """Generate a reproducible offline micro-package labeled synthetic_dsp_smoke.

    Covers all 5 required scenarios (noisy, reverb, clean, noise_only, pause_onset with >3s silence)
    and freezes deterministic dev/test manifests with byte-identical SHA-256 across re-runs.
    """
    if pause_prefix_seconds <= MIN_PAUSE_PREFIX_SECONDS:
        raise ValueError(
            f"pause_prefix_seconds must be > {MIN_PAUSE_PREFIX_SECONDS}s, got {pause_prefix_seconds}"
        )

    sr = EXPECTED_SAMPLE_RATE
    excl_sha = (
        exclusion_list.exclusion_sha256
        if exclusion_list is not None
        else HISTORICAL_EXCLUSION_SHA256
    )
    excl_ids = exclusion_list.excluded_ids if exclusion_list is not None else frozenset()
    excl_file_shas = (
        exclusion_list.excluded_file_shas if exclusion_list is not None else frozenset()
    )
    excl_content_shas = (
        exclusion_list.excluded_content_shas
        if exclusion_list is not None
        else frozenset()
    )

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}

    for s_idx, split in enumerate(("train", "dev", "test")):
        for k, scenario in enumerate(REQUIRED_SCENARIOS):
            clip_seed = int(seed + s_idx * 100 + k)
            rng = np.random.default_rng(clip_seed)
            dur_s = round(pause_prefix_seconds + 0.8, 3) if scenario == "pause_onset" else 1.5
            n = int(round(dur_s * sr))
            t = np.arange(n, dtype=np.float32) / float(sr)

            f0 = 160.0 + 35.0 * s_idx + 17.0 * k
            speech = (
                0.15 * np.sin(2.0 * np.pi * f0 * t)
                + 0.06 * np.sin(2.0 * np.pi * 2.5 * f0 * t)
            ).astype(np.float32)
            raw_noise = rng.normal(0.0, 0.03, n).astype(np.float32)

            snr_db: float | None = None
            pause_s: float = 0.0
            target_def = "dry_speech"
            if scenario == "pause_onset":
                prefix_n = int(round(pause_prefix_seconds * sr))
                speech[:prefix_n] = 0.0
                snr_db = 3.0
                active_noise = _scale_noise_to_snr(speech[prefix_n:], raw_noise[prefix_n:], snr_db)
                noise_scale = float(
                    np.sqrt(
                        np.mean(active_noise.astype(np.float64) ** 2)
                        / max(float(np.mean(raw_noise[prefix_n:].astype(np.float64) ** 2)), 1e-12)
                    )
                )
                mix = (speech + raw_noise * noise_scale).astype(np.float32)
                pause_s = float(pause_prefix_seconds)
                target_def = "delayed_onset_speech"
            elif scenario == "clean":
                mix = speech.copy()
                target_def = "dry_speech"
            elif scenario == "noise_only":
                speech = np.zeros_like(speech)
                mix = raw_noise.copy()
                target_def = "zero_silence"
            elif scenario == "reverb":
                snr_db = 5.0
                ir = _make_synthetic_rir(decay_samples=80.0 + 15.0 * s_idx + 5.0 * k)
                rev_speech = _convolve_rir(speech, ir)
                scaled_noise = _scale_noise_to_snr(rev_speech, raw_noise, snr_db)
                mix = (rev_speech + scaled_noise).astype(np.float32)
                target_def = "dry_aligned_speech"
            else:
                snr_db = 2.5
                scaled_noise = _scale_noise_to_snr(speech, raw_noise, snr_db)
                mix = (speech + scaled_noise).astype(np.float32)
                target_def = "dry_speech"

            mix, speech, mix_gain = _apply_peak_headroom(mix, speech)

            clip_id = f"{split}_{scenario}_{k:02d}"
            rel_mix = f"audio/{split}/{clip_id}_mix.wav"
            rel_clean = f"audio/{split}/{clip_id}_clean.wav"
            abs_mix = output_dir / rel_mix
            abs_clean = output_dir / rel_clean
            abs_mix.parent.mkdir(parents=True, exist_ok=True)
            sf.write(abs_mix, mix, sr, subtype="PCM_16")
            sf.write(abs_clean, speech, sr, subtype="PCM_16")

            stats = validate_audio_clip(abs_mix, expected_sr=sr, allow_silence=False)
            validate_audio_clip(
                abs_clean,
                expected_sr=sr,
                allow_silence=(scenario == "noise_only"),
            )

            splits[split].append(
                {
                    "id": clip_id,
                    "scenario": scenario,
                    "speaker_id": f"spk_{split}_{k}" if scenario != "noise_only" else None,
                    "noise_id": f"noi_{split}_{k}" if scenario != "clean" else None,
                    "rir_id": f"rir_{split}_{k}" if scenario == "reverb" else None,
                    "snr_db": snr_db,
                    "mix_gain": round(mix_gain, 6),
                    "target_definition": target_def,
                    "pause_prefix_seconds": pause_s,
                    "valid_region_samples": [0, stats["samples"]],
                    "seed": clip_seed,
                    "mix_relpath": rel_mix,
                    "clean_relpath": rel_clean,
                    "file_sha256": stats["file_sha256"],
                    "content_sha256": stats["content_sha256"],
                    "samples": stats["samples"],
                }
            )

    validate_splits_and_exclusion(
        splits,
        exclusion_ids=excl_ids,
        exclusion_sha256=excl_sha,
        exclusion_content_shas=excl_content_shas,
        exclusion_file_shas=excl_file_shas,
    )

    manifest: dict[str, Any] = {
        "schema_version": "m1-frozen-splits-v1",
        "audio_origin": "synthetic_dsp_smoke",
        "natural_speech_quality_proof": False,
        "seed": int(seed),
        "sample_rate": sr,
        "scenarios": list(REQUIRED_SCENARIOS),
        "exclusion_sha256": excl_sha,
        "exclusion_ids": sorted(excl_ids),
        "exclusion_shas": sorted(excl_content_shas | excl_file_shas),
        "splits": splits,
    }
    digest = _write_frozen_manifests(output_dir, manifest)
    return manifest, digest


def _infer_entity_id(root: Path, file_path: Path, role: str) -> str:
    rel = file_path.relative_to(root)
    if len(rel.parts) >= 2:
        return rel.parts[0]
    stem = file_path.stem
    if "_" in stem:
        return stem.split("_", 1)[0]
    return f"{role}_{stem}"


def _scan_audio_role_dir(
    root: Path,
    role: str,
    exclusion: ExclusionList | None,
    *,
    strict_hygiene: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Scan a user-supplied audio directory, apply hygiene, exclusion, and content deduplication."""
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"{role} directory not found: {root}")

    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_SUFFIXES
    )
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    seen_content: dict[str, str] = {}

    for fp in files:
        rel_posix = fp.relative_to(root).as_posix()
        clip_id = fp.stem
        try:
            stats = validate_audio_clip(fp, expected_sr=EXPECTED_SAMPLE_RATE)
        except ValueError as exc:
            if strict_hygiene:
                raise
            rejected.append({"relpath": rel_posix, "reason": f"hygiene:{exc}"})
            continue

        if exclusion is not None:
            reason = exclusion.match_reason(
                clip_id,
                file_sha256=stats["file_sha256"],
                content_sha256=stats["content_sha256"],
            )
            if reason is None:
                reason = exclusion.match_reason(
                    rel_posix,
                    file_sha256=stats["file_sha256"],
                    content_sha256=stats["content_sha256"],
                )
            if reason is not None:
                rejected.append({"relpath": rel_posix, "reason": f"excluded:{reason}"})
                continue

        csha = stats["content_sha256"]
        if csha in seen_content:
            rejected.append(
                {
                    "relpath": rel_posix,
                    "reason": f"duplicate_content_of:{seen_content[csha]}",
                }
            )
            continue
        seen_content[csha] = rel_posix

        accepted.append(
            {
                "clip_id": clip_id,
                "entity_id": _infer_entity_id(root, fp, role),
                "relpath": rel_posix,
                "abs_path": fp,
                **stats,
            }
        )

    return accepted, rejected


def _partition_entities(
    items: list[dict[str, Any]],
    *,
    role: str,
    seed: int,
    dev_ratio: float = 0.2,
    test_ratio: float = 0.2,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically partition items into disjoint train/dev/test pools by entity_id."""
    by_entity: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        by_entity.setdefault(item["entity_id"], []).append(item)

    entities = sorted(
        by_entity.keys(),
        key=lambda eid: sha256_bytes(f"{seed}:{role}:{eid}".encode("utf-8")),
    )
    if len(entities) < 3:
        raise ValueError(
            f"Need at least 3 distinct {role} entities for isolated train/dev/test splits, "
            f"found {len(entities)}"
        )

    n_ent = len(entities)
    n_test = max(1, int(round(n_ent * test_ratio)))
    n_dev = max(1, int(round(n_ent * dev_ratio)))
    while n_test + n_dev >= n_ent:
        if n_dev > 1:
            n_dev -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            break
    n_train = n_ent - n_dev - n_test

    entity_splits = {
        "train": entities[:n_train],
        "dev": entities[n_train : n_train + n_dev],
        "test": entities[n_train + n_dev :],
    }
    return {
        split: [item for eid in eids for item in by_entity[eid]]
        for split, eids in entity_splits.items()
    }


def import_local_dataset(
    *,
    speech_dir: Path,
    noise_dir: Path,
    output_dir: Path,
    rir_dir: Path | None = None,
    exclusion_path: Path | None = None,
    seed: int = 43,
    audio_origin: str = "public_natural_speech",
    pause_prefix_seconds: float = 3.2,
    dev_ratio: float = 0.2,
    test_ratio: float = 0.2,
    strict_hygiene: bool = False,
) -> tuple[dict[str, Any], str]:
    """Ingest local speech/noise/RIR directories with hygiene, exclusion, entity isolation, and frozen mixes."""
    if audio_origin not in VALID_AUDIO_ORIGINS:
        raise ValueError(f"Invalid audio_origin: {audio_origin!r}")
    if pause_prefix_seconds <= MIN_PAUSE_PREFIX_SECONDS:
        raise ValueError(
            f"pause_prefix_seconds must be > {MIN_PAUSE_PREFIX_SECONDS}s, got {pause_prefix_seconds}"
        )

    exclusion = load_exclusion_list(exclusion_path) if exclusion_path is not None else None
    excl_sha = (
        exclusion.exclusion_sha256
        if exclusion is not None
        else HISTORICAL_EXCLUSION_SHA256
    )
    excl_ids = exclusion.excluded_ids if exclusion is not None else frozenset()
    excl_file_shas = exclusion.excluded_file_shas if exclusion is not None else frozenset()
    excl_content_shas = (
        exclusion.excluded_content_shas if exclusion is not None else frozenset()
    )

    speech_items, speech_rej = _scan_audio_role_dir(
        speech_dir, "speech", exclusion, strict_hygiene=strict_hygiene
    )
    noise_items, noise_rej = _scan_audio_role_dir(
        noise_dir, "noise", exclusion, strict_hygiene=strict_hygiene
    )

    speech_splits = _partition_entities(
        speech_items, role="speech", seed=seed, dev_ratio=dev_ratio, test_ratio=test_ratio
    )
    noise_splits = _partition_entities(
        noise_items, role="noise", seed=seed, dev_ratio=dev_ratio, test_ratio=test_ratio
    )

    rir_splits: dict[str, list[dict[str, Any]]] | None = None
    rir_rej: list[dict[str, str]] = []
    if rir_dir is not None:
        rir_items, rir_rej = _scan_audio_role_dir(
            rir_dir, "rir", exclusion, strict_hygiene=strict_hygiene
        )
        rir_splits = _partition_entities(
            rir_items, role="rir", seed=seed, dev_ratio=dev_ratio, test_ratio=test_ratio
        )

    sr = EXPECTED_SAMPLE_RATE
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}

    for s_idx, split in enumerate(("train", "dev", "test")):
        sp_pool = speech_splits[split]
        no_pool = noise_splits[split]
        rr_pool = rir_splits[split] if rir_splits is not None else None

        for k, scenario in enumerate(REQUIRED_SCENARIOS):
            clip_seed = int(seed + s_idx * 1000 + k)
            rng = np.random.default_rng(clip_seed)

            sp_item = sp_pool[k % len(sp_pool)]
            no_item = no_pool[k % len(no_pool)]
            rr_item = rr_pool[k % len(rr_pool)] if rr_pool is not None else None

            sp_wav, _ = sf.read(sp_item["abs_path"], dtype="float32", always_2d=False)
            no_wav, _ = sf.read(no_item["abs_path"], dtype="float32", always_2d=False)

            base_len = int(round(1.5 * sr))
            snr_db: float | None = None
            pause_s: float = 0.0
            target_def = "dry_speech"

            if scenario == "pause_onset":
                prefix_n = int(round(pause_prefix_seconds * sr))
                tail_n = int(round(0.8 * sr))
                speech_tail = _fit_waveform(sp_wav, tail_n, rng)
                speech = np.concatenate(
                    [np.zeros(prefix_n, dtype=np.float32), speech_tail]
                )
                noise = _fit_waveform(no_wav, speech.size, rng)
                snr_db = 3.0
                active_noise = _scale_noise_to_snr(speech_tail, noise[prefix_n:], snr_db)
                n_scale = float(
                    np.sqrt(
                        np.mean(active_noise.astype(np.float64) ** 2)
                        / max(float(np.mean(noise[prefix_n:].astype(np.float64) ** 2)), 1e-12)
                    )
                )
                mix = (speech + noise * n_scale).astype(np.float32)
                pause_s = float(pause_prefix_seconds)
                target_def = "delayed_onset_speech"
            elif scenario == "clean":
                speech = _fit_waveform(sp_wav, base_len, rng)
                mix = speech.copy()
                target_def = "dry_speech"
            elif scenario == "noise_only":
                noise = _fit_waveform(no_wav, base_len, rng)
                speech = np.zeros_like(noise)
                mix = noise.copy()
                target_def = "zero_silence"
            elif scenario == "reverb":
                speech = _fit_waveform(sp_wav, base_len, rng)
                noise = _fit_waveform(no_wav, base_len, rng)
                if rr_item is not None:
                    rir_wav, _ = sf.read(rr_item["abs_path"], dtype="float32", always_2d=False)
                else:
                    rir_wav = _make_synthetic_rir(decay_samples=80.0 + 15.0 * s_idx + 5.0 * k)
                rev_speech = _convolve_rir(speech, rir_wav)
                snr_db = 5.0
                scaled_noise = _scale_noise_to_snr(rev_speech, noise, snr_db)
                mix = (rev_speech + scaled_noise).astype(np.float32)
                target_def = "dry_aligned_speech"
            else:
                speech = _fit_waveform(sp_wav, base_len, rng)
                noise = _fit_waveform(no_wav, base_len, rng)
                snr_db = 2.5
                scaled_noise = _scale_noise_to_snr(speech, noise, snr_db)
                mix = (speech + scaled_noise).astype(np.float32)
                target_def = "dry_speech"

            mix, speech, mix_gain = _apply_peak_headroom(mix, speech)

            clip_id = f"{split}_{scenario}_{k:02d}"
            rel_mix = f"audio/{split}/{clip_id}_mix.wav"
            rel_clean = f"audio/{split}/{clip_id}_clean.wav"
            abs_mix = output_dir / rel_mix
            abs_clean = output_dir / rel_clean
            abs_mix.parent.mkdir(parents=True, exist_ok=True)
            sf.write(abs_mix, mix, sr, subtype="PCM_16")
            sf.write(abs_clean, speech, sr, subtype="PCM_16")

            stats = validate_audio_clip(abs_mix, expected_sr=sr, allow_silence=False)
            validate_audio_clip(
                abs_clean,
                expected_sr=sr,
                allow_silence=(scenario == "noise_only"),
            )

            rir_id_val: str | None = None
            if scenario == "reverb":
                rir_id_val = (
                    rr_item["entity_id"] if rr_item is not None else f"synthetic_rir_{split}_{k}"
                )

            splits[split].append(
                {
                    "id": clip_id,
                    "scenario": scenario,
                    "speaker_id": sp_item["entity_id"] if scenario != "noise_only" else None,
                    "noise_id": no_item["entity_id"] if scenario != "clean" else None,
                    "rir_id": rir_id_val,
                    "source_speech_id": sp_item["clip_id"] if scenario != "noise_only" else None,
                    "source_noise_id": no_item["clip_id"] if scenario != "clean" else None,
                    "speech_relpath": sp_item["relpath"] if scenario != "noise_only" else None,
                    "noise_relpath": no_item["relpath"] if scenario != "clean" else None,
                    "rir_relpath": rr_item["relpath"] if (scenario == "reverb" and rr_item is not None) else None,
                    "speech_content_sha256": sp_item["content_sha256"] if scenario != "noise_only" else None,
                    "noise_content_sha256": no_item["content_sha256"] if scenario != "clean" else None,
                    "snr_db": snr_db,
                    "mix_gain": round(mix_gain, 6),
                    "target_definition": target_def,
                    "pause_prefix_seconds": pause_s,
                    "valid_region_samples": [0, stats["samples"]],
                    "seed": clip_seed,
                    "mix_relpath": rel_mix,
                    "clean_relpath": rel_clean,
                    "file_sha256": stats["file_sha256"],
                    "content_sha256": stats["content_sha256"],
                    "samples": stats["samples"],
                }
            )

    validate_splits_and_exclusion(
        splits,
        exclusion_ids=excl_ids,
        exclusion_sha256=excl_sha,
        exclusion_content_shas=excl_content_shas,
        exclusion_file_shas=excl_file_shas,
    )

    manifest: dict[str, Any] = {
        "schema_version": "m1-frozen-splits-v1",
        "audio_origin": audio_origin,
        "natural_speech_quality_proof": audio_origin == "public_natural_speech",
        "rir_origin": "imported_rir" if rir_dir is not None else "synthetic_room_ir",
        "seed": int(seed),
        "sample_rate": sr,
        "scenarios": list(REQUIRED_SCENARIOS),
        "exclusion_sha256": excl_sha,
        "exclusion_ids": sorted(excl_ids),
        "exclusion_shas": sorted(excl_content_shas | excl_file_shas),
        "splits": splits,
    }
    digest = _write_frozen_manifests(output_dir, manifest)

    report = {
        "schema_version": "m1-import-report-v1",
        "manifest_sha256": digest,
        "audio_origin": audio_origin,
        "accepted_counts": {
            "speech": len(speech_items),
            "noise": len(noise_items),
            "rir": sum(len(v) for v in rir_splits.values()) if rir_splits is not None else 0,
        },
        "rejected": {
            "speech": speech_rej,
            "noise": noise_rej,
            "rir": rir_rej,
        },
    }
    (output_dir / "import_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest, digest


def download_and_verify(
    url: str,
    dest_path: Path,
    expected_sha256: str | None = None,
    *,
    timeout: float = 30.0,
    chunk_size: int = 65536,
) -> Path:
    """Resumable HTTP(S) file download with SHA-256 verification.

    Fails loudly on network, HTTP, or checksum errors without creating fake empty
    success directories or incomplete target files.
    """
    if expected_sha256 is not None and not is_valid_sha256_hex(expected_sha256.lower()):
        raise ValueError(f"Invalid expected_sha256: {expected_sha256!r}")

    if dest_path.exists():
        if expected_sha256 is None:
            return dest_path
        existing_sha = sha256_file(dest_path)
        if existing_sha == expected_sha256.lower():
            return dest_path
        raise ValueError(
            f"Existing file checksum mismatch for {dest_path.name}: "
            f"{existing_sha} != {expected_sha256.lower()}"
        )

    part_path = dest_path.with_name(dest_path.name + ".part")
    resume_offset = part_path.stat().st_size if part_path.exists() else 0
    headers: dict[str, str] = {}
    if resume_offset > 0:
        headers["Range"] = f"bytes={resume_offset}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status not in (200, 206):
                raise RuntimeError(f"Unexpected HTTP status {status} downloading {url}")
            mode = "ab" if (resume_offset > 0 and status == 206) else "wb"
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            bytes_written = 0
            with part_path.open(mode) as fh:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    fh.write(chunk)
                    bytes_written += len(chunk)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Download failed for {url}: {exc}") from exc

    if not part_path.exists() or part_path.stat().st_size == 0:
        if part_path.exists():
            part_path.unlink()
        raise RuntimeError(f"Downloaded empty response from {url}")

    actual_sha = sha256_file(part_path)
    if expected_sha256 is not None and actual_sha != expected_sha256.lower():
        part_path.unlink()
        raise ValueError(
            f"SHA-256 verification failed for {url}: {actual_sha} != {expected_sha256.lower()}"
        )

    part_path.replace(dest_path)
    return dest_path


def _resolve_input_path(raw: str | None, data_root: Path | None) -> Path | None:
    if raw is None:
        return None
    p = Path(raw)
    if not p.is_absolute() and data_root is not None:
        return data_root / p
    return p


def _cmd_build_micro(args: argparse.Namespace) -> int:
    exclusion = load_exclusion_list(args.exclusion_json) if args.exclusion_json else None
    manifest, digest = build_deterministic_micro_package(
        args.output_dir,
        seed=args.seed,
        exclusion_list=exclusion,
        pause_prefix_seconds=args.pause_prefix_seconds,
    )
    summary = {
        "command": "build-micro",
        "audio_origin": manifest["audio_origin"],
        "natural_speech_quality_proof": manifest["natural_speech_quality_proof"],
        "seed": manifest["seed"],
        "manifest_sha256": digest,
        "counts": {k: len(v) for k, v in manifest["splits"].items()},
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_import_local(args: argparse.Namespace) -> int:
    cfg: dict[str, Any] = {}
    if args.config is not None:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))

    env_root = os.environ.get("LBMCRN_DATA_ROOT")
    data_root = Path(env_root) if env_root else None

    speech_dir = _resolve_input_path(args.speech_dir or cfg.get("speech_dir"), data_root)
    noise_dir = _resolve_input_path(args.noise_dir or cfg.get("noise_dir"), data_root)
    rir_dir = _resolve_input_path(args.rir_dir or cfg.get("rir_dir"), data_root)
    output_dir = _resolve_input_path(args.output_dir or cfg.get("output_dir"), data_root)
    excl_path = _resolve_input_path(args.exclusion_json or cfg.get("exclusion_json"), data_root)

    if speech_dir is None or noise_dir is None or output_dir is None:
        raise SystemExit(
            "import-local requires --speech-dir, --noise-dir, and --output-dir (via CLI or --config)"
        )

    manifest, digest = import_local_dataset(
        speech_dir=speech_dir,
        noise_dir=noise_dir,
        output_dir=output_dir,
        rir_dir=rir_dir,
        exclusion_path=excl_path,
        seed=args.seed if args.seed is not None else int(cfg.get("seed", 43)),
        audio_origin=args.audio_origin or cfg.get("audio_origin", "public_natural_speech"),
        pause_prefix_seconds=args.pause_prefix_seconds,
        strict_hygiene=args.strict_hygiene,
    )
    summary = {
        "command": "import-local",
        "audio_origin": manifest["audio_origin"],
        "natural_speech_quality_proof": manifest["natural_speech_quality_proof"],
        "manifest_sha256": digest,
        "counts": {k: len(v) for k, v in manifest["splits"].items()},
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.exclusion_json is not None:
        excl = load_exclusion_list(args.exclusion_json)
        excl_ids = excl.excluded_ids
        excl_sha = excl.exclusion_sha256
        excl_content = excl.excluded_content_shas
        excl_files = excl.excluded_file_shas
    else:
        excl_ids = frozenset(manifest.get("exclusion_ids", []))
        excl_sha = manifest.get("exclusion_sha256", HISTORICAL_EXCLUSION_SHA256)
        excl_content = frozenset(manifest.get("exclusion_shas", []))
        excl_files = excl_content

    validate_splits_and_exclusion(
        manifest["splits"],
        exclusion_ids=excl_ids,
        exclusion_sha256=excl_sha,
        exclusion_content_shas=excl_content,
        exclusion_file_shas=excl_files,
    )
    digest = sha256_file(args.manifest)
    print(
        json.dumps(
            {
                "command": "verify",
                "status": "ok",
                "manifest_sha256": digest,
                "exclusion_sha256": excl_sha,
                "counts": {k: len(v) for k, v in manifest["splits"].items()},
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cmd_registry(args: argparse.Namespace) -> int:
    reg = load_registry()
    rows = list_datasets(track=args.track, role=args.role, registry=reg)
    out = {
        "schema_version": reg["schema_version"],
        "exclusion_sha256": reg["exclusion_contract"]["historical_sha256"],
        "count": len(rows),
        "datasets": [
            {
                "id": r["id"],
                "track": r.get("track"),
                "role": r["role"],
                "audio_origin": r.get("audio_origin"),
                "license": r["license"],
                "status": r["status"],
            }
            for r in rows
        ],
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m data.prepare",
        description="LBMCRN M1 reproducible data preparation, anti-leakage verification, and micro-package CLI.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_micro = sub.add_parser(
        "build-micro",
        help="Generate deterministic synthetic_dsp_smoke micro-package with frozen splits.",
    )
    p_micro.add_argument("--output-dir", type=Path, required=True)
    p_micro.add_argument("--seed", type=int, default=43)
    p_micro.add_argument("--pause-prefix-seconds", type=float, default=3.2)
    p_micro.add_argument("--exclusion-json", type=Path, default=None)
    p_micro.set_defaults(func=_cmd_build_micro)

    for alias in ("import-local", "prepare"):
        p_imp = sub.add_parser(
            alias,
            help="Ingest local speech/noise/RIR directories into isolated, frozen train/dev/test splits.",
        )
        p_imp.add_argument("--speech-dir", type=str, default=None)
        p_imp.add_argument("--noise-dir", type=str, default=None)
        p_imp.add_argument("--rir-dir", type=str, default=None)
        p_imp.add_argument("--output-dir", type=str, default=None)
        p_imp.add_argument("--exclusion-json", type=str, default=None)
        p_imp.add_argument("--config", type=Path, default=None)
        p_imp.add_argument("--seed", type=int, default=43)
        p_imp.add_argument("--audio-origin", type=str, default="public_natural_speech")
        p_imp.add_argument("--pause-prefix-seconds", type=float, default=3.2)
        p_imp.add_argument("--strict-hygiene", action="store_true")
        p_imp.set_defaults(func=_cmd_import_local)

    p_ver = sub.add_parser(
        "verify", help="Verify a frozen_splits.json manifest for leakage and exclusions."
    )
    p_ver.add_argument("--manifest", type=Path, required=True)
    p_ver.add_argument("--exclusion-json", type=Path, default=None)
    p_ver.set_defaults(func=_cmd_verify)

    p_reg = sub.add_parser("registry", help="Validate and list entries in data/registry.json.")
    p_reg.add_argument("--track", type=str, default=None)
    p_reg.add_argument("--role", type=str, default=None)
    p_reg.set_defaults(func=_cmd_registry)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
