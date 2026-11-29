"""Dataset registry validation, lookup, and B4 volume-reporting guards for LBMCRN."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

REGISTRY_PATH = Path(__file__).resolve().parent / "registry.json"

VALID_ROLES = ("speech", "noise", "rir")
VALID_AUDIO_ORIGINS = (
    "public_natural_speech",
    "public_natural_noise",
    "public_natural_rir",
    "synthetic_dsp_smoke",
    "derived_speech_noise",
)
REQUIRED_DATASET_FIELDS = (
    "id",
    "role",
    "source_url",
    "license",
    "version",
    "archive_sha256",
    "requires_auth",
    "offline_import_supported",
    "relative_root",
    "status",
)

HISTORICAL_EXCLUSION_SHA256 = (
    "57c93f7659cc73fa55a0ce0bd6ca058e8841e589f4621e6c0ae8f607d167dc15"
)
B4_READIN_HOURS = 1103.065
B4_EFF_SUPERVISION_HOURS = 600.002

_UNIX_PRIVATE_PREFIXES = ("home", "Users", "data", "mnt", "opt")
_PRIVATE_PATH_RE = re.compile(
    r"(/(?:"
    + "|".join(_UNIX_PRIVATE_PREFIXES)
    + r")/[A-Za-z0-9._-]+|[A-Za-z]:\\+Users\\+)"
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def contains_private_path(text: str) -> str | None:
    """Return the first private filesystem path fragment found in text, or None."""
    match = _PRIVATE_PATH_RE.search(text)
    return match.group(0) if match else None


def is_valid_sha256_hex(value: str) -> bool:
    """Return True if value is a 64-character lowercase SHA-256 hex digest."""
    return isinstance(value, str) and bool(_HEX64_RE.match(value))


def validate_registry(registry: dict[str, Any]) -> None:
    """Validate dataset registry schema, relative roots, and privacy/license invariants."""
    if not isinstance(registry, dict):
        raise ValueError("Registry payload must be a JSON object")
    for key in ("schema_version", "datasets"):
        if key not in registry:
            raise ValueError(f"Registry missing top-level key: {key}")

    datasets = registry["datasets"]
    if not isinstance(datasets, list) or len(datasets) < 1:
        raise ValueError("Registry 'datasets' must be a non-empty list")

    excl_contract = registry.get("exclusion_contract")
    if excl_contract is not None:
        if not isinstance(excl_contract, dict):
            raise ValueError("Registry 'exclusion_contract' must be a JSON object")
        sha = excl_contract.get("historical_sha256", "")
        if not is_valid_sha256_hex(sha):
            raise ValueError(f"Invalid exclusion_contract.historical_sha256: {sha!r}")

    seen_ids: set[str] = set()
    for entry in datasets:
        if not isinstance(entry, dict):
            raise ValueError("Every dataset entry must be a JSON object")
        ds_id = entry.get("id")
        for field in REQUIRED_DATASET_FIELDS:
            if field not in entry:
                raise ValueError(f"Dataset entry missing field {field}: {ds_id!r}")
        if not isinstance(ds_id, str) or not ds_id.strip():
            raise ValueError("Dataset entry 'id' must be a non-empty string")
        if ds_id in seen_ids:
            raise ValueError(f"Duplicate dataset id in registry: {ds_id!r}")
        seen_ids.add(ds_id)

        role = entry["role"]
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role {role!r} for dataset {ds_id!r}")

        audio_origin = entry.get("audio_origin")
        if audio_origin is not None and audio_origin not in VALID_AUDIO_ORIGINS:
            raise ValueError(
                f"Invalid audio_origin {audio_origin!r} for dataset {ds_id!r}"
            )

        for non_empty in ("source_url", "license", "version", "archive_sha256", "status"):
            val = entry[non_empty]
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    f"Dataset {ds_id!r} field {non_empty!r} must be a non-empty string"
                )

        for bool_field in ("requires_auth", "offline_import_supported"):
            if not isinstance(entry[bool_field], bool):
                raise ValueError(
                    f"Dataset {ds_id!r} field {bool_field!r} must be a boolean"
                )

        rel_root = entry["relative_root"]
        if not isinstance(rel_root, str) or not rel_root.strip():
            raise ValueError(f"Dataset {ds_id!r} has empty relative_root")
        rel_path = Path(rel_root)
        if rel_path.is_absolute() or rel_root.startswith(("/", "\\")) or ":" in rel_root:
            raise ValueError(
                f"Absolute path forbidden in registry relative_root: {rel_root!r}"
            )
        if ".." in rel_path.parts:
            raise ValueError(
                f"Parent directory traversal forbidden in relative_root: {rel_root!r}"
            )

        leaked = contains_private_path(json.dumps(entry, sort_keys=True))
        if leaked is not None:
            raise ValueError(
                f"Private path {leaked!r} leaked into registry entry {ds_id!r}"
            )


def load_registry(path: Path | None = None) -> dict[str, Any]:
    """Load and validate the dataset registry JSON file."""
    reg_path = path or REGISTRY_PATH
    payload = json.loads(reg_path.read_text(encoding="utf-8"))
    validate_registry(payload)
    return payload


def get_dataset(
    dataset_id: str, registry: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Look up a dataset entry by its unique ID."""
    reg = registry if registry is not None else load_registry()
    for entry in reg["datasets"]:
        if entry["id"] == dataset_id:
            return entry
    raise KeyError(f"Unknown dataset id: {dataset_id!r}")


def list_datasets(
    *,
    track: str | None = None,
    role: str | None = None,
    audio_origin: str | None = None,
    registry: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Filter registry datasets by track, role, and/or audio_origin."""
    reg = registry if registry is not None else load_registry()
    out: list[dict[str, Any]] = []
    for entry in reg["datasets"]:
        if track is not None and entry.get("track") != track:
            continue
        if role is not None and entry["role"] != role:
            continue
        if audio_origin is not None and entry.get("audio_origin") != audio_origin:
            continue
        out.append(entry)
    return out


def build_data_volume_report(
    *,
    readin_hours: float,
    effective_supervision_hours: float,
    new_source_hours: float | None = None,
    deduplicated_coverage_hours: float | None = None,
    supervision_mask_consistent: bool = True,
    clip_count: int | None = None,
) -> dict[str, Any]:
    """Build a B4-denominator data-volume report separating read-in and supervision hours."""
    if readin_hours < 0.0 or effective_supervision_hours < 0.0:
        raise ValueError("Data volume hours must be non-negative")
    report: dict[str, Any] = {
        "baseline_name": "S-M P300/B4 seed17",
        "readin_denominator_hours": B4_READIN_HOURS,
        "effective_supervision_denominator_hours": B4_EFF_SUPERVISION_HOURS,
        "readin_hours": round(float(readin_hours), 6),
        "effective_supervision_hours": round(float(effective_supervision_hours), 8),
        "readin_pct_of_b4": round(100.0 * float(readin_hours) / B4_READIN_HOURS, 4),
        "effective_supervision_pct_of_b4": round(
            100.0 * float(effective_supervision_hours) / B4_EFF_SUPERVISION_HOURS, 4
        ),
        "supervision_mask_consistent": bool(supervision_mask_consistent),
    }
    if new_source_hours is not None:
        report["new_source_hours"] = round(float(new_source_hours), 6)
    if deduplicated_coverage_hours is not None:
        report["deduplicated_coverage_hours"] = round(
            float(deduplicated_coverage_hours), 6
        )
    if clip_count is not None:
        report["clip_count"] = int(clip_count)
    validate_data_volume_report(report)
    return report


def validate_data_volume_report(report: dict[str, Any]) -> None:
    """Verify B4 read-in (1103.065h) and supervision (600.002h) denominators are never swapped."""
    required = (
        "readin_denominator_hours",
        "effective_supervision_denominator_hours",
        "readin_hours",
        "effective_supervision_hours",
        "readin_pct_of_b4",
        "effective_supervision_pct_of_b4",
    )
    for key in required:
        if key not in report:
            raise ValueError(f"Data volume report missing field: {key}")

    if not math.isclose(
        float(report["readin_denominator_hours"]), B4_READIN_HOURS, abs_tol=1e-3
    ):
        raise ValueError(
            f"Wrong read-in denominator: {report['readin_denominator_hours']} "
            f"(expected {B4_READIN_HOURS})"
        )
    if not math.isclose(
        float(report["effective_supervision_denominator_hours"]),
        B4_EFF_SUPERVISION_HOURS,
        abs_tol=1e-3,
    ):
        raise ValueError(
            f"Wrong effective-supervision denominator: "
            f"{report['effective_supervision_denominator_hours']} "
            f"(expected {B4_EFF_SUPERVISION_HOURS})"
        )

    readin_h = float(report["readin_hours"])
    sup_h = float(report["effective_supervision_hours"])
    if readin_h < 0.0 or sup_h < 0.0:
        raise ValueError("Data volume hours must be non-negative")

    exp_readin_pct = 100.0 * readin_h / B4_READIN_HOURS
    exp_sup_pct = 100.0 * sup_h / B4_EFF_SUPERVISION_HOURS
    if not math.isclose(float(report["readin_pct_of_b4"]), exp_readin_pct, abs_tol=0.05):
        raise ValueError(
            f"Read-in % mismatch (possible denominator swap): "
            f"{report['readin_pct_of_b4']} != {exp_readin_pct:.4f}"
        )
    if not math.isclose(
        float(report["effective_supervision_pct_of_b4"]), exp_sup_pct, abs_tol=0.05
    ):
        raise ValueError(
            f"Effective-supervision % mismatch (possible denominator swap): "
            f"{report['effective_supervision_pct_of_b4']} != {exp_sup_pct:.4f}"
        )
