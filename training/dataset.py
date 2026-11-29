"""Deterministic paired audio dataset and resumable multi-worker sampler."""
from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _fit_waveform_pair(
    mix: np.ndarray,
    clean: np.ndarray,
    seq_len: int,
    offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically crop or right-zero-pad a waveform pair to exact seq_len."""
    n = min(int(mix.size), int(clean.size))
    mix = np.ascontiguousarray(mix[:n], dtype=np.float32)
    clean = np.ascontiguousarray(clean[:n], dtype=np.float32)

    if n >= seq_len:
        start = min(max(int(offset), 0), n - seq_len)
        return mix[start : start + seq_len].copy(), clean[start : start + seq_len].copy()

    out_mix = np.zeros(seq_len, dtype=np.float32)
    out_clean = np.zeros(seq_len, dtype=np.float32)
    out_mix[:n] = mix
    out_clean[:n] = clean
    return out_mix, out_clean


class PairedAudioDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset reading M1 frozen_splits.json paired mix/clean WAV files."""

    def __init__(
        self,
        data_dir: Path | str,
        split: str = "train",
        seq_len: int = 12800,
        *,
        manifest_path: Path | str | None = None,
        crop_offset: int = 0,
        expected_sr: int = 16000,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.manifest_path = (
            Path(manifest_path) if manifest_path is not None else self.data_dir / "frozen_splits.json"
        )
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Dataset manifest not found: {self.manifest_path}")
        if seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {seq_len}")

        self.manifest_sha256 = _sha256_file(self.manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        splits = self.manifest.get("splits")
        if not isinstance(splits, dict) or split not in splits:
            raise ValueError(f"Split {split!r} not found in {self.manifest_path.name}")
        self.rows: list[dict[str, Any]] = list(splits[split])
        if not self.rows:
            raise ValueError(f"Split {split!r} is empty in {self.manifest_path.name}")

        self.split = split
        self.seq_len = int(seq_len)
        self.crop_offset = int(crop_offset)
        self.expected_sr = int(expected_sr)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx % len(self.rows)]
        mix_path = self.data_dir / row["mix_relpath"]
        clean_path = self.data_dir / row["clean_relpath"]

        mix_raw, sr_mix = sf.read(mix_path, dtype="float32", always_2d=False)
        clean_raw, sr_clean = sf.read(clean_path, dtype="float32", always_2d=False)
        if sr_mix != self.expected_sr or sr_clean != self.expected_sr:
            raise ValueError(
                f"Sample rate mismatch for {row['id']}: mix={sr_mix}, clean={sr_clean}, expected={self.expected_sr}"
            )
        if mix_raw.ndim == 2:
            mix_raw = mix_raw[:, 0]
        if clean_raw.ndim == 2:
            clean_raw = clean_raw[:, 0]

        mix_arr, clean_arr = _fit_waveform_pair(
            mix_raw, clean_raw, self.seq_len, offset=self.crop_offset
        )

        snr_raw = row.get("snr_db")
        snr_db = float(snr_raw) if snr_raw is not None else float("nan")
        recording_id = str(row.get("recording_id") or row.get("source_speech_id") or row["id"])

        return {
            "id": str(row["id"]),
            "recording_id": recording_id,
            "scenario": str(row.get("scenario", "unknown")),
            "mix": torch.from_numpy(mix_arr),
            "clean": torch.from_numpy(clean_arr),
            "snr_db": snr_db,
        }


def build_deterministic_order(num_items: int, total_samples: int, seed: int) -> list[int]:
    """Generate a prefix-invariant deterministic sample index stream across epochs.

    For any total_samples_1 <= total_samples_2 with the same (num_items, seed),
    build_deterministic_order(num_items, total_samples_1, seed) equals the prefix
    of build_deterministic_order(num_items, total_samples_2, seed), enabling exact
    multi-worker resume even when extending total_steps.
    """
    if num_items <= 0:
        raise ValueError(f"num_items must be > 0, got {num_items}")
    if total_samples < 0:
        raise ValueError(f"total_samples must be >= 0, got {total_samples}")

    rng = np.random.default_rng(int(seed))
    order: list[int] = []
    while len(order) < total_samples:
        order.extend(int(i) for i in rng.permutation(num_items))
    return order[:total_samples]


class ResumableOrderSampler(Sampler[int]):
    """Deterministic index sampler with an explicit cursor for exact resume."""

    def __init__(self, order: Sequence[int], start_index: int = 0) -> None:
        self.order = [int(i) for i in order]
        if start_index < 0 or start_index > len(self.order):
            raise ValueError(
                f"start_index {start_index} out of bounds for order of length {len(self.order)}"
            )
        self.start_index = int(start_index)

    def __iter__(self) -> Iterator[int]:
        return iter(self.order[self.start_index :])

    def __len__(self) -> int:
        return max(0, len(self.order) - self.start_index)


def seed_worker(worker_id: int) -> None:
    """Deterministically seed Python and NumPy RNGs inside each DataLoader worker."""
    _ = worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
