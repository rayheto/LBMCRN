"""Content-addressed evaluation row cache keyed strictly by checkpoint SHA-256."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from evaluation.metrics import IMPL_VERSION, PROTOCOL_VERSION

_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
CACHE_KEY_SCHEMA = "sha256(checkpoint_sha256|input_sha256|protocol_version|impl_version)"


def is_valid_sha256(sha256_hex: str) -> bool:
    """Return True iff `sha256_hex` is a valid 64-character hexadecimal SHA-256 digest."""
    return (
        isinstance(sha256_hex, str)
        and len(sha256_hex) == 64
        and all(ch in _HEX_CHARS for ch in sha256_hex)
    )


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


def make_cache_key(
    checkpoint_sha256: str,
    input_sha256: str,
    protocol_version: str = PROTOCOL_VERSION,
    impl_version: str = IMPL_VERSION,
) -> str:
    """Build a collision-resistant cache key bound to checkpoint SHA-256, input SHA-256, and protocol."""
    if not is_valid_sha256(checkpoint_sha256):
        raise ValueError(
            "Cache key requires a full 64-char hex checkpoint SHA-256; "
            f"got {checkpoint_sha256!r}"
        )
    if not is_valid_sha256(input_sha256):
        raise ValueError(
            f"Cache key requires a full 64-char hex input SHA-256; got {input_sha256!r}"
        )
    if not isinstance(protocol_version, str) or not protocol_version.strip():
        raise ValueError("Cache key requires a non-empty protocol_version")
    if not isinstance(impl_version, str) or not impl_version.strip():
        raise ValueError("Cache key requires a non-empty impl_version")

    payload = (
        f"{checkpoint_sha256.lower()}|{input_sha256.lower()}|"
        f"{protocol_version}|{impl_version}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


make_eval_cache_key = make_cache_key


class EvalRowCache:
    """Persistent JSONL row cache strictly isolated by checkpoint_sha256 and input_sha256."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        *,
        protocol_version: str = PROTOCOL_VERSION,
        impl_version: str = IMPL_VERSION,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.protocol_version = protocol_version
        self.impl_version = impl_version
        self.key_schema = CACHE_KEY_SCHEMA
        self.cache_file = (
            self.cache_dir / "eval_row_cache.jsonl" if self.cache_dir is not None else None
        )
        self._entries: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        self._load_entries_by_checkpoint_sha256()

    def _load_entries_by_checkpoint_sha256(self) -> None:
        """Load persisted JSONL entries, ignoring any record missing a verified checkpoint_sha256 key."""
        if self.cache_file is None or not self.cache_file.exists():
            return
        for line in self.cache_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            ckpt_sha = rec.get("checkpoint_sha256")
            inp_sha = rec.get("input_sha256")
            proto = rec.get("protocol_version")
            impl = rec.get("impl_version")
            if not (is_valid_sha256(ckpt_sha) and is_valid_sha256(inp_sha)):
                continue
            if proto != self.protocol_version or impl != self.impl_version:
                continue
            expected_key = make_cache_key(
                checkpoint_sha256=ckpt_sha,
                input_sha256=inp_sha,
                protocol_version=proto,
                impl_version=impl,
            )
            if rec.get("cache_key") != expected_key:
                continue
            if not isinstance(rec.get("row"), dict):
                continue
            self._entries[expected_key] = rec

    def get(
        self,
        *,
        checkpoint_sha256: str,
        input_sha256: str,
    ) -> dict[str, Any] | None:
        """Look up a cached evaluation row strictly matching checkpoint_sha256 and input_sha256."""
        key = make_cache_key(
            checkpoint_sha256=checkpoint_sha256,
            input_sha256=input_sha256,
            protocol_version=self.protocol_version,
            impl_version=self.impl_version,
        )
        rec = self._entries.get(key)
        if (
            rec is not None
            and rec.get("checkpoint_sha256") == checkpoint_sha256.lower()
            and rec.get("input_sha256") == input_sha256.lower()
        ):
            self.hits += 1
            return copy.deepcopy(rec["row"])
        self.misses += 1
        return None

    def put(
        self,
        *,
        checkpoint_sha256: str,
        input_sha256: str,
        row: dict[str, Any],
    ) -> str:
        """Store an evaluation row keyed by checkpoint_sha256 and input_sha256."""
        key = make_cache_key(
            checkpoint_sha256=checkpoint_sha256,
            input_sha256=input_sha256,
            protocol_version=self.protocol_version,
            impl_version=self.impl_version,
        )
        rec = {
            "cache_key": key,
            "checkpoint_sha256": checkpoint_sha256.lower(),
            "input_sha256": input_sha256.lower(),
            "protocol_version": self.protocol_version,
            "impl_version": self.impl_version,
            "row": copy.deepcopy(row),
        }
        self._entries[key] = rec
        if self.cache_file is not None:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
        return key

    def reset_stats(self) -> None:
        """Reset hit/miss counters while preserving checkpoint_sha256-indexed entries."""
        self.hits = 0
        self.misses = 0

    def stats(self) -> dict[str, Any]:
        """Return cache hit/miss statistics and the checkpoint_sha256 key schema."""
        return {
            "cache_hits": int(self.hits),
            "cache_misses": int(self.misses),
            "entries": len(self._entries),
            "key_schema": "sha256(checkpoint_sha256|input_sha256|protocol_version|impl_version)",
        }
