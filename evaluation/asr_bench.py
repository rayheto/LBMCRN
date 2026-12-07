"""Bilingual (English + Chinese) multi-engine ASR benchmark harness.

The harness reads a JSONL manifest, optionally enhances each noisy utterance at
several observation-adding operating points, transcribes the resulting waveform
with a pluggable ASR backend, and reports WER / CER together with paired
bootstrap confidence intervals against the raw noisy baseline
(``observation_adding=1.0``).

Observation adding follows Eq. (17) of arXiv:2404.14860v1::

    s_OA = (1 - omega) * s_hat + omega * y

so ``omega=0.0`` is the pure enhanced output and ``omega=1.0`` is the raw
observed noisy signal. At ``omega=1.0`` the enhancement model is not run at all;
it is the raw-noisy reference used for ``werr_vs_noisy`` / ``cerr_vs_noisy`` and
the paired bootstrap test.

Every waveform handed to an ASR backend passes through the repository's exact
PCM16 protocol:

    y_pcm = clip(rint(float64(y) * 32768.0), -32768, 32767) / 32768.0

Normalization rules (deliberately explicit, because WER/CER depend on them):

English WER
    Lower-case the transcript, delete every Unicode punctuation character
    (category ``P*``), then split on whitespace. Tokens are whitespace-delimited
    words. ``wer = (S + D + I) / ref_words``.

Chinese CER
    Delete whitespace and Unicode punctuation (category ``P*``). Every CJK (and
    any other non-ASCII, non-punctuation) character becomes one token. Runs of
    ASCII alphanumeric characters stay together as one lower-cased token, so
    ``"AI2024版"`` tokenizes to ``["ai2024", "版"]``. ``cer = (S + D + I) /
    ref_chars``.

Both metrics use an exact Levenshtein edit-distance dynamic program for the
substitution / deletion / insertion counts. ``jiwer`` is used as an optional
cross-check when installed; the built-in DP is the source of truth.

The module is import-safe without any optional ASR package; all backends are
lazily imported. Run it with::

    python -m evaluation.asr_bench --manifest manifest.jsonl \
        --engine mock --observation-adding 0.0 0.3 0.5 1.0 \
        --output report.json --markdown report.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from evaluation.metrics import (
    EVAL_BURN_IN_SAMPLES,
    EVAL_TAIL_SAMPLES,
    SAMPLE_RATE,
    compute_orthogonal_decomposition,
    compute_si_sdr_db,
    pcm16_to_float64,
    quantize_pcm16_exact,
    scoring_region,
)

SCHEMA_VERSION = "lbmcrn-asr-bench-v1"
VALID_LANGUAGES: tuple[str, ...] = ("en", "zh")
VALID_ENGINES: tuple[str, ...] = (
    "whisper",
    "sherpa_zipformer",
    "sherpa_sensevoice",
    "sherpa_paraformer",
    "vosk",
    "mock",
)
VALID_ENHANCERS: tuple[str, ...] = ("identity", "mock", "lbmcrn")
DEFAULT_OBSERVATION_ADDING_VALUES: tuple[float, ...] = (0.0, 0.3, 0.5, 1.0)
DEFAULT_REFERENCE_OBSERVATION_ADDING = 1.0
DEFAULT_BOOTSTRAP_RESAMPLES = 1000
DEFAULT_BOOTSTRAP_SEED = 0
DEFAULT_FILTER_LENGTH = 512

_GROUP_KEYS: tuple[str, ...] = (
    "engine",
    "language",
    "observation_adding",
    "snr_bucket",
    "noise_type",
    "reverb",
    "is_clean_control",
)


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Utterance:
    """One manifest row with all paths resolved."""

    id: str
    language: str
    noisy_path: Path
    reference_text: str
    clean_path: Path | None = None
    noise_path: Path | None = None
    snr_db: float | None = None
    noise_type: str = "unspecified"
    reverb: bool | None = None
    is_clean_control: bool = False


def _coerce_bool(value: Any, *, field: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
    raise ValueError(f"Manifest field {field!r} must be a boolean, got {value!r}")


def _resolve_path(base: Path, raw: Any, *, field: str, row_id: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Manifest row {row_id!r}: {field!r} must be a non-empty path string")
    path = Path(raw)
    return path if path.is_absolute() else (base / path)


def load_manifest(path: str | Path) -> list[Utterance]:
    """Parse and validate a JSONL manifest, resolving paths relative to the file."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    base = manifest_path.resolve().parent

    utterances: list[Utterance] = []
    seen_ids: set[str] = set()
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{manifest_path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"{manifest_path}:{line_no}: manifest row must be a JSON object")

            row_id = str(raw.get("id", "")).strip()
            if not row_id:
                raise ValueError(f"{manifest_path}:{line_no}: missing non-empty 'id'")
            if row_id in seen_ids:
                raise ValueError(f"{manifest_path}:{line_no}: duplicate id {row_id!r}")
            seen_ids.add(row_id)

            language = str(raw.get("language", "")).strip().lower()
            if language not in VALID_LANGUAGES:
                raise ValueError(
                    f"{manifest_path}:{line_no}: language must be one of {VALID_LANGUAGES}, got {language!r}"
                )
            reference_text = raw.get("reference_text")
            if not isinstance(reference_text, str) or not reference_text.strip():
                raise ValueError(f"{manifest_path}:{line_no}: missing non-empty 'reference_text'")

            snr_raw = raw.get("snr_db")
            if snr_raw is None:
                snr_db = None
            else:
                try:
                    snr_db = float(snr_raw)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{manifest_path}:{line_no}: invalid 'snr_db': {snr_raw!r}") from exc
                if not math.isfinite(snr_db):
                    raise ValueError(f"{manifest_path}:{line_no}: 'snr_db' must be finite")

            utterances.append(
                Utterance(
                    id=row_id,
                    language=language,
                    noisy_path=_resolve_path(base, raw.get("noisy_path"), field="noisy_path", row_id=row_id),
                    reference_text=reference_text,
                    clean_path=(
                        _resolve_path(base, raw["clean_path"], field="clean_path", row_id=row_id)
                        if raw.get("clean_path") is not None
                        else None
                    ),
                    noise_path=(
                        _resolve_path(base, raw["noise_path"], field="noise_path", row_id=row_id)
                        if raw.get("noise_path") is not None
                        else None
                    ),
                    snr_db=snr_db,
                    noise_type=str(raw.get("noise_type") or "unspecified"),
                    reverb=_coerce_bool(raw.get("reverb"), field="reverb"),
                    is_clean_control=bool(_coerce_bool(raw.get("is_clean_control"), field="is_clean_control")),
                )
            )
    if not utterances:
        raise ValueError(f"Manifest contains no utterances: {manifest_path}")
    return utterances


# --------------------------------------------------------------------------- #
# Audio I/O and PCM16 protocol
# --------------------------------------------------------------------------- #
def read_wav_mono_16k(path: str | Path) -> np.ndarray:
    """Read a mono 16 kHz WAV as float64 in [-1, 1)."""
    try:
        import soundfile as sf  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - soundfile is a hard CI dependency
        raise RuntimeError("soundfile is required to read benchmark wav files") from exc

    data, sample_rate = sf.read(str(path), dtype="float64", always_2d=False)
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{path}: expected mono audio, got shape {arr.shape}")
    if int(sample_rate) != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz audio, got {sample_rate} Hz")
    if arr.size == 0:
        raise ValueError(f"{path}: empty waveform")
    if not np.isfinite(arr).all():
        raise ValueError(f"{path}: waveform contains NaN or infinity")
    return arr


def apply_pcm16_protocol(waveform: np.ndarray) -> np.ndarray:
    """Apply the exact repository PCM16 quantization/dequantization protocol."""
    return pcm16_to_float64(quantize_pcm16_exact(np.asarray(waveform, dtype=np.float64)))


# --------------------------------------------------------------------------- #
# Enhancers
# --------------------------------------------------------------------------- #
class BaseEnhancer:
    """Enhancement front end used to generate observation-adding operating points."""

    name = "base"
    accepts_observation_adding = False

    def enhance(
        self,
        noisy: np.ndarray,
        *,
        sample_rate: int = SAMPLE_RATE,
        observation_adding: float | None = None,
    ) -> np.ndarray:
        raise NotImplementedError

    def apply(self, noisy: np.ndarray, observation_adding: float) -> np.ndarray:
        """Return the operating-point waveform for ``observation_adding`` (omega).

        With omega = 0.0 this is the pure enhancement output; with omega = 1.0 it
        is the raw observed noisy signal and the enhancement model is never
        invoked. For 0 < omega < 1 the offline time-domain observation adding
        ``(1 - omega) * est + omega * noisy`` is applied. Enhancers advertising
        ``accepts_observation_adding`` receive omega directly instead.
        """
        noisy_f = np.asarray(noisy, dtype=np.float64)
        omega = float(observation_adding)
        if not math.isfinite(omega) or not (0.0 <= omega <= 1.0):
            raise ValueError(f"observation_adding must be in [0, 1], got {observation_adding!r}")
        if omega == 1.0:
            return noisy_f.copy()
        if self.accepts_observation_adding:
            enhanced = self.enhance(noisy_f, sample_rate=SAMPLE_RATE, observation_adding=omega)
        else:
            estimate = self.enhance(noisy_f, sample_rate=SAMPLE_RATE, observation_adding=None)
            enhanced = (1.0 - omega) * np.asarray(estimate, dtype=np.float64) + omega * noisy_f
        out = np.asarray(enhanced, dtype=np.float64)
        if out.shape != noisy_f.shape:
            raise ValueError(
                f"Enhancer {self.name!r} changed the waveform length: {out.shape} != {noisy_f.shape}"
            )
        if not np.isfinite(out).all():
            raise ValueError(f"Enhancer {self.name!r} produced NaN or infinity")
        return out


class IdentityEnhancer(BaseEnhancer):
    """No-op enhancer; every observation adding collapses to the raw noisy signal."""

    name = "identity"

    def enhance(
        self,
        noisy: np.ndarray,
        *,
        sample_rate: int = SAMPLE_RATE,
        observation_adding: float | None = None,
    ) -> np.ndarray:
        return np.asarray(noisy, dtype=np.float64).copy()


class MockEnhancer(BaseEnhancer):
    """Deterministic zero-dependency enhancer used by tests.

    The dry estimate is ``0.5 * noisy``. It advertises ``accepts_observation_adding`` and
    directly returns ``(0.5 + 0.5 * omega) * noisy``, which is identical to the
    generic offline observation-adding path -- a useful equivalence check.
    """

    name = "mock"
    accepts_observation_adding = True

    def __init__(self) -> None:
        self.dry_calls = 0
        self.oa_calls = 0

    def enhance(
        self,
        noisy: np.ndarray,
        *,
        sample_rate: int = SAMPLE_RATE,
        observation_adding: float | None = None,
    ) -> np.ndarray:
        arr = np.asarray(noisy, dtype=np.float64)
        if observation_adding is None or float(observation_adding) == 0.0:
            self.dry_calls += 1
            return 0.5 * arr
        self.oa_calls += 1
        return (0.5 + 0.5 * float(observation_adding)) * arr


class LBMCRNEnhancer(BaseEnhancer):
    """Lazily load the repository LBMCRN checkpoint as the enhancement model."""

    name = "lbmcrn"
    accepts_observation_adding = False

    def __init__(self, checkpoint_dir: str | Path | None = None, device: str = "cpu") -> None:
        import torch  # type: ignore[import-not-found]

        from lbmcrn import CHECKPOINTS, LBMCRN  # noqa: PLC0415

        self._torch = torch
        self._device = device
        self._model = LBMCRN.from_pretrained(checkpoint_dir or CHECKPOINTS, device=device)

    def enhance(
        self,
        noisy: np.ndarray,
        *,
        sample_rate: int = SAMPLE_RATE,
        observation_adding: float | None = None,
    ) -> np.ndarray:
        tensor = self._torch.from_numpy(np.asarray(noisy, dtype=np.float32)).to(self._device)
        with self._torch.inference_mode():
            output = self._model(tensor)[0].cpu().numpy()
        return np.asarray(output, dtype=np.float64)


def create_enhancer(name: str, *, checkpoint_dir: str | Path | None = None, device: str = "cpu") -> BaseEnhancer:
    key = str(name).strip().lower()
    if key == "identity":
        return IdentityEnhancer()
    if key == "mock":
        return MockEnhancer()
    if key == "lbmcrn":
        return LBMCRNEnhancer(checkpoint_dir=checkpoint_dir, device=device)
    raise ValueError(f"Unknown enhancer {name!r}; expected one of {VALID_ENHANCERS}")


# --------------------------------------------------------------------------- #
# ASR backends
# --------------------------------------------------------------------------- #
class BaseASRBackend:
    """Lazily constructed ASR backend interface."""

    name = "base"

    def __init__(self, engine_args: Mapping[str, Any] | None = None) -> None:
        self.engine_args: dict[str, Any] = dict(engine_args or {})

    def transcribe(
        self,
        waveform: np.ndarray,
        *,
        language: str,
        sample_rate: int = SAMPLE_RATE,
    ) -> str:
        raise NotImplementedError

    def close(self) -> None:
        """Release backend resources (no-op by default)."""

    def _require(self, key: str) -> str:
        value = self.engine_args.get(key)
        if value is None or str(value).strip() == "":
            raise RuntimeError(f"ASR backend {self.name!r} requires engine arg {key!r} (e.g. --engine-arg {key}=PATH)")
        return str(value)


class MockASRBackend(BaseASRBackend):
    """Deterministic ASR stand-in requiring no packages or model downloads."""

    name = "mock"

    def __init__(self, engine_args: Mapping[str, Any] | None = None) -> None:
        super().__init__(engine_args)
        shared = self.engine_args.get("mock_transcript")
        default_en = str(shared) if shared is not None else "the quick brown fox jumps over the lazy dog"
        default_zh = str(shared) if shared is not None else "今天天气很好我们一起去公园散步"
        self._transcripts = {
            "en": str(self.engine_args.get("mock_transcript_en", default_en)),
            "zh": str(self.engine_args.get("mock_transcript_zh", default_zh)),
        }
        self.call_count = 0

    def transcribe(
        self,
        waveform: np.ndarray,
        *,
        language: str,
        sample_rate: int = SAMPLE_RATE,
    ) -> str:
        if language not in self._transcripts:
            raise ValueError(f"Mock backend does not support language {language!r}")
        self.call_count += 1
        return self._transcripts[language]


class WhisperBackend(BaseASRBackend):
    """``faster-whisper`` with deterministic decoding, falling back to openai-whisper."""

    name = "whisper"

    def __init__(self, engine_args: Mapping[str, Any] | None = None) -> None:
        super().__init__(engine_args)
        self.model_name = str(self.engine_args.get("model", "base"))
        self.device = str(self.engine_args.get("device", "cpu"))
        self.download_root = (
            str(self.engine_args["download_root"]) if self.engine_args.get("download_root") else None
        )
        self._impl = ""
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            self._model = WhisperModel(
                self.model_name,
                device=self.device,
                download_root=self.download_root,
            )
            self._impl = "faster-whisper"
        except ImportError:
            try:
                import whisper  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "whisper backend requires 'faster-whisper' or 'openai-whisper' to be installed"
                ) from exc
            kwargs: dict[str, Any] = {"device": self.device}
            if self.download_root is not None:
                kwargs["download_root"] = self.download_root
            self._model = whisper.load_model(self.model_name, **kwargs)
            self._impl = "openai-whisper"

    def transcribe(
        self,
        waveform: np.ndarray,
        *,
        language: str,
        sample_rate: int = SAMPLE_RATE,
    ) -> str:
        audio = np.asarray(waveform, dtype=np.float32)
        whisper_language = "zh" if language == "zh" else "en"
        if self._impl == "faster-whisper":
            segments, _info = self._model.transcribe(
                audio,
                language=whisper_language,
                beam_size=5,
                temperature=0.0,
                vad_filter=False,
            )
            return " ".join(segment.text.strip() for segment in segments).strip()
        result = self._model.transcribe(
            audio,
            language=whisper_language,
            beam_size=5,
            temperature=0.0,
            fp16=False,
        )
        return str(result.get("text", "")).strip()


class _SherpaBackend(BaseASRBackend):
    """Shared sherpa-onnx offline recognizer plumbing."""

    def __init__(self, engine_args: Mapping[str, Any] | None = None) -> None:
        super().__init__(engine_args)
        try:
            import sherpa_onnx  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                f"{self.name} backend requires the 'sherpa-onnx' package to be installed"
            ) from exc
        self._sherpa = sherpa_onnx
        self._recognizer = self._build_recognizer(sherpa_onnx)

    def _build_recognizer(self, sherpa_onnx: Any) -> Any:
        raise NotImplementedError

    def transcribe(
        self,
        waveform: np.ndarray,
        *,
        language: str,
        sample_rate: int = SAMPLE_RATE,
    ) -> str:
        stream = self._recognizer.create_stream()
        stream.accept_waveform(int(sample_rate), np.asarray(waveform, dtype=np.float32))
        self._recognizer.decode_stream(stream)
        return str(stream.result.text).strip()


class SherpaZipformerBackend(_SherpaBackend):
    """sherpa-onnx transducer (Zipformer) recognizer."""

    name = "sherpa_zipformer"

    def _build_recognizer(self, sherpa_onnx: Any) -> Any:
        return sherpa_onnx.OfflineRecognizer.from_transducer(
            tokens=self._require("tokens"),
            encoder=self._require("encoder"),
            decoder=self._require("decoder"),
            joiner=self._require("joiner"),
            num_threads=int(self.engine_args.get("num_threads", 1)),
            sample_rate=SAMPLE_RATE,
            feature_dim=int(self.engine_args.get("feature_dim", 80)),
            decoding_method=str(self.engine_args.get("decoding_method", "greedy_search")),
        )


class SherpaSenseVoiceBackend(_SherpaBackend):
    """sherpa-onnx SenseVoice recognizer (ZH/EN multilingual)."""

    name = "sherpa_sensevoice"

    def _build_recognizer(self, sherpa_onnx: Any) -> Any:
        return sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=self._require("model"),
            tokens=self._require("tokens"),
            num_threads=int(self.engine_args.get("num_threads", 1)),
            use_itn=bool(self.engine_args.get("use_itn", True)),
            debug=False,
        )


class SherpaParaformerBackend(_SherpaBackend):
    """sherpa-onnx Paraformer recognizer (Chinese)."""

    name = "sherpa_paraformer"

    def _build_recognizer(self, sherpa_onnx: Any) -> Any:
        return sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=self._require("model"),
            tokens=self._require("tokens"),
            num_threads=int(self.engine_args.get("num_threads", 1)),
        )


class VoskBackend(BaseASRBackend):
    """Vosk Kaldi TDNN-F recognizer."""

    name = "vosk"

    def __init__(self, engine_args: Mapping[str, Any] | None = None) -> None:
        super().__init__(engine_args)
        try:
            import vosk  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("vosk backend requires the 'vosk' package to be installed") from exc
        self._vosk = vosk
        vosk.SetLogLevel(-1)
        self._model = vosk.Model(self._require("model"))

    def transcribe(
        self,
        waveform: np.ndarray,
        *,
        language: str,
        sample_rate: int = SAMPLE_RATE,
    ) -> str:
        pcm16 = np.clip(np.rint(np.asarray(waveform, dtype=np.float64) * 32768.0), -32768, 32767).astype(np.int16)
        recognizer = self._vosk.KaldiRecognizer(self._model, int(sample_rate))
        pieces: list[str] = []
        if recognizer.AcceptWaveform(pcm16.tobytes()):
            pieces.append(str(json.loads(recognizer.Result()).get("text", "")))
        pieces.append(str(json.loads(recognizer.FinalResult()).get("text", "")))
        return " ".join(piece for piece in pieces if piece).strip()


_ENGINE_CLASSES: dict[str, type[BaseASRBackend]] = {
    "whisper": WhisperBackend,
    "sherpa_zipformer": SherpaZipformerBackend,
    "sherpa_sensevoice": SherpaSenseVoiceBackend,
    "sherpa_paraformer": SherpaParaformerBackend,
    "vosk": VoskBackend,
    "mock": MockASRBackend,
}


def create_asr_backend(engine: str, engine_args: Mapping[str, Any] | None = None) -> BaseASRBackend:
    """Instantiate an ASR backend by name (imports the optional dependency lazily)."""
    key = str(engine).strip().lower()
    if key not in _ENGINE_CLASSES:
        raise ValueError(f"Unknown ASR engine {engine!r}; expected one of {VALID_ENGINES}")
    return _ENGINE_CLASSES[key](engine_args)


# --------------------------------------------------------------------------- #
# Text normalization and scoring
# --------------------------------------------------------------------------- #
def normalize_english(text: str) -> list[str]:
    """Lower-case, delete Unicode punctuation, and whitespace-tokenize."""
    characters: list[str] = []
    for char in text.lower():
        if unicodedata.category(char).startswith("P"):
            continue
        characters.append(char)
    return "".join(characters).split()


def normalize_chinese(text: str) -> list[str]:
    """Tokenize Chinese text as documented in the module docstring."""
    tokens: list[str] = []
    ascii_buffer: list[str] = []

    def flush() -> None:
        if ascii_buffer:
            tokens.append("".join(ascii_buffer))
            ascii_buffer.clear()

    for char in text:
        category = unicodedata.category(char)
        if char.isspace() or category.startswith("Z"):
            flush()
            continue
        if category.startswith("P"):
            flush()
            continue
        if char.isascii() and char.isalnum():
            ascii_buffer.append(char.lower())
        else:
            flush()
            tokens.append(char)
    flush()
    return tokens


def normalize_tokens(language: str, text: str) -> list[str]:
    if language == "en":
        return normalize_english(text)
    if language == "zh":
        return normalize_chinese(text)
    raise ValueError(f"Unsupported language {language!r}; expected one of {VALID_LANGUAGES}")


def _levenshtein_counts(reference: Sequence[str], hypothesis: Sequence[str]) -> tuple[int, int, int]:
    """Exact edit counts (substitutions, deletions, insertions) with deterministic ties."""
    n_ref = len(reference)
    n_hyp = len(hypothesis)
    table = [[0] * (n_hyp + 1) for _ in range(n_ref + 1)]
    for i in range(1, n_ref + 1):
        table[i][0] = i
    for j in range(1, n_hyp + 1):
        table[0][j] = j
    for i in range(1, n_ref + 1):
        ref_token = reference[i - 1]
        row = table[i]
        previous = table[i - 1]
        for j in range(1, n_hyp + 1):
            if ref_token == hypothesis[j - 1]:
                row[j] = previous[j - 1]
            else:
                row[j] = 1 + min(previous[j - 1], previous[j], row[j - 1])

    substitutions = deletions = insertions = 0
    i, j = n_ref, n_hyp
    while i > 0 or j > 0:
        if i > 0 and j > 0 and reference[i - 1] == hypothesis[j - 1] and table[i][j] == table[i - 1][j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and table[i][j] == table[i - 1][j - 1] + 1:
            substitutions += 1
            i -= 1
            j -= 1
        elif i > 0 and table[i][j] == table[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1
    return substitutions, deletions, insertions


def _jiwer_cross_check(reference: Sequence[str], hypothesis: Sequence[str]) -> int | None:
    """Optional jiwer cross-check of the total edit count.

    ``jiwer`` may pick a different (equally optimal) S/D/I split when the edit
    distance has ties, so only the total error count is compared. Returns
    ``None`` when jiwer is unavailable or its API differs.
    """
    try:
        import jiwer  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        result = jiwer.process_words(" ".join(reference), " ".join(hypothesis))
        return int(result.substitutions) + int(result.deletions) + int(result.insertions)
    except Exception:
        return None


def _error_rate(errors: int, reference_length: int) -> float | None:
    if reference_length == 0:
        return 0.0 if errors == 0 else None
    return float(errors) / float(reference_length)


def score_transcript(language: str, reference_text: str, hypothesis: str) -> dict[str, Any]:
    """Score one hypothesis, returning error rate and exact S/D/I counts."""
    reference = normalize_tokens(language, reference_text)
    predicted = normalize_tokens(language, hypothesis)
    substitutions, deletions, insertions = _levenshtein_counts(reference, predicted)
    errors = substitutions + deletions + insertions
    cross_total = _jiwer_cross_check(reference, predicted)
    if cross_total is not None and cross_total != errors:
        raise AssertionError(
            f"jiwer cross-check disagrees with built-in DP: {cross_total} total errors != {errors}"
        )
    rate = _error_rate(errors, len(reference))
    if language == "en":
        return {
            "wer": rate,
            "substitutions": substitutions,
            "deletions": deletions,
            "insertions": insertions,
            "ref_words": len(reference),
        }
    return {
        "cer": rate,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "ref_chars": len(reference),
    }


def rate_key(language: str) -> str:
    """Return the aggregate metric name for a language."""
    return "wer" if language == "en" else "cer"


def rate_delta_key(language: str) -> str:
    """Return the delta-vs-noisy metric name for a language."""
    return "werr_vs_noisy" if language == "en" else "cerr_vs_noisy"


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def snr_bucket(snr_db: float | None) -> str:
    """Map an SNR in dB to a 5 dB reporting bucket label."""
    if snr_db is None:
        return "unknown"
    value = float(snr_db)
    if not math.isfinite(value):
        return "unknown"
    if value < 0.0:
        return "<0dB"
    lower = int(math.floor(value / 5.0) * 5.0)
    return f"{lower}-{lower + 5}dB"


def paired_bootstrap_delta(
    errors: Sequence[int],
    reference_tokens: Sequence[int],
    baseline_errors: Sequence[int],
    baseline_reference_tokens: Sequence[int],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired utterance bootstrap for the absolute error-rate delta.

    Resamples utterance indices with replacement, recomputes
    ``total_errors / total_reference_tokens`` for the candidate and the raw-noisy
    baseline on the same indices, and returns the 95% percentile interval and a
    two-sided bootstrap p-value for ``H0: delta == 0``.
    """
    err = np.asarray(errors, dtype=np.float64)
    ref = np.asarray(reference_tokens, dtype=np.float64)
    base_err = np.asarray(baseline_errors, dtype=np.float64)
    base_ref = np.asarray(baseline_reference_tokens, dtype=np.float64)
    lengths = {err.size, ref.size, base_err.size, base_ref.size}
    if len(lengths) != 1:
        raise ValueError("Bootstrap inputs must have identical lengths")
    if err.size < 2 or n_resamples < 1:
        return {
            "delta": None,
            "ci95_low": None,
            "ci95_high": None,
            "p_value": None,
            "n_resamples": int(max(n_resamples, 0)),
        }

    valid = (ref > 0) & (base_ref > 0)
    err, ref, base_err, base_ref = err[valid], ref[valid], base_err[valid], base_ref[valid]
    n_items = int(err.size)
    if n_items < 2:
        return {
            "delta": None,
            "ci95_low": None,
            "ci95_high": None,
            "p_value": None,
            "n_resamples": int(n_resamples),
        }

    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, n_items, size=(int(n_resamples), n_items))
    sampled_ref = ref[indices].sum(axis=1)
    sampled_base_ref = base_ref[indices].sum(axis=1)
    deltas = np.zeros(int(n_resamples), dtype=np.float64)
    safe = (sampled_ref > 0) & (sampled_base_ref > 0)
    deltas[safe] = (
        err[indices[safe]].sum(axis=1) / sampled_ref[safe]
        - base_err[indices[safe]].sum(axis=1) / sampled_base_ref[safe]
    )
    observed = float(err.sum() / ref.sum() - base_err.sum() / base_ref.sum())
    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    count = deltas.size
    lower_p = (float(np.sum(deltas <= 0.0)) + 1.0) / (count + 1.0)
    upper_p = (float(np.sum(deltas >= 0.0)) + 1.0) / (count + 1.0)
    p_value = min(1.0, 2.0 * min(lower_p, upper_p))
    return {
        "delta": observed,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_value": float(p_value),
        "n_resamples": int(n_resamples),
    }


def _group_seed(base_seed: int, key: tuple[Any, ...]) -> int:
    payload = json.dumps([base_seed, *key], ensure_ascii=False, default=str).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


# --------------------------------------------------------------------------- #
# Acoustic side metrics
# --------------------------------------------------------------------------- #
def _mean(values: Iterable[float | None]) -> float | None:
    usable = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not usable:
        return None
    return float(sum(usable) / len(usable))


def _region_or_none(waveform: np.ndarray) -> np.ndarray | None:
    try:
        return scoring_region(waveform)
    except ValueError:
        return None


def acoustic_metrics(
    final: np.ndarray,
    noisy: np.ndarray,
    clean: np.ndarray | None,
    noise: np.ndarray | None,
    *,
    filter_length: int = DEFAULT_FILTER_LENGTH,
) -> dict[str, float | None]:
    """Compute SI-SDR / BSSEval side metrics under the frozen 0.4 s + 256 protocol."""
    result: dict[str, float | None] = {
        "si_sdr_db": None,
        "si_sdri_db": None,
        "sdr_db": None,
        "sir_db": None,
        "snr_db": None,
        "sar_db": None,
    }
    if clean is None:
        return result

    final_q = apply_pcm16_protocol(final)
    noisy_q = apply_pcm16_protocol(noisy)
    clean_q = apply_pcm16_protocol(clean)
    final_region = _region_or_none(final_q)
    noisy_region = _region_or_none(noisy_q)
    clean_region = _region_or_none(clean_q)
    if final_region is None or clean_region is None:
        return result
    if float(np.dot(clean_region, clean_region)) <= 0.0:
        return result

    try:
        si_sdr = compute_si_sdr_db(final_region, clean_region)
        if noisy_region is None:
            si_sdri = None
        else:
            si_sdri = si_sdr - compute_si_sdr_db(noisy_region, clean_region)
    except ValueError:
        si_sdr = None
        si_sdri = None
    result["si_sdr_db"] = si_sdr
    result["si_sdri_db"] = si_sdri

    noise_region: np.ndarray | None = None
    if noise is not None:
        noise_region = _region_or_none(apply_pcm16_protocol(noise))
    try:
        if noise_region is not None:
            decomposition = compute_orthogonal_decomposition(
                final_region,
                clean_region,
                noise_ref=noise_region,
                filter_length=filter_length,
            )
            result.update(
                {
                    "sdr_db": decomposition["sdr_db"],
                    "sir_db": decomposition["sir_db"],
                    "snr_db": decomposition["snr_db"],
                    "sar_db": decomposition["sar_db"],
                }
            )
        else:
            decomposition = compute_orthogonal_decomposition(
                final_region,
                clean_region,
                filter_length=filter_length,
            )
            result["sdr_db"] = decomposition["sdr_db"]
            result["sar_db"] = decomposition["sar_db"]
    except ValueError:
        pass
    return result


# --------------------------------------------------------------------------- #
# Benchmark driver
# --------------------------------------------------------------------------- #
def _validate_observation_addings(observation_addings: Sequence[float], reference_observation_adding: float) -> list[float]:
    if not observation_addings:
        raise ValueError("At least one observation_adding value is required")
    unique: list[float] = []
    for value in observation_addings:
        omega = float(value)
        if not math.isfinite(omega) or not (0.0 <= omega <= 1.0):
            raise ValueError(f"observation_adding must be in [0, 1], got {value!r}")
        if not any(abs(omega - seen) <= 1e-12 for seen in unique):
            unique.append(omega)
    reference = float(reference_observation_adding)
    if not any(abs(omega - 1.0) <= 1e-12 for omega in unique):
        raise ValueError("--observation-adding must include 1.0 (the raw noisy baseline)")
    if not any(abs(reference - omega) <= 1e-12 for omega in unique):
        raise ValueError(
            f"reference_observation_adding {reference} must be present in "
            f"--observation-adding values {unique}"
        )
    return unique


def _aggregate_groups(
    records: list[dict[str, Any]],
    *,
    n_resamples: int,
    bootstrap_seed: int,
    reference_observation_adding: float,
    acoustic_keys: Sequence[str],
) -> list[dict[str, Any]]:
    index: dict[tuple[str, str, float], dict[str, Any]] = {
        (record["engine"], record["id"], float(record["observation_adding"])): record for record in records
    }
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for record in records:
        key = tuple(record[name] for name in _GROUP_KEYS)
        buckets.setdefault(key, []).append(record)

    groups: list[dict[str, Any]] = []
    for key in sorted(buckets, key=lambda item: tuple(str(part) for part in item)):
        members = buckets[key]
        language = str(members[0]["language"])
        errors = sum(int(rec["substitutions"]) + int(rec["deletions"]) + int(rec["insertions"]) for rec in members)
        reference_tokens = sum(int(rec["reference_tokens"]) for rec in members)
        error_rate = _error_rate(errors, reference_tokens)

        baseline_members: list[dict[str, Any]] = []
        for rec in members:
            baseline = index.get((rec["engine"], rec["id"], float(reference_observation_adding)))
            if baseline is not None:
                baseline_members.append(baseline)
        paired = len(baseline_members) == len(members)
        if paired:
            base_errors = sum(
                int(rec["substitutions"]) + int(rec["deletions"]) + int(rec["insertions"])
                for rec in baseline_members
            )
            base_tokens = sum(int(rec["reference_tokens"]) for rec in baseline_members)
            base_rate = _error_rate(base_errors, base_tokens)
            delta = None if (error_rate is None or base_rate is None) else error_rate - base_rate
            bootstrap = paired_bootstrap_delta(
                [
                    int(rec["substitutions"]) + int(rec["deletions"]) + int(rec["insertions"])
                    for rec in members
                ],
                [int(rec["reference_tokens"]) for rec in members],
                [
                    int(rec["substitutions"]) + int(rec["deletions"]) + int(rec["insertions"])
                    for rec in baseline_members
                ],
                [int(rec["reference_tokens"]) for rec in baseline_members],
                n_resamples=n_resamples,
                seed=_group_seed(bootstrap_seed, key),
            )
        else:
            delta = None
            bootstrap = {
                "delta": None,
                "ci95_low": None,
                "ci95_high": None,
                "p_value": None,
                "n_resamples": int(n_resamples),
            }

        group: dict[str, Any] = {name: members[0][name] for name in _GROUP_KEYS}
        group.update(
            {
                "n": len(members),
                "errors": errors,
                "reference_tokens": reference_tokens,
                "error_rate": error_rate,
                rate_key(language): error_rate,
                rate_delta_key(language): delta,
                "substitutions": sum(int(rec["substitutions"]) for rec in members),
                "deletions": sum(int(rec["deletions"]) for rec in members),
                "insertions": sum(int(rec["insertions"]) for rec in members),
                "paired_with_reference": paired,
                "ci95_low": bootstrap["ci95_low"],
                "ci95_high": bootstrap["ci95_high"],
                "p_value": bootstrap["p_value"],
                "n_resamples": bootstrap["n_resamples"],
            }
        )
        for metric in acoustic_keys:
            group[metric] = _mean(rec["acoustic"].get(metric) for rec in members)
        groups.append(group)
    return groups


def run_benchmark(
    manifest_path: str | Path,
    *,
    engines: Sequence[str] = ("mock",),
    observation_addings: Sequence[float] = DEFAULT_OBSERVATION_ADDING_VALUES,
    enhancer: str = "identity",
    engine_args: Mapping[str, Any] | None = None,
    checkpoint_dir: str | Path | None = None,
    device: str = "cpu",
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    reference_observation_adding: float = DEFAULT_REFERENCE_OBSERVATION_ADDING,
) -> dict[str, Any]:
    """Run the full benchmark and return the structured report dictionary."""
    engine_names: list[str] = []
    for engine in engines:
        key = str(engine).strip().lower()
        if key not in VALID_ENGINES:
            raise ValueError(f"Unknown ASR engine {engine!r}; expected one of {VALID_ENGINES}")
        if key not in engine_names:
            engine_names.append(key)
    if not engine_names:
        raise ValueError("At least one ASR engine is required")
    if int(n_resamples) < 0:
        raise ValueError("n_resamples must be non-negative")

    omegas = _validate_observation_addings(observation_addings, reference_observation_adding)
    utterances = load_manifest(manifest_path)
    enhancer_obj = create_enhancer(enhancer, checkpoint_dir=checkpoint_dir, device=device)

    backends: dict[str, BaseASRBackend] = {}
    records: list[dict[str, Any]] = []
    try:
        for engine in engine_names:
            backends[engine] = create_asr_backend(engine, engine_args)

        for utterance in utterances:
            noisy = read_wav_mono_16k(utterance.noisy_path)
            clean = read_wav_mono_16k(utterance.clean_path) if utterance.clean_path else None
            noise = read_wav_mono_16k(utterance.noise_path) if utterance.noise_path else None
            for candidate in (clean, noise):
                if candidate is not None and candidate.shape != noisy.shape:
                    raise ValueError(
                        f"Utterance {utterance.id!r}: reference waveform length "
                        f"{candidate.shape} != noisy length {noisy.shape}"
                    )

            for omega in omegas:
                final = apply_pcm16_protocol(enhancer_obj.apply(noisy, omega))
                acoustic = acoustic_metrics(final, noisy, clean, noise)
                for engine in engine_names:
                    backend = backends[engine]
                    try:
                        hypothesis = backend.transcribe(
                            final,
                            language=utterance.language,
                            sample_rate=SAMPLE_RATE,
                        )
                    except Exception as exc:
                        raise RuntimeError(
                            f"ASR backend {engine!r} failed on utterance {utterance.id!r} "
                            f"(observation_adding={omega}): {exc}"
                        ) from exc
                    scores = score_transcript(utterance.language, utterance.reference_text, hypothesis)
                    tokens = int(scores.get("ref_words", scores.get("ref_chars", 0)))
                    records.append(
                        {
                            "engine": engine,
                            "id": utterance.id,
                            "language": utterance.language,
                            "observation_adding": omega,
                            "snr_db": utterance.snr_db,
                            "snr_bucket": snr_bucket(utterance.snr_db),
                            "noise_type": utterance.noise_type,
                            "reverb": utterance.reverb,
                            "is_clean_control": utterance.is_clean_control,
                            "hypothesis": hypothesis,
                            "substitutions": int(scores["substitutions"]),
                            "deletions": int(scores["deletions"]),
                            "insertions": int(scores["insertions"]),
                            "reference_tokens": tokens,
                            "error_rate": _error_rate(
                                int(scores["substitutions"])
                                + int(scores["deletions"])
                                + int(scores["insertions"]),
                                tokens,
                            ),
                            "acoustic": dict(acoustic),
                        }
                    )
    finally:
        for backend in backends.values():
            backend.close()

    acoustic_keys = ("si_sdr_db", "si_sdri_db", "sdr_db", "sir_db", "snr_db", "sar_db")
    groups = _aggregate_groups(
        records,
        n_resamples=int(n_resamples),
        bootstrap_seed=int(bootstrap_seed),
        reference_observation_adding=float(reference_observation_adding),
        acoustic_keys=acoustic_keys,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(Path(manifest_path)),
        "languages": sorted({utterance.language for utterance in utterances}),
        "engines": engine_names,
        "enhancer": str(enhancer),
        "observation_adding_values": omegas,
        "reference_observation_adding": float(reference_observation_adding),
        "n_resamples": int(n_resamples),
        "bootstrap_seed": int(bootstrap_seed),
        "sample_rate": SAMPLE_RATE,
        "protocol": {
            "burn_in_samples": EVAL_BURN_IN_SAMPLES,
            "tail_samples": EVAL_TAIL_SAMPLES,
            "quantization": "PCM16 clip(rint(float64(y) * 32768.0), -32768, 32767) / 32768.0",
        },
        "normalization": {
            "en": "lowercase; delete Unicode punctuation (category P*); whitespace-tokenize",
            "zh": (
                "delete whitespace and Unicode punctuation (category P*); one token per CJK/other "
                "non-ASCII character; contiguous ASCII alphanumeric runs kept as one lower-cased token"
            ),
        },
        "groups": groups,
        "records": records,
    }


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _format_value(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "-"
        return f"{value:.{digits}f}"
    return str(value)


def _format_rate(value: Any) -> str:
    if value is None:
        return "-"
    return f"{100.0 * float(value):.2f}%"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a concise Markdown summary grouped by every report dimension."""
    lines: list[str] = ["# Bilingual ASR Benchmark Report", ""]
    lines.append(f"- schema: `{report.get('schema_version')}`")
    lines.append(f"- manifest: `{report.get('manifest')}`")
    lines.append(f"- engines: {', '.join(report.get('engines', []))}")
    lines.append(f"- enhancer: `{report.get('enhancer')}`")
    oa_values = ", ".join(f"{float(value):g}" for value in report.get("observation_adding_values", []))
    lines.append(f"- observation-adding values: {oa_values}")
    lines.append(
        f"- reference observation-adding: "
        f"{float(report.get('reference_observation_adding', 1.0)):g} (raw noisy)"
    )
    lines.append("- omega = 0.0 is the pure enhanced output; omega = 1.0 is the raw observed signal")
    lines.append(f"- bootstrap resamples: {report.get('n_resamples')}")
    lines.append("")
    lines.append(
        "Error rates are token error rates; delta vs noisy is the absolute change "
        "(negative means improvement)."
    )
    lines.append("")
    lines.append(
        "| engine | lang | observation_adding | SNR bucket | noise | reverb | clean ctrl | n | "
        "WER/CER | delta vs noisy | 95% CI | p | SI-SDR | SDR | SNR | SAR |"
    )
    lines.append("|" + "---|" * 16)
    for group in report.get("groups", []):
        language = str(group.get("language"))
        rate = group.get(rate_key(language))
        delta = group.get(rate_delta_key(language))
        ci_low = group.get("ci95_low")
        ci_high = group.get("ci95_high")
        if ci_low is None or ci_high is None:
            ci_text = "-"
        else:
            ci_text = f"[{100.0 * float(ci_low):.2f}, {100.0 * float(ci_high):.2f}]"
        p_value = group.get("p_value")
        p_text = "-" if p_value is None else f"{float(p_value):.3f}"
        delta_text = "-" if delta is None else f"{100.0 * float(delta):+.2f}%"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(group.get("engine")),
                    language,
                    f"{float(group.get('observation_adding', 0.0)):g}",
                    str(group.get("snr_bucket")),
                    str(group.get("noise_type")),
                    _format_value(group.get("reverb")),
                    _format_value(group.get("is_clean_control")),
                    str(group.get("n")),
                    _format_rate(rate),
                    delta_text,
                    ci_text,
                    p_text,
                    _format_value(group.get("si_sdr_db")),
                    _format_value(group.get("sdr_db")),
                    _format_value(group.get("snr_db")),
                    _format_value(group.get("sar_db")),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Normalization")
    normalization = report.get("normalization", {})
    lines.append(f"- English: {normalization.get('en', '')}")
    lines.append(f"- Chinese: {normalization.get('zh', '')}")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _coerce_engine_arg(value: str) -> Any:
    lowered = value.strip().lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def parse_engine_args(pairs: Iterable[str]) -> dict[str, Any]:
    """Parse repeated ``KEY=VALUE`` engine arguments."""
    parsed: dict[str, Any] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"engine arg must be KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"engine arg has an empty key: {item!r}")
        parsed[key] = _coerce_engine_arg(value)
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evaluation.asr_bench",
        description="Bilingual multi-engine ASR benchmark with observation-adding scanning.",
    )
    parser.add_argument("--manifest", required=True, help="JSONL manifest path")
    parser.add_argument(
        "--engine",
        action="append",
        choices=VALID_ENGINES,
        dest="engines",
        help="ASR backend (repeatable); defaults to 'mock'",
    )
    parser.add_argument(
        "--observation-adding",
        nargs="+",
        type=float,
        default=list(DEFAULT_OBSERVATION_ADDING_VALUES),
        dest="observation_adding",
        help="observation-adding (omega) operating points to scan (must include 1.0)",
    )
    parser.add_argument(
        "--enhancer",
        choices=VALID_ENHANCERS,
        default="identity",
        help="enhancement front end (default: identity)",
    )
    parser.add_argument("--engine-arg", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--checkpoint-dir", default=None, help="checkpoint dir for --enhancer lbmcrn")
    parser.add_argument("--device", default="cpu", help="device for --enhancer lbmcrn")
    parser.add_argument("--n-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--reference-observation-adding", type=float, default=DEFAULT_REFERENCE_OBSERVATION_ADDING)
    parser.add_argument("--output", default=None, help="structured JSON output path (default: stdout)")
    parser.add_argument("--markdown", default=None, help="Markdown report output path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        engine_args = parse_engine_args(args.engine_arg)
        report = run_benchmark(
            args.manifest,
            engines=args.engines or ["mock"],
            observation_addings=args.observation_adding,
            enhancer=args.enhancer,
            engine_args=engine_args,
            checkpoint_dir=args.checkpoint_dir,
            device=args.device,
            n_resamples=args.n_resamples,
            bootstrap_seed=args.bootstrap_seed,
            reference_observation_adding=args.reference_observation_adding,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
        return 2

    json_text = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json_text + "\n", encoding="utf-8")
    else:
        print(json_text)

    markdown = render_markdown(report)
    if args.markdown:
        markdown_path = Path(args.markdown)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(markdown, encoding="utf-8")
    elif args.output:
        print(markdown)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())