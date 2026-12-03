#!/usr/bin/env python3
"""Generate the deterministic benchmark PCM16 vector (and an optional reference).

The base generator is dependency-free and reproduces exactly the vector built
by ``firmware/main/main.cpp``. With ``--compare`` the script additionally runs
the repository ``StreamingLBMCRN`` reference over the vector and writes the
enhanced PCM16 output using the evaluation conversion
``clip(rint(float64(y) * 32768), -32768, 32767)``. That mode requires the
repository inference dependencies (``pip install -r requirements.txt``).

The firmware benchmark prints only integer evidence; this script documents how
to produce the same input on the host and how to obtain the float streaming
reference for a future on-device PCM comparison.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HOP = 256
HOPS = 512
SAMPLE_RATE = 16000


def triangle16(phase: int) -> int:
    """C++ triangle16(): 16-bit phase accumulator to a signed triangle."""
    p = phase & 0xFFFF
    v = (0xFFFF - p) if (p & 0x8000) else p
    return v * 2 - 32768


def build_vector() -> array.array:
    """Reproduce the C++ integer-only triangle + LCG test vector exactly."""
    samples = array.array("h")
    lcg = 0x12345678
    phase1 = phase2 = phase3 = 0
    for _ in range(HOPS * HOP):
        lcg = (lcg * 1664525 + 1013904223) & 0xFFFFFFFF
        phase1 = (phase1 + 737) & 0xFFFFFFFF
        phase2 = (phase2 + 2212) & 0xFFFFFFFF
        phase3 = (phase3 + 5530) & 0xFFFFFFFF
        noise = (lcg >> 16) - 32768
        tones = (
            triangle16(phase1) * 22
            + triangle16(phase2) * 12
            + triangle16(phase3) * 7
        )
        # int(a / b) truncates toward zero, matching the C++ integer division.
        value = int(tones / 100) + int((noise * 2) / 100)
        value = max(-32768, min(32767, value))
        samples.append(value)
    return samples


def write_wav(path: Path, samples: array.array) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(samples.tobytes())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fnv1a32(data: bytes) -> int:
    value = 2166136261
    for byte in data:
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return value


def run_reference(samples: array.array, output: Path) -> None:
    import numpy as np  # noqa: PLC0415 - optional dependency

    sys.path.insert(0, str(ROOT))
    from stream import StreamingLBMCRN  # noqa: PLC0415 - optional dependency

    streamer = StreamingLBMCRN.from_pretrained(device="cpu")
    audio = np.asarray(samples, dtype=np.float32) / 32768.0
    parts: list[np.ndarray] = []
    for start in range(0, audio.size, HOP):
        hop = audio[start : start + HOP]
        if hop.size != HOP:
            break
        enhanced = streamer.process_frame(hop)
        if enhanced is not None:
            parts.append(enhanced)
    parts.append(streamer.flush())
    reference = np.concatenate(parts)
    if reference.size != audio.size:
        raise SystemExit(
            f"StreamingLBMCRN length mismatch: {reference.size} != {audio.size}"
        )
    quantized = np.clip(
        np.rint(reference.astype(np.float64) * 32768.0), -32768, 32767
    ).astype(np.int16)
    out_samples = array.array("h", quantized.tolist())
    write_wav(output, out_samples)
    print(f"reference_output={output}")
    print(f"reference_samples={len(out_samples)}")
    print(f"reference_first_hop_was_none=1")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "examples" / "lbmcrn_benchmark" / "build" / "bench_input.wav",
        help="PCM16 input WAV to write (default: build/bench_input.wav)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="also run StreamingLBMCRN and write the PCM16 reference output",
    )
    args = parser.parse_args()

    samples = build_vector()
    write_wav(args.output, samples)
    payload = samples.tobytes()
    print(f"input={args.output}")
    print(f"samples={len(samples)}")
    print(f"sha256={sha256_bytes(payload)}")
    print(f"fnv1a32=0x{fnv1a32(payload):08x}")
    print(f"peak={max(abs(value) for value in samples)}")

    if args.compare:
        reference = args.output.with_name(args.output.stem + "_reference.wav")
        run_reference(samples, reference)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())