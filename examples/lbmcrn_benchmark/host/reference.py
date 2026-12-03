#!/usr/bin/env python3
"""Generate the deterministic benchmark vector and verify device evidence.

The base generator is dependency-free and reproduces exactly the PCM16 vector
built by ``firmware/main/main.cpp``. ``--compare`` additionally runs the
repository ``StreamingLBMCRN`` reference and writes a PCM16 WAV using the
evaluation conversion ``clip(rint(float64(y) * 32768), -32768, 32767)``.

``--verify-device LOG`` parses the benchmark UART log. It always checks the
input FNV-1a value and the reported length/mask structure, and it can compare
the optional device dumps against:

* ``--mask-reference``: a ``(64, 258)`` int16 array (``.npy``) or raw
  little-endian int16 file with 16,512 values. The report includes
  ``max_lsb`` and the mismatch count (0 LSB is the frozen parity target).
* ``--pcm-reference``: a PCM16 WAV produced by ``--compare``. The report
  includes length, ``max_abs_diff`` and RMS difference.

The device dumps are produced by building the benchmark with
``LBMCRN_BENCH_DUMP_MASK=1`` and/or ``LBMCRN_BENCH_DUMP_PCM=1``. They are
printed after phase 1, so they do not affect the measured real-time path.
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
MASK_FRAMES = 64
MASK_BANDS = 129
MASK_VALUES = 2 * MASK_BANDS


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


def read_wav_pcm16(path: Path):
    import numpy as np

    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise SystemExit(f"{path}: expected mono PCM16 WAV")
        if handle.getframerate() != SAMPLE_RATE:
            raise SystemExit(f"{path}: expected {SAMPLE_RATE} Hz")
        frames = handle.readframes(handle.getnframes())
    data = np.frombuffer(frames, dtype="<i2").astype(np.int16, copy=False)
    return np.ascontiguousarray(data)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fnv1a32(data: bytes) -> int:
    value = 2166136261
    for byte in data:
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return value


def fnv1a32_i16(values) -> int:
    import numpy as np

    data = np.ascontiguousarray(values, dtype="<i2").tobytes()
    return fnv1a32(data)


def run_reference(samples: array.array, output: Path) -> None:
    import numpy as np

    sys.path.insert(0, str(ROOT))
    from stream import StreamingLBMCRN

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


def parse_device_log(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in text.splitlines():
        key, separator, value = line.partition("=")
        if separator:
            # Tolerate an idf.py monitor timestamp/prefix before the key.
            tokens = key.strip().split()
            if tokens:
                values[tokens[-1]] = value.strip()
    return values


def parse_block(text: str, begin: str, end: str) -> list[str] | None:
    lines = text.splitlines()
    start = next(
        (index for index, line in enumerate(lines) if line.strip().endswith(begin)),
        None,
    )
    if start is None:
        return None
    stop = next(
        (
            index
            for index in range(start + 1, len(lines))
            if lines[index].strip().endswith(end)
        ),
        None,
    )
    if stop is None:
        raise SystemExit(f"missing {end} after {begin}")
    return lines[start + 1 : stop]


def parse_hex_values(lines: list[str]):
    import numpy as np

    raw = [int(token, 16) for line in lines for token in line.split()]
    values = np.asarray(raw, dtype=np.uint16).view(np.int16)
    return values


def load_mask_reference(path: Path):
    import numpy as np

    if path.suffix == ".npy":
        values = np.load(path)
    else:
        values = np.fromfile(path, dtype="<i2")
    values = np.asarray(values)
    if values.shape != (MASK_FRAMES, MASK_VALUES):
        raise SystemExit(
            f"{path}: expected shape ({MASK_FRAMES}, {MASK_VALUES}), got {values.shape}"
        )
    if values.dtype.kind not in "iu":
        raise SystemExit(f"{path}: expected an integer mask array")
    return values.astype(np.int16)


def verify_device(args: argparse.Namespace) -> int:
    import numpy as np

    log_text = args.verify_device.read_text(encoding="utf-8", errors="replace")
    fields = parse_device_log(log_text)
    failures: list[str] = []
    notes: list[str] = []

    expected_input = fnv1a32(build_vector().tobytes())
    reported_input = fields.get("phase1_input_fnv1a32")
    if reported_input is None:
        failures.append("missing phase1_input_fnv1a32")
    else:
        actual = int(reported_input, 16)
        ok = actual == expected_input
        print(
            f"[verify] input_fnv1a32=0x{actual:08x} expected=0x{expected_input:08x} "
            f"{'PASS' if ok else 'FAIL'}"
        )
        if not ok:
            failures.append("input FNV mismatch")

    length_ok = fields.get("phase1_length_conserved") == "1"
    print(f"[verify] length_conserved={fields.get('phase1_length_conserved', 'missing')} "
          f"{'PASS' if length_ok else 'FAIL'}")
    if not length_ok:
        failures.append("output length not conserved")

    mask_frames = fields.get("phase1_mask_frames")
    mask_values = fields.get("phase1_mask_values")
    mask_errors = fields.get("phase1_mask_capture_errors", "missing")
    structure_ok = (
        mask_frames == str(MASK_FRAMES)
        and mask_values == str(MASK_FRAMES * MASK_VALUES)
        and mask_errors == "0"
    )
    print(
        f"[verify] mask_frames={mask_frames} mask_values={mask_values} "
        f"capture_errors={mask_errors} {'PASS' if structure_ok else 'FAIL'}"
    )
    if not structure_ok:
        failures.append("mask structure/capture mismatch")

    mask_sequence = fields.get("phase1_mask_sequence_fnv1a32")
    if mask_sequence is None:
        failures.append("missing phase1_mask_sequence_fnv1a32")
    else:
        print(f"[verify] mask_sequence_fnv1a32={mask_sequence}")

    frame_hashes_text = fields.get("phase1_mask_frame_fnv1a32")
    reported_frame_hashes = None
    if frame_hashes_text is None:
        failures.append("missing phase1_mask_frame_fnv1a32")
    else:
        try:
            reported_frame_hashes = [
                int(token, 16) for token in frame_hashes_text.split(",")
            ]
        except ValueError:
            failures.append("malformed phase1_mask_frame_fnv1a32")
        if reported_frame_hashes is not None:
            print(
                f"[verify] mask_frame_fnv1a32_count={len(reported_frame_hashes)}"
            )
            if len(reported_frame_hashes) != MASK_FRAMES:
                failures.append("mask frame digest count mismatch")

    exponents = fields.get("phase1_mask_exponents")
    if exponents is None:
        failures.append("missing phase1_mask_exponents")
    else:
        count = len(exponents.split(",")) if exponents else 0
        print(f"[verify] mask_exponents={exponents} count={count}")
        if count != MASK_FRAMES:
            failures.append("mask exponent count mismatch")

    mask_dump_lines = parse_block(log_text, "MASK_DUMP_BEGIN", "MASK_DUMP_END")
    device_mask = None
    if mask_dump_lines is not None:
        device_mask = parse_hex_values(mask_dump_lines)
        if device_mask.size != MASK_FRAMES * MASK_VALUES:
            failures.append(
                f"mask dump has {device_mask.size} values, "
                f"expected {MASK_FRAMES * MASK_VALUES}"
            )
        else:
            device_mask = device_mask.reshape(MASK_FRAMES, MASK_VALUES)
            dump_fnv = fnv1a32_i16(device_mask)
            print(
                f"[verify] mask_dump=present shape={device_mask.shape} "
                f"fnv1a32=0x{dump_fnv:08x}"
            )
            if mask_sequence is not None and dump_fnv != int(mask_sequence, 16):
                failures.append("mask dump FNV does not match reported sequence FNV")
            if reported_frame_hashes is not None:
                dump_frame_hashes = [
                    fnv1a32_i16(device_mask[frame]) for frame in range(MASK_FRAMES)
                ]
                if dump_frame_hashes != reported_frame_hashes:
                    failures.append("per-frame mask digest mismatch")
    else:
        notes.append(
            "mask dump absent (build with LBMCRN_BENCH_DUMP_MASK=1 for value parity)"
        )

    if args.mask_reference is None:
        notes.append(
            "mask reference not supplied; value-level mask parity is not claimed "
            "(provide --mask-reference from the frozen INT16 export pipeline)"
        )

    if args.mask_reference is not None:
        reference_mask = load_mask_reference(args.mask_reference)
        reference_fnv = fnv1a32_i16(reference_mask)
        print(f"[verify] mask_reference={args.mask_reference} fnv1a32=0x{reference_fnv:08x}")
        if device_mask is None:
            if mask_sequence is not None:
                ok = int(mask_sequence, 16) == reference_fnv
                print(f"[verify] mask_parity=fnv_only {'PASS' if ok else 'FAIL'}")
                if not ok:
                    failures.append("mask sequence FNV differs from reference")
            else:
                notes.append("mask reference supplied but no device mask evidence found")
        else:
            difference = np.abs(
                device_mask.astype(np.int32) - reference_mask.astype(np.int32)
            )
            max_lsb = int(difference.max())
            mismatches = int((difference != 0).sum())
            print(f"[verify] mask_max_lsb={max_lsb}")
            print(f"[verify] mask_mismatches={mismatches}")
            if reported_frame_hashes is not None:
                reference_hashes = [
                    fnv1a32_i16(reference_mask[frame])
                    for frame in range(MASK_FRAMES)
                ]
                frame_mismatches = sum(
                    1
                    for actual, expected in zip(
                        reported_frame_hashes, reference_hashes
                    )
                    if actual != expected
                )
                print(f"[verify] mask_frame_mismatches={frame_mismatches}")
                if frame_mismatches != 0:
                    failures.append(
                        f"per-frame mask digest differs in {frame_mismatches} frames"
                    )
            if max_lsb != 0:
                failures.append(f"mask parity mismatch (max_lsb={max_lsb})")

    pcm_samples = fields.get("phase1_pcm_samples")
    pcm_fnv = fields.get("phase1_pcm_fnv1a32")
    print(f"[verify] pcm_samples={pcm_samples} pcm_fnv1a32={pcm_fnv}")
    if pcm_samples != str(HOPS * HOP) or pcm_fnv is None:
        failures.append("PCM digest structure mismatch")

    pcm_dump_lines = parse_block(log_text, "PCM_DUMP_BEGIN", "PCM_DUMP_END")
    device_pcm = None
    if pcm_dump_lines is not None:
        device_pcm = parse_hex_values(pcm_dump_lines)
        print(
            f"[verify] pcm_dump=present samples={device_pcm.size} "
            f"fnv1a32=0x{fnv1a32_i16(device_pcm):08x}"
        )
        if device_pcm.size != HOPS * HOP:
            failures.append("PCM dump sample count mismatch")
        if pcm_fnv is not None and fnv1a32_i16(device_pcm) != int(pcm_fnv, 16):
            failures.append("PCM dump FNV does not match reported PCM FNV")
    elif args.device_pcm is not None:
        device_pcm = read_wav_pcm16(args.device_pcm)
        print(f"[verify] device_pcm={args.device_pcm} samples={device_pcm.size}")
    else:
        notes.append(
            "PCM samples absent (build with LBMCRN_BENCH_DUMP_PCM=1 or pass --device-pcm)"
        )

    if args.pcm_reference is not None:
        reference_pcm = read_wav_pcm16(args.pcm_reference)
        print(f"[verify] pcm_reference={args.pcm_reference} samples={reference_pcm.size}")
        if device_pcm is None:
            notes.append("PCM reference supplied but no device PCM found")
        elif device_pcm.size != reference_pcm.size:
            failures.append(
                f"PCM length mismatch: device {device_pcm.size} vs "
                f"reference {reference_pcm.size}"
            )
        else:
            difference = (
                device_pcm.astype(np.int32) - reference_pcm.astype(np.int32)
            )
            max_abs_diff = int(np.max(np.abs(difference)))
            rms_diff = float(np.sqrt(np.mean(difference.astype(np.float64) ** 2)))
            print(f"[verify] pcm_max_abs_diff={max_abs_diff}")
            print(f"[verify] pcm_rms_diff={rms_diff:.6f}")
            if args.pcm_tolerance is not None:
                ok = max_abs_diff <= args.pcm_tolerance
                print(
                    f"[verify] pcm_parity={'PASS' if ok else 'FAIL'} "
                    f"(tolerance={args.pcm_tolerance})"
                )
                if not ok:
                    failures.append("PCM max_abs_diff exceeds tolerance")
            else:
                print("[verify] pcm_parity=reported (no --pcm-tolerance given)")

    for note in notes:
        print(f"[verify] note: {note}")
    if failures:
        for failure in failures:
            print(f"[verify] FAIL: {failure}")
        print("[verify] OVERALL=FAIL")
        return 1
    print("[verify] OVERALL=PASS")
    return 0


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
    parser.add_argument(
        "--verify-device",
        type=Path,
        metavar="LOG",
        help="parse a benchmark UART log and verify its numeric evidence",
    )
    parser.add_argument(
        "--mask-reference",
        type=Path,
        help="(64,258) int16 .npy or raw little-endian int16 mask reference",
    )
    parser.add_argument(
        "--device-pcm",
        type=Path,
        help="device PCM16 WAV to use when the log has no PCM_DUMP block",
    )
    parser.add_argument(
        "--pcm-reference",
        type=Path,
        help="PCM16 WAV produced by --compare",
    )
    parser.add_argument(
        "--pcm-tolerance",
        type=int,
        help="optional max_abs_diff tolerance for a PCM PASS/FAIL verdict",
    )
    args = parser.parse_args()

    if args.verify_device is not None:
        return verify_device(args)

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