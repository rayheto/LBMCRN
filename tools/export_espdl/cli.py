"""Unified CLI for single-frame ONNX and ESP-DL INT16 export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .export_onnx import build_export_model, export_onnx, verify_ort_parity
from .quantize_espdl import (
    build_calibration_from_npz,
    build_calibration_from_wav_dir,
    quantize_espdl,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.export_espdl",
        description=(
            "Export an isomorphic 29,220-parameter LBMCRN checkpoint to the "
            "single-frame stateful ONNX mask graph and optionally to an "
            "ESP-DL w16a16 INT16 .espdl package."
        ),
    )
    parser.add_argument("--checkpoint", required=True, type=Path,
                        help="Checkpoint .pt (lbmcrn-v1.0.pt or an isomorphic model)")
    parser.add_argument("--onnx-out", required=True, type=Path,
                        help="Destination ONNX path")
    parser.add_argument("--espdl-out", type=Path, default=None,
                        help="Destination .espdl path (requires a calibration source)")
    parser.add_argument("--calib-wav-dir", type=Path, default=None,
                        help="Directory of 16 kHz mono .wav/.flac calibration audio")
    parser.add_argument("--calib-npz", type=Path, default=None,
                        help=".npz archive with bands/state0..state3 arrays")
    parser.add_argument("--algorithm", choices=("minmax", "tqt"), default="minmax",
                        help="Activation calibration algorithm (default: minmax)")
    parser.add_argument("--tqt-steps", type=int, default=512,
                        help="TQT optimization steps per block when --algorithm tqt")
    parser.add_argument("--calib-samples", type=int, default=64,
                        help="Maximum number of calibration frames (default: 64)")
    parser.add_argument("--calib-frames-per-utt", type=int, default=8,
                        help="Frames sampled per utterance (default: 8)")
    parser.add_argument("--calib-utterances", type=int, default=8,
                        help="Maximum utterances read (default: 8)")
    parser.add_argument("--int16-lut-step", type=int, default=32,
                        help="ESP-DL INT16 LUT step (default: 32)")
    parser.add_argument("--native-out", type=Path, default=None,
                        help="Optional path to keep the intermediate PPQ native graph")
    parser.add_argument("--embed-test-values", action="store_true",
                        help="Embed per-op fixtures (debug artifact; larger package)")
    parser.add_argument("--opset", type=int, default=18, help="ONNX opset (default: 18)")
    parser.add_argument("--verify-parity", action="store_true",
                        help="Compare ONNX Runtime against PyTorch on seeded inputs")
    parser.add_argument("--seed", type=int, default=0, help="Seed for parity inputs")
    parser.add_argument("--device", default="cpu", help="Torch export device (default: cpu)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    wrapper, prelu_records, contract = build_export_model(
        args.checkpoint, device=args.device
    )
    report: dict[str, object] = {
        "checkpoint": str(args.checkpoint),
        "contract": contract,
        "prelu_expansions": prelu_records,
    }

    onnx_report = export_onnx(wrapper, args.onnx_out, opset=args.opset)
    report["onnx"] = onnx_report

    if args.verify_parity:
        report["ort_parity"] = verify_ort_parity(args.onnx_out, wrapper, seed=args.seed)

    if args.espdl_out is not None:
        if args.calib_wav_dir is not None:
            rows = build_calibration_from_wav_dir(
                args.calib_wav_dir,
                wrapper,
                max_samples=args.calib_samples,
                frames_per_utt=args.calib_frames_per_utt,
                max_utterances=args.calib_utterances,
            )
        elif args.calib_npz is not None:
            rows = build_calibration_from_npz(args.calib_npz, wrapper)
        else:
            raise SystemExit(
                "--espdl-out requires either --calib-wav-dir or --calib-npz"
            )
        report["espdl"] = quantize_espdl(
            args.onnx_out,
            args.espdl_out,
            rows,
            algorithm=args.algorithm,
            int16_lut_step=args.int16_lut_step,
            tqt_steps=args.tqt_steps,
            native_out=args.native_out,
            embed_test_values=args.embed_test_values,
        )

    print(json.dumps(report, indent=2))
    return 0