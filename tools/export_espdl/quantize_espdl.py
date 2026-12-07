"""ESP-DL ``w16a16`` quantization of the single-frame LBMCRN ONNX graph.

Calibration rows are dictionaries keyed by the ONNX input names
(``bands``, ``state0`` .. ``state3``) and are produced either from a directory
of 16 kHz mono ``.wav``/``.flac`` utterances (causal streaming forward) or from
an ``.npz`` archive with one leading sample axis per input.  The ESP-PPQ
import is lazy so the rest of the package works without the optional
dependency.
"""

from __future__ import annotations

import hashlib
import tempfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from .export_onnx import (
    HOP,
    N_BANDS,
    N_BINS,
    N_FFT,
    N_STATE_PORTS,
    STATE_IN_NAMES,
    expected_state_shapes,
)

AUDIO_SUFFIXES = {".wav", ".flac"}


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def enforce_nonnegative_shifts(graph) -> list[dict]:
    """ESP-DL accumulators need ``out_exp >= in_exp + weight_exp``.

    Ported from the audited deployment contract: narrow real-audio calibration
    can pick an output scale finer than the integer kernels can shift, so only
    the affected activation scales are widened until the graph converges.
    """
    changes: list[dict] = []
    for _ in range(100):
        changed = False
        # Layout rewrites may eliminate copy ops and inherit the consumer scale.
        by_var: dict[str, list] = {}
        for op in graph.operations.values():
            if not hasattr(op, "config"):
                continue
            for cfg, var in op.config_with_variable:
                if not var.is_parameter and cfg.scale is not None and cfg.num_of_bits <= 16:
                    by_var.setdefault(var.name, []).append(cfg)
        for name, configs in by_var.items():
            needed = max(float(c.scale.max()) for c in configs)
            for cfg in configs:
                current = float(cfg.scale.max())
                if current < needed * (1.0 - 1e-6):
                    cfg.dominated_by.scale = torch.full_like(cfg.scale, needed)
                    changes.append({
                        "node": name,
                        "kind": "edge_scale_alignment",
                        "previous_scale": current,
                        "scale": needed,
                    })
                    changed = True
        for op in graph.topological_sort():
            if op.type in (
                "Split", "Concat", "Transpose", "Reshape", "Squeeze", "Unsqueeze",
                "Slice", "Pad", "Identity", "InsertZeros", "PRelu", "Add", "Sub",
            ) and hasattr(op, "config"):
                configs = [
                    cfg
                    for cfg in list(op.config.input_quantization_config)
                    + list(op.config.output_quantization_config)
                    if cfg.scale is not None
                    and cfg.num_of_bits <= 16
                    and cfg not in (
                        list(op.config.input_quantization_config)[1:]
                        if op.type == "PRelu" else []
                    )
                ]
                if configs:
                    needed = max(cfg.scale.max().item() for cfg in configs)
                    for cfg in configs:
                        current = cfg.scale.max().item()
                        if current < needed * (1.0 - 1e-6):
                            cfg.dominated_by.scale = torch.full_like(cfg.scale, needed)
                            changes.append({
                                "node": op.name,
                                "kind": "copy_scale_alignment",
                                "previous_scale": current,
                                "scale": needed,
                            })
                            changed = True
            if op.type in ("Add", "Sub") and hasattr(op, "config"):
                a, b = op.config.input_quantization_config[:2]
                out_cfg = op.config.output_quantization_config[0]
                if a.scale is not None and b.scale is not None and out_cfg.scale is not None:
                    needed = max(float(a.scale.max()), float(b.scale.max()))
                    if float(out_cfg.scale.max()) < needed * (1.0 - 1e-6):
                        changes.append({
                            "node": op.name,
                            "kind": "nonnegative_add_shift",
                            "previous_scale": float(out_cfg.scale.max()),
                            "scale": needed,
                        })
                        out_cfg.dominated_by.scale = torch.full_like(out_cfg.scale, needed)
                        changed = True
            if op.type not in ("Conv", "ConvTranspose", "Gemm", "MatMul", "Mul") or not hasattr(op, "config"):
                continue
            a, b = op.config.input_quantization_config[:2]
            out_cfg = op.config.output_quantization_config[0]
            if a.scale is None or b.scale is None or out_cfg.scale is None:
                continue
            needed = (a.scale.max() * b.scale.max()).item()
            current = out_cfg.scale.max().item()
            if current < needed * (1.0 - 1e-6):
                out_cfg.dominated_by.scale = torch.full_like(out_cfg.scale, needed)
                changes.append({
                    "node": op.name,
                    "kind": "nonnegative_shift",
                    "previous_scale": current,
                    "scale": needed,
                })
                changed = True
        if not changed:
            for op in graph.operations.values():
                if (
                    op.type not in ("Conv", "ConvTranspose", "Gemm")
                    or not hasattr(op, "config")
                    or len(op.inputs) < 3
                ):
                    continue
                a, b, bias = op.config.input_quantization_config[:3]
                if a.scale is not None and b.scale is not None and bias.scale is not None:
                    expected = a.scale * b.scale
                    if not torch.equal(bias.scale, expected):
                        changes.append({
                            "node": op.name,
                            "kind": "bias_product_scale",
                            "previous_scale": float(bias.scale.max()),
                            "scale": float(expected.max()),
                        })
                        bias.dominated_by.scale = expected.clone()
            return changes
    raise RuntimeError("quantization scale constraints did not converge")


def _iter_audio_files(root: str | Path) -> list[Path]:
    directory = Path(root)
    if not directory.is_dir():
        raise FileNotFoundError(f"Calibration audio directory does not exist: {directory}")
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
    )


def _load_mono_16k(path: Path) -> np.ndarray | None:
    import soundfile as sf

    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if sample_rate != 16000 or audio.shape[1] != 1:
        return None
    return np.ascontiguousarray(audio[:, 0], dtype=np.float32)


def _frame_bands(backbone, frame_512: torch.Tensor) -> torch.Tensor:
    from _backbone_base import features_from_spec

    window = backbone.dsp.window.detach().to(dtype=torch.float32)
    spec = torch.fft.rfft(frame_512 * window, n=N_FFT).view(1, 1, N_BINS)
    features = features_from_spec(spec)
    return backbone.bandmap.bm(features)


@torch.no_grad()
def _samples_from_waveform(
    wrapper,
    backbone,
    waveform: np.ndarray,
    frame_indices: list[int],
) -> dict[int, dict[str, torch.Tensor]]:
    """Causally stream one utterance and capture the requested frames."""
    device = next(wrapper.parameters()).device
    state = [
        torch.zeros(*shape, dtype=torch.float32, device=device)
        for shape in expected_state_shapes(backbone)
    ]
    analysis_buf = torch.zeros(N_FFT, device=device, dtype=torch.float32)
    selected = set(frame_indices)
    captured: dict[int, dict[str, torch.Tensor]] = {}

    def advance(frame_512: torch.Tensor) -> torch.Tensor:
        bands = _frame_bands(backbone, frame_512)
        outputs = wrapper(bands, *state)
        for idx in range(N_STATE_PORTS):
            state[idx] = outputs[idx + 1]
        return bands

    # Burn-in frame: 512 zeros, matching StreamingLBMCRN priming.
    advance(analysis_buf)
    hops = waveform[: (waveform.shape[0] // HOP) * HOP].reshape(-1, HOP)
    for index, hop in enumerate(hops):
        analysis_buf = torch.cat(
            [analysis_buf[HOP:], torch.from_numpy(hop).to(device=device, dtype=torch.float32)]
        )
        snapshot = {f"state{idx}": state[idx].clone() for idx in range(N_STATE_PORTS)}
        bands = advance(analysis_buf)
        if index in selected:
            snapshot["bands"] = bands.clone()
            captured[index] = snapshot
    return captured


def build_calibration_from_wav_dir(
    wav_dir: str | Path,
    wrapper,
    max_samples: int = 64,
    frames_per_utt: int = 8,
    max_utterances: int = 8,
) -> list[dict[str, torch.Tensor]]:
    """Deterministically sample frames from 16 kHz mono utterances."""
    backbone = wrapper.backbone
    files = _iter_audio_files(wav_dir)
    rows: list[dict[str, torch.Tensor]] = []
    used = 0
    for path in files:
        audio = _load_mono_16k(path)
        if audio is None:
            continue
        n_hops = audio.shape[0] // HOP
        if n_hops < 4:
            continue
        count = max(1, min(frames_per_utt, n_hops - 2))
        # Skip the first two left-pad hops and stay inside the utterance.
        indices = sorted({int(i) for i in np.linspace(2, n_hops - 1, count)})
        captured = _samples_from_waveform(wrapper, backbone, audio, indices)
        for index in indices:
            if index in captured:
                rows.append(captured[index])
        used += 1
        if len(rows) >= max_samples or used >= max_utterances:
            break
    if not rows:
        raise RuntimeError(
            f"No usable 16 kHz mono .wav/.flac utterances found under {Path(wav_dir)}"
        )
    return rows[:max_samples]


def build_calibration_from_npz(npz_path: str | Path, wrapper) -> list[dict[str, torch.Tensor]]:
    """Load calibration rows from an ``.npz`` archive keyed by input name."""
    backbone = wrapper.backbone
    payload = np.load(str(npz_path), allow_pickle=False)
    if "bands" not in payload:
        raise ValueError(f"{npz_path}: archive must contain a 'bands' array")
    count = int(payload["bands"].shape[0])
    default_shapes = expected_state_shapes(backbone)
    rows: list[dict[str, torch.Tensor]] = []
    for index in range(count):
        row = {
            "bands": torch.as_tensor(payload["bands"][index], dtype=torch.float32).reshape(
                1, 3, 1, N_BANDS
            ),
        }
        for port, name in enumerate(STATE_IN_NAMES):
            if name in payload:
                value = torch.as_tensor(payload[name][index], dtype=torch.float32)
            else:
                value = torch.zeros(*default_shapes[port], dtype=torch.float32)
            row[name] = value.reshape(default_shapes[port])
        rows.append(row)
    if not rows:
        raise ValueError(f"{npz_path}: archive contains no calibration rows")
    return rows


def _load_esp_ppq():
    try:
        import esp_ppq
        from esp_ppq.api import (
            QuantizationSettingFactory,
            espdl_quantize_onnx,
            export_ppq_graph,
            load_native_graph,
        )
        from esp_ppq.api.espdl_interface import generate_test_value, get_target_platform
        from esp_ppq.core import TargetPlatform
    except ImportError as exc:  # pragma: no cover - exercised only with esp_ppq installed
        raise RuntimeError(
            "ESP-PPQ is required for INT16 export but 'esp_ppq' is not importable. "
            "Install the ESP-DL quantization toolchain (esp-ppq) in this environment, "
            "then rerun with --espdl-out."
        ) from exc
    return {
        "module": esp_ppq,
        "QuantizationSettingFactory": QuantizationSettingFactory,
        "espdl_quantize_onnx": espdl_quantize_onnx,
        "export_ppq_graph": export_ppq_graph,
        "generate_test_value": generate_test_value,
        "get_target_platform": get_target_platform,
        "load_native_graph": load_native_graph,
        "TargetPlatform": TargetPlatform,
    }


def _tqt_interested_layers(onnx_path: str | Path) -> list[str]:
    import onnx

    model = onnx.load(str(onnx_path))
    return [
        node.name
        for node in model.graph.node
        if node.op_type in ("Conv", "ConvTranspose", "MatMul", "Gemm")
    ]


def quantize_espdl(
    onnx_path: str | Path,
    espdl_out: str | Path,
    calib_rows: list[dict[str, torch.Tensor]],
    algorithm: str = "minmax",
    int16_lut_step: int = 32,
    tqt_steps: int = 512,
    native_out: str | Path | None = None,
    embed_test_values: bool = False,
) -> dict:
    """Run ESP-PPQ ``w16a16`` quantization and export an ``.espdl`` package."""
    if algorithm not in ("minmax", "tqt"):
        raise ValueError(f"Unsupported algorithm {algorithm!r}; choose 'minmax' or 'tqt'")
    if not calib_rows:
        raise ValueError("Calibration rows are empty; cannot quantize")

    api = _load_esp_ppq()
    QuantizationSettingFactory = api["QuantizationSettingFactory"]
    setting = QuantizationSettingFactory.espdl_setting(num_of_bits=16)
    setting.quantize_activation_setting.calib_algorithm = "minmax"
    if algorithm == "tqt":
        setting.tqt_optimization = True
        tqt = setting.tqt_optimization_setting
        tqt.steps = int(tqt_steps)
        tqt.lr = 1e-4
        tqt.collecting_device = "cpu"
        tqt.block_size = 1
        tqt.interested_layers = _tqt_interested_layers(onnx_path)

    out_path = Path(espdl_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    graph = api["espdl_quantize_onnx"](
        onnx_import_file=str(onnx_path),
        espdl_export_file=str(out_path),
        calib_dataloader=calib_rows,
        calib_steps=len(calib_rows),
        input_shape=None,
        inputs=calib_rows[-1],
        target="esp32s3",
        quant_type="w16a16",
        setting=setting,
        collate_fn=lambda x: x,
        device="cpu",
        error_report=False,
        skip_export=True,
        verbose=0,
    )
    constraints = enforce_nonnegative_shifts(graph)

    for op in graph.operations.values():
        if (
            op.type in ("PRelu", "Clip")
            and hasattr(op, "config")
            and op.config.input_quantization_config[0].num_of_bits == 16
        ):
            cfg = op.config.input_quantization_config[0]
            exponent = int(round(np.log2(float(cfg.scale.max()))))
            step = 1 << min(5, max(1, -10 - exponent))
            op.attributes["int16_lut_step"] = step

    output_names = list(dict.fromkeys(
        value.name
        for op in graph.topological_sort()
        for value in op.outputs
        if value.name not in graph.inputs
    ))
    target_platform = api["get_target_platform"]("esp32s3", "w16a16", False)
    if embed_test_values:
        # Debug-artifact route: embeds every intermediate fixture in the package.
        values = api["generate_test_value"](
            graph, "cpu", calib_rows[-1], output_names=output_names
        )
        api["export_ppq_graph"](
            graph,
            target_platform,
            str(out_path),
            values_for_test=values,
            export_config=True,
            int16_lut_step=int16_lut_step,
        )
    else:
        # Deployment route: serialize the native graph first, then emit a package
        # without embedded fixtures/config.  This is the artifact flashed to the
        # device and matches the frozen 133,680-byte release package.
        native_context = (
            nullcontext() if native_out is not None
            else tempfile.TemporaryDirectory()
        )
        with native_context as tmpdir:
            native_path = (
                Path(native_out) if native_out is not None
                else Path(tmpdir) / "model.native"
            )
            native_path.parent.mkdir(parents=True, exist_ok=True)
            api["export_ppq_graph"](graph, api["TargetPlatform"].NATIVE, str(native_path))
            deploy_graph = api["load_native_graph"](str(native_path))
            api["export_ppq_graph"](
                deploy_graph,
                target_platform,
                str(out_path),
                values_for_test=None,
                export_config=False,
                int16_lut_step=int16_lut_step,
            )
    return {
        "espdl": str(out_path),
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "precision": "w16a16",
        "algorithm": algorithm,
        "calibration_samples": len(calib_rows),
        "int16_lut_step": int16_lut_step,
        "embedded_test_values": embed_test_values,
        "scale_constraints": len(constraints),
        "operations": {op.name: op.type for op in graph.operations.values()},
    }