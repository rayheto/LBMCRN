"""Single-frame, stateful ONNX export for LBMCRN v1.0 and isomorphic checkpoints.

The deployment contract consumed by ``components/lbmcrn/src/espdl_backend.cpp``
is a one-frame mask graph with four carried recurrent states::

    inputs : bands [1, 3, 1, 129], state0 [1, 16, 2, 33],
             state1 [1, 16, 4, 33], state2 [1, 792], state3 [1, 792]
    outputs: mask  [1, 2, 1, 129],
             state_out0 .. state_out3 (same shapes as the matching inputs)

``state0``/``state1`` are the two causal ``SepTF`` time histories (2 and 4
frames) and ``state2``/``state3`` are the flattened GRU states of the two
``BandMixBlock`` bottlenecks.  This ordering matches the frozen device graph.

The exporter also expands every scalar ``PReLU`` (``num_parameters == 1``) to a
per-channel slope of shape ``[C, 1, 1]``.  The float expression is unchanged,
but ESP-DL then selects its arithmetic PReLU kernel instead of a large LUT.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn

# Frozen deployment geometry (must match components/lbmcrn).
N_FFT = 512
HOP = 256
N_BINS = 257
N_BANDS = 129
N_STATE_PORTS = 4
MASK_SHAPE = (1, 2, 1, N_BANDS)

STATE_IN_NAMES = ("state0", "state1", "state2", "state3")
STATE_OUT_NAMES = ("state_out0", "state_out1", "state_out2", "state_out3")
INPUT_NAMES = ("bands",) + STATE_IN_NAMES
OUTPUT_NAMES = ("mask",) + STATE_OUT_NAMES

DEFAULT_PARAMETERS = 29220


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_lbmcrn(checkpoint: str | Path, device: str = "cpu"):
    """Load a frozen checkpoint into a fresh :class:`lbmcrn.LBMCRN`."""
    from lbmcrn import LBMCRN

    path = Path(checkpoint)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model = LBMCRN()
    model.backbone.load_state_dict(state, strict=True)
    return model.to(device).eval()


def expected_state_shapes(backbone) -> tuple[tuple[int, ...], ...]:
    """Carried-state shapes derived from the loaded backbone.

    The two SepTF histories and two GRU states are exported flat, matching the
    frozen device graph: ``[1, 16*2*33]``, ``[1, 16*4*33]`` and two ``[1, 792]``.
    """
    shapes: list[tuple[int, ...]] = []
    for blk in backbone.tf:
        conv = blk.dw.conv
        numel = int(conv.in_channels) * int(blk.dw.pad_t) * 33
        shapes.append((1, numel))
    for blk in backbone.bottleneck:
        shapes.append((1, int(blk.state_len(1))))
    return tuple(shapes)


def zero_state_tensors(backbone, device: str = "cpu") -> list[torch.Tensor]:
    return [torch.zeros(*shape, device=device, dtype=torch.float32)
            for shape in expected_state_shapes(backbone)]


class SingleFrameExport(nn.Module):
    """One-frame streaming body: ``bands`` + 4 states -> ``mask`` + 4 states.

    The math is identical to ``StreamingLBMCRN._step_stft_frame`` from the
    band features onward; the STFT, complex mask application and overlap-add
    stay in firmware.
    """

    def __init__(self, backbone) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(
        self,
        bands: torch.Tensor,
        state0: torch.Tensor,
        state1: torch.Tensor,
        state2: torch.Tensor,
        state3: torch.Tensor,
    ):
        bb = self.backbone
        x = bb.sfe(bands)                       # [1, 9, 1, 129]
        x = bb.act(bb.enc1(x))                  # [1, C, 1, 65]
        skip1 = x
        x = bb.act(bb.enc2(x))                  # [1, C, 1, 33]

        # Causal SepTF blocks with explicit time history instead of zero padding.
        # The carried histories enter flat and are reshaped to [1, C, pad_t, F].
        tf_next: list[torch.Tensor] = []
        for idx, blk in enumerate(bb.tf):
            flat_hist = (state0, state1)[idx]
            pad_t = int(blk.dw.pad_t)
            channels = int(blk.dw.conv.in_channels)
            hist = flat_hist.reshape(1, channels, pad_t, 33)
            seq = torch.cat([hist, x], dim=2)   # [1, C, pad_t + 1, F]
            pad_f = int(blk.dw.pad_f)
            if pad_f:
                zeros = seq.new_zeros(seq.shape[0], seq.shape[1], seq.shape[2], pad_f)
                seq_p = torch.cat([zeros, seq, zeros], dim=3)
            else:
                seq_p = seq
            z = blk.pw(blk.dw.conv(seq_p))      # [1, C, 1, 33]
            x = blk.act(x + z)
            next_hist = seq[:, :, -pad_t:, :] if pad_t else seq[:, :, :0, :]
            tf_next.append(next_hist.reshape(1, -1))

        # Causal temporal GRUs, one per BandMixBlock.
        gru_next: list[torch.Tensor] = []
        for blk, st in zip(bb.bottleneck, (state2, state3)):
            x, nxt = blk(x, st)
            gru_next.append(nxt)

        # Decoder, then raw CRM head -> bounded complex mask.
        x = bb.act(bb.pw1(bb.up1(x)) + skip1)
        x = bb.act(bb.pw2(bb.up2(x)))
        y = bb.head(x).permute(0, 2, 3, 1)      # [1, 1, 129, 2]
        mask = bb.head_mask(y).permute(0, 3, 1, 2)
        return (mask, tf_next[0], tf_next[1], gru_next[0], gru_next[1])


@torch.no_grad()
def expand_scalar_prelu(wrapper: SingleFrameExport, dummy_inputs) -> list[dict]:
    """Broadcast each scalar PReLU slope along its input channel axis.

    Returns one record per replaced module describing the expansion.  The
    module weight itself stays 1-D (PyTorch requires that); the ONNX graph is
    rewritten to ``[C, 1, 1]`` after export so ESP-DL selects arithmetic PReLU.
    """
    captured: dict[str, int] = {}
    handles = []

    def _hook(name: str):
        def hook(_module, args):
            captured[name] = int(args[0].shape[1])

        return hook

    scalar_modules = [
        (name, module)
        for name, module in wrapper.named_modules()
        if isinstance(module, nn.PReLU) and module.weight.numel() == 1
    ]
    for name, module in scalar_modules:
        handles.append(module.register_forward_pre_hook(_hook(name)))
    try:
        wrapper(*dummy_inputs)
    finally:
        for handle in handles:
            handle.remove()

    records: list[dict] = []
    for name, module in scalar_modules:
        channels = captured.get(name)
        if channels is None:
            raise RuntimeError(f"Could not infer channel count for scalar PReLU {name!r}")
        parent_name, _, attr = name.rpartition(".")
        parent = wrapper.get_submodule(parent_name) if parent_name else wrapper
        slope = float(module.weight.detach().reshape(-1)[0].item())
        replacement = nn.PReLU(channels)
        with torch.no_grad():
            replacement.weight.fill_(slope)
        setattr(parent, attr, replacement)
        records.append({
            "module": name,
            "channels": channels,
            "slope": slope,
            "expanded_shape": [channels, 1, 1],
        })
    return records


def zero_export_inputs(wrapper: SingleFrameExport):
    """Zero-valued tensor tuple matching :data:`INPUT_NAMES`."""
    device = next(wrapper.parameters()).device
    backbone = wrapper.backbone
    bands = torch.zeros(1, 3, 1, N_BANDS, device=device, dtype=torch.float32)
    states = zero_state_tensors(backbone, device=str(device))
    return (bands, *states)


_zero_export_inputs = zero_export_inputs


def _rewrite_group_conv(onnx_path: Path) -> list[dict]:
    """Lower non-depthwise grouped Conv into sliced ordinary Conv + Concat.

    ESP-DL has no kernel for a non-depthwise grouped convolution in this
    contract, so ``enc2`` (groups=2, 16 channels) is split into two ordinary
    convolutions.  The operation is mathematically exact.
    """
    try:
        import numpy as np
        import onnx
        from onnx import helper, numpy_helper
    except ImportError as exc:  # pragma: no cover - exercised only with onnx installed
        raise RuntimeError("The 'onnx' package is required to rewrite grouped Conv nodes.") from exc

    model = onnx.load(str(onnx_path))
    graph = model.graph
    initializers = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
    nodes: list = []
    new_initializers: list = []
    changes: list[dict] = []
    for node in graph.node:
        attributes = {
            attribute.name: helper.get_attribute_value(attribute)
            for attribute in node.attribute
        }
        groups = int(attributes.get("group", 1))
        weight = initializers.get(node.input[1]) if len(node.input) > 1 else None
        if node.op_type != "Conv" or groups <= 1 or weight is None:
            nodes.append(node)
            continue
        if weight.shape[1] == 1:
            # True depthwise convolution; ESP-DL supports this directly.
            nodes.append(node)
            continue

        base = node.name or "conv"
        outputs: list[str] = []
        for group in range(groups):
            tag = f"{base}_group{group}"
            sliced = f"{tag}_slice"
            out = f"{tag}_output"
            starts = f"{tag}_start"
            ends = f"{tag}_end"
            axes = f"{tag}_axis"
            new_initializers.append(
                numpy_helper.from_array(np.array([group * weight.shape[1]], dtype=np.int64), starts)
            )
            new_initializers.append(
                numpy_helper.from_array(np.array([(group + 1) * weight.shape[1]], dtype=np.int64), ends)
            )
            new_initializers.append(numpy_helper.from_array(np.array([1], dtype=np.int64), axes))
            nodes.append(
                helper.make_node("Slice", [node.input[0], starts, ends, axes], [sliced], name=sliced)
            )
            weight_name = f"{tag}_weight"
            new_initializers.append(
                numpy_helper.from_array(
                    np.ascontiguousarray(np.split(weight, groups, axis=0)[group]),
                    name=weight_name,
                )
            )
            conv_inputs = [sliced, weight_name]
            if len(node.input) > 2 and node.input[2]:
                bias = initializers.get(node.input[2])
                if bias is not None:
                    bias_name = f"{tag}_bias"
                    new_initializers.append(
                        numpy_helper.from_array(
                            np.ascontiguousarray(np.split(bias, groups)[group]),
                            name=bias_name,
                        )
                    )
                    conv_inputs.append(bias_name)
                else:
                    conv_inputs.append(node.input[2])
            nodes.append(
                helper.make_node(
                    "Conv", conv_inputs, [out], name=tag, **{**attributes, "group": 1}
                )
            )
            outputs.append(out)
        nodes.append(
            helper.make_node("Concat", outputs, list(node.output), name=f"{base}_join", axis=1)
        )
        changes.append({
            "node": node.name,
            "groups": groups,
            "original_weight_shape": list(weight.shape),
        })

    if not changes:
        return changes
    del graph.node[:]
    graph.node.extend(nodes)
    graph.initializer.extend(new_initializers)
    used_inputs = {name for node in graph.node for name in node.input}
    kept = [init for init in graph.initializer if init.name in used_inputs]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))
    return changes


def _reshape_prelu_alpha(onnx_path: Path) -> int:
    """Rewrite exported PRelu alpha initializers from ``[C]`` to ``[C, 1, 1]``."""
    try:
        import numpy as np
        import onnx
        from onnx import numpy_helper
    except ImportError as exc:  # pragma: no cover - exercised only with onnx installed
        raise RuntimeError(
            "The 'onnx' package is required to export and rewrite the ONNX graph."
        ) from exc

    model = onnx.load(str(onnx_path))
    graph = model.graph
    alpha_names = {
        node.input[1]
        for node in graph.node
        if node.op_type == "PRelu" and len(node.input) >= 2
    }

    rewritten = 0
    new_initializers = []
    for initializer in graph.initializer:
        if initializer.name in alpha_names:
            array = numpy_helper.to_array(initializer)
            if array.ndim == 1 and array.size > 1:
                initializer = numpy_helper.from_array(
                    np.asarray(array).reshape(array.size, 1, 1), name=initializer.name
                )
                rewritten += 1
        new_initializers.append(initializer)
    if rewritten:
        del graph.initializer[:]
        graph.initializer.extend(new_initializers)

    # Some torch versions inline the slope as a Constant node instead of an
    # initializer; reshape those in place as well.
    for node in graph.node:
        if node.op_type != "Constant" or not node.output or node.output[0] not in alpha_names:
            continue
        for attribute in node.attribute:
            if attribute.name != "value" or not attribute.HasField("t"):
                continue
            array = numpy_helper.to_array(attribute.t)
            if array.ndim == 1 and array.size > 1:
                attribute.t.CopyFrom(
                    numpy_helper.from_array(
                        np.asarray(array).reshape(array.size, 1, 1)
                    )
                )
                rewritten += 1
    if rewritten:
        onnx.save(model, str(onnx_path))
    return rewritten


def _dim_values(shape) -> list[int]:
    return [int(dim.dim_value) for dim in shape.dim]


def verify_onnx_graph(onnx_path: str | Path) -> dict:
    """Validate names, state ports, absence of Pad and PReLU alpha shapes."""
    try:
        import onnx
        from onnx import helper, numpy_helper
    except ImportError as exc:  # pragma: no cover - exercised only with onnx installed
        raise RuntimeError("The 'onnx' package is required to verify the ONNX graph.") from exc

    model = onnx.load(str(onnx_path))
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception:  # pragma: no cover - shape inference is best effort
        pass
    graph = model.graph

    input_names = tuple(item.name for item in graph.input)
    output_names = tuple(item.name for item in graph.output)
    if input_names != INPUT_NAMES:
        raise AssertionError(f"Unexpected ONNX inputs: {input_names} != {INPUT_NAMES}")
    if output_names != OUTPUT_NAMES:
        raise AssertionError(f"Unexpected ONNX outputs: {output_names} != {OUTPUT_NAMES}")

    state_inputs = [item.name for item in graph.input if item.name in STATE_IN_NAMES]
    if len(state_inputs) != N_STATE_PORTS:
        raise AssertionError(f"Expected {N_STATE_PORTS} state inputs, got {state_inputs}")

    pad_nodes = [node.name or node.op_type for node in graph.node if node.op_type == "Pad"]
    if pad_nodes:
        raise AssertionError(
            "ESP-DL rejects Pad nodes (string mode is dropped by the exporter): "
            f"{pad_nodes}"
        )

    initializers = {init.name: init for init in graph.initializer}
    unsupported_group_convs: list[dict] = []
    for node in graph.node:
        if node.op_type != "Conv" or len(node.input) < 2:
            continue
        attributes = {
            attribute.name: helper.get_attribute_value(attribute)
            for attribute in node.attribute
        }
        groups = int(attributes.get("group", 1))
        if groups <= 1:
            continue
        weight = initializers.get(node.input[1])
        if weight is None:
            continue
        weight_shape = list(weight.dims)
        if len(weight_shape) >= 2 and weight_shape[1] != 1:
            unsupported_group_convs.append({
                "node": node.name,
                "groups": groups,
                "weight_shape": weight_shape,
            })
    if unsupported_group_convs:
        raise AssertionError(
            "ESP-DL cannot execute non-depthwise grouped Conv nodes; "
            f"run the grouped-conv rewrite first: {unsupported_group_convs}"
        )

    input_shapes = {item.name: _dim_values(item.type.tensor_type.shape) for item in graph.input}
    output_shapes = {item.name: _dim_values(item.type.tensor_type.shape) for item in graph.output}

    backbone_shapes = tuple(tuple(input_shapes[name]) for name in STATE_IN_NAMES)
    mask_shape = tuple(output_shapes["mask"])
    if all(mask_shape) and mask_shape != MASK_SHAPE:
        raise AssertionError(f"Unexpected mask output shape: {mask_shape} != {MASK_SHAPE}")

    alpha_shapes: list[list[int]] = []
    constants: dict[str, object] = {}
    for node in graph.node:
        if node.op_type == "Constant" and node.output:
            for attribute in node.attribute:
                if attribute.name == "value" and attribute.HasField("t"):
                    constants[node.output[0]] = attribute.t
    for node in graph.node:
        if node.op_type != "PRelu" or len(node.input) < 2:
            continue
        alpha_name = node.input[1]
        if alpha_name in initializers:
            alpha_shapes.append(list(numpy_helper.to_array(initializers[alpha_name]).shape))
        elif alpha_name in constants:
            alpha_shapes.append(list(numpy_helper.to_array(constants[alpha_name]).shape))

    return {
        "onnx": str(onnx_path),
        "bytes": Path(onnx_path).stat().st_size,
        "sha256": sha256_file(onnx_path),
        "input_names": list(input_names),
        "output_names": list(output_names),
        "state_ports": len(state_inputs),
        "state_shapes": [list(shape) for shape in backbone_shapes],
        "mask_shape": list(mask_shape),
        "pad_nodes": pad_nodes,
        "unsupported_group_convs": unsupported_group_convs,
        "prelu_alpha_shapes": alpha_shapes,
        "node_count": len(graph.node),
    }


def export_onnx(
    wrapper: SingleFrameExport,
    onnx_path: str | Path,
    opset: int = 18,
    rewrite_group_conv: bool = True,
) -> dict:
    """Export the wrapper to ONNX, lower grouped Conv, rewrite PReLU, validate."""
    path = Path(onnx_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    inputs = _zero_export_inputs(wrapper)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            inputs,
            str(path),
            input_names=list(INPUT_NAMES),
            output_names=list(OUTPUT_NAMES),
            opset_version=opset,
            dynamo=False,
        )
    group_conv_changes = _rewrite_group_conv(path) if rewrite_group_conv else []
    _reshape_prelu_alpha(path)
    report = verify_onnx_graph(path)
    report["group_conv_rewrites"] = group_conv_changes
    return report


def build_export_model(
    checkpoint: str | Path,
    device: str = "cpu",
    expected_parameters: int = DEFAULT_PARAMETERS,
) -> tuple[SingleFrameExport, list[dict], dict]:
    """Load a checkpoint, expand scalar PReLU, and check the state contract."""
    model = load_lbmcrn(checkpoint, device=device)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != expected_parameters:
        raise ValueError(
            f"Expected an isomorphic {expected_parameters}-parameter checkpoint, got {n_params}"
        )
    if getattr(model.backbone, "candidate", None) != "S-M":
        raise ValueError(f"Unexpected backbone candidate: {model.backbone.candidate!r}")
    if getattr(model.backbone, "head_name", None) != "CRM":
        raise ValueError(f"Unexpected head: {model.backbone.head_name!r}")

    wrapper = SingleFrameExport(model.backbone).eval()
    prelu_records = expand_scalar_prelu(wrapper, _zero_export_inputs(wrapper))

    with torch.no_grad():
        outputs = wrapper(*_zero_export_inputs(wrapper))
    shapes = [tuple(t.shape) for t in outputs]
    expected = ((1, 2, 1, N_BANDS),) + expected_state_shapes(model.backbone)
    if shapes != list(expected):
        raise AssertionError(f"Port contract mismatch: {shapes} != {list(expected)}")
    contract = {
        "parameters": n_params,
        "candidate": model.backbone.candidate,
        "head": model.backbone.head_name,
        "input_shapes": [list(s) for s in expected[:1]] + [list(s) for s in expected[1:]],
        "output_shapes": [list(s) for s in shapes],
        "state_ports": N_STATE_PORTS,
    }
    return wrapper, prelu_records, contract


def verify_ort_parity(
    onnx_path: str | Path,
    wrapper: SingleFrameExport,
    seed: int = 0,
) -> dict:
    """Compare ONNX Runtime against the PyTorch wrapper on seeded inputs."""
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - exercised only with ORT installed
        raise RuntimeError(
            "onnxruntime is required for --verify-parity; install 'onnxruntime'."
        ) from exc

    rng = np.random.default_rng(seed)
    shapes = expected_state_shapes(wrapper.backbone)
    feed = {
        "bands": rng.normal(0.0, 0.5, (1, 3, 1, N_BANDS)).astype(np.float32),
    }
    for name, shape in zip(STATE_IN_NAMES, shapes):
        feed[name] = rng.normal(0.0, 0.05, shape).astype(np.float32)

    torch_inputs = [torch.from_numpy(feed[name]) for name in INPUT_NAMES]
    with torch.no_grad():
        reference = wrapper(*torch_inputs)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outputs = session.run(list(OUTPUT_NAMES), feed)

    mask_diff = float(np.max(np.abs(outputs[0] - reference[0].numpy())))
    state_diffs = [
        float(np.max(np.abs(out - ref.numpy())))
        for out, ref in zip(outputs[1:], reference[1:])
    ]
    if mask_diff > 1e-5:
        raise AssertionError(f"ORT mask parity drift: {mask_diff} > 1e-5")
    if max(state_diffs) > 1e-5:
        raise AssertionError(f"ORT state parity drift: {max(state_diffs)} > 1e-5")
    return {
        "mask_max_abs_diff": mask_diff,
        "state_max_abs_diff": max(state_diffs),
        "seed": seed,
    }