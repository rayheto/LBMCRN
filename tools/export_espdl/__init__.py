"""Self-contained single-frame ONNX + ESP-DL INT16 export pipeline for LBMCRN.

Typical use from the repository root::

    python -m tools.export_espdl \
        --checkpoint checkpoints/lbmcrn-v1.0.pt \
        --onnx-out build/lbmcrn-v1.0.onnx \
        --espdl-out build/lbmcrn-v1.0-int16.espdl \
        --calib-wav-dir data/calib_wavs

Only the frozen deployment contract lives here; the training-time backbone and
streaming runtime are imported read-only from the repository root.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from .export_onnx import (  # noqa: E402
    DEFAULT_PARAMETERS,
    INPUT_NAMES,
    MASK_SHAPE,
    N_BANDS,
    N_BINS,
    N_FFT,
    N_STATE_PORTS,
    OUTPUT_NAMES,
    STATE_IN_NAMES,
    STATE_OUT_NAMES,
    SingleFrameExport,
    build_export_model,
    expected_state_shapes,
    expand_scalar_prelu,
    export_onnx,
    load_lbmcrn,
    verify_onnx_graph,
    verify_ort_parity,
)

__all__ = [
    "DEFAULT_PARAMETERS",
    "INPUT_NAMES",
    "MASK_SHAPE",
    "N_BANDS",
    "N_BINS",
    "N_FFT",
    "N_STATE_PORTS",
    "OUTPUT_NAMES",
    "STATE_IN_NAMES",
    "STATE_OUT_NAMES",
    "SingleFrameExport",
    "build_export_model",
    "expected_state_shapes",
    "expand_scalar_prelu",
    "export_onnx",
    "load_lbmcrn",
    "verify_onnx_graph",
    "verify_ort_parity",
]

__version__ = "1.0.0"