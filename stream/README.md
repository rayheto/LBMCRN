# Bounded-Memory Streaming API

`stream/` provides a bounded-memory, causal frame-by-frame streaming interface (`StreamingLBMCRN`) wrapping the frozen LBMCRN v1.0 model.

Unlike calling the full-file `LBMCRN.forward()` API independently on adjacent chunks—which resets convolution history, GRU states, and overlap-add buffers—`StreamingLBMCRN` carries fixed-size state across frames and matches full-file causal `LBMCRN.forward()` output point-by-point (`max_abs_diff < 1e-5`).

## State Footprint

Each `StreamingLBMCRN` instance maintains an isolated `StreamingState` with constant memory (6,288 `float32` state elements plus an input tail queue strictly smaller than one 256-sample hop):

| Buffer | Shape | Purpose |
| --- | --- | --- |
| `analysis_buf` | `(512,)` | Causal STFT analysis ring buffer (32 ms at 16 kHz) |
| `tf_caches` | `(1, 16, 2, 33)`, `(1, 16, 4, 33)` | Causal depthwise convolution caches (`SepTF`, dilation 1 and 2) |
| `gru_states` | `(1, 792)`, `(1, 792)` | Recurrent states for the two `BandMixBlock` temporal GRUs |
| `ola_y`, `ola_w` | `(512,)`, `(512,)` | Overlap-add synthesis and squared-window accumulators |
| `in_queue` | `(<256,)` | Pending partial-hop samples for `process_chunk()` |

## Hop, Alignment, and Flush Semantics

- **Sample rate / window / hop**: 16 kHz mono, 512-sample causal analysis window, 256-sample (16 ms) hop.
- **Startup alignment**: The first 256-sample input hop primes the 512-sample causal left-pad window and overlaps with the burn-in frame, so `process_frame()` returns `None` on hop 1 and a `(256,)` `float32` array on every subsequent hop (one-hop OLA alignment delay).
- **End-of-stream (`flush()`)**: Zero-pads any buffered partial hop (`< 256` samples) from `process_chunk()`, drains the final 256-sample OLA overlap tail, and trims the returned array to match the exact total number of input samples fed since initialization or the last `reset()`.
- **Post-flush & reset contract**:
  - Calling `flush()` twice is idempotent and returns an empty `float32` array.
  - Calling `process_frame()` or `process_chunk()` after `flush()` without calling `reset()` raises `RuntimeError`.
  - Calling `reset()` (either after `flush()` or mid-stream without `flush()`) clears all caches and recurrent states cleanly for a new utterance.

## Usage

### Fixed 256-Sample Frame API (`process_frame`)

```python
import numpy as np
from stream import HOP_SAMPLES, StreamingLBMCRN

streamer = StreamingLBMCRN.from_pretrained(device="cpu")

outputs = []
for hop in hops:  # each hop is a finite 1D float32 array of shape (256,)
    out = streamer.process_frame(hop)
    if out is not None:
        outputs.append(out)

outputs.append(streamer.flush())
enhanced = np.concatenate(outputs)

# Start a new utterance cleanly:
streamer.reset()
```

### Arbitrary Chunk Size API (`process_chunk`)

```python
import numpy as np
from stream import StreamingLBMCRN

streamer = StreamingLBMCRN.from_pretrained(device="cpu")

outputs = []
for chunk in variable_length_chunks:  # any 1D finite float32 chunk size
    out = streamer.process_chunk(chunk)
    if len(out) > 0:
        outputs.append(out)

outputs.append(streamer.flush())
enhanced = np.concatenate(outputs)  # exact same sample count as total input
```

## Verification

Run the standalone regression suite (requires only Python stdlib, `numpy`, and `torch`):

```bash
python tests/test_streaming.py
# or
python -m unittest tests/test_streaming.py
```

The test suite verifies `< 1e-5` point-by-point equivalence against full-file `LBMCRN.forward()` across 513 non-hop-aligned frames, short boundary lengths (`1` to `16000`), variable chunk sizes, utterance-to-utterance and mid-stream `reset()`, `flush()` semantics, multi-instance isolation, O(1) steady-state memory, and failure-detection proofs for naive chunking and missing `reset()`.

## Embedded C++ / ESP-IDF Component

The standalone C++17 ESP-IDF component is [`components/lbmcrn`](../components/lbmcrn/README.md). It follows the same one-hop startup alignment as this Python streaming API and implements bounded-memory processing with a caller-provided allocator, zero real-time allocation, `flush()` tail draining and PCM16 output. On-device consumers are the [`examples/xiao_xvf3800_uac`](../examples/xiao_xvf3800_uac/README.md) USB audio example and the [`examples/lbmcrn_benchmark`](../examples/lbmcrn_benchmark/README.md) pure-inference benchmark.
