# Same-input INT16 mask reference

`bench_mask_ref_64x258.npy` is the frozen quantized mask reference for the
deterministic benchmark vector produced by
`../host/reference.py` (`131,072` PCM16 samples, `fnv1a32 = 0x59d969d2`).

| Property | Value |
| --- | --- |
| Shape / dtype | `(64, 258)` / `int16` |
| Layout | `[real(129), imag(129)]` per frame; the imag half is all zero for this model |
| Payload | `33,024 B` (the `.npy` file is `33,152 B` with its header) |
| `.npy` SHA-256 | `6f1dd9f3fabb35335a254217032742ea08b58eae9394ff981905c089d8cc7dbf` |
| Payload SHA-256 | `92907bdd463e6f3b91e1102156e7d578f00a55755e11fab53732f3cba3f937d6` |
| Mask exponent | `-14` (all 64 frames) |
| Sequence FNV-1a32 | `0xe0a25a76` |

## Provenance

The 64 frames are the model frames produced by the first 64 real input hops
after the component's zero-input burn-in frame. For each frame the reference is
the frozen INT16 NATIVE graph export of `checkpoints/lbmcrn-v1.0-int16.espdl`
replayed with the frozen ESP-PPQ device reference handlers, and the output is
quantized at the frozen mask exponent `2^-14`.

The graph input is the component's own quantized band tensor: the shipped
component firmware was built with the frozen r5 `CAP2_*` recipe and run under
Espressif's Xtensa QEMU, which reproduces the hardware mask real channel for
all 64 frames of this vector. The captured band codes (3 x 129 per frame,
exponent `-12`) are replayed through the frozen graph, so the reference does
not depend on the host float32 feature approximation.

The file contains only deterministic integer mask codes. It has no audio,
private paths or capture-specific metadata.

## Verification

Build the benchmark with the optional dumps, capture the UART log, and run:

```sh
python3 examples/lbmcrn_benchmark/host/reference.py \
  --verify-device bench.log \
  --mask-reference examples/lbmcrn_benchmark/reference/bench_mask_ref_64x258.npy \
  --pcm-reference /tmp/bench_input_reference.wav
```

Expected mask evidence:

```text
[verify] mask_reference=.../bench_mask_ref_64x258.npy fnv1a32=0xe0a25a76
[verify] mask_max_lsb=0
[verify] mask_mismatches=0
[verify] mask_frame_mismatches=0
```