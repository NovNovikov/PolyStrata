# Control vectors for Hy4.1-Flash (CUDA)

A control vector changes the model's internal activations at inference time.
It is not a LoRA: it does not change the weights and does not require
requantizing the model. The feature is off unless a file is selected.

In your Hy4.1 run JSON, append these entries to its existing `user_args`:

```json
["--cvec", "D:/Models/Hy4.1/vector.gguf", "--cvec-scale", "1.0", "--cvec-layers", "1:41"]
```

Restart the server. You can also pass the same options directly to the
standalone `strata-hy4` or to `strata --native MODEL.gguf`. A path with spaces
is one argument. `--cvec FILE.gguf:0.5` is an alternative to a separate scale.
If you omit `--cvec-layers`, the file selects its range, or it defaults to
`1:41` (zero-based and inclusive).

Validate a file without loading a model or touching the GPU:

```text
strata-hy4 --cvec-check --cvec "D:/Models/Hy4.1/vector.gguf"
```

The loader reads one GGUF v3 control-vector file, with F32 directions of
width 3072 and rank 1–64. Both sparse per-layer files and the Maya single
global direction are supported. The raw `.bin` is not a GGUF. A scale of zero
still validates the file, but does not allocate the basis on the GPU or run
projection kernels.

The native worker keeps one profile for its lifetime. Reload the worker to
change the path, scale or layer range, or to turn it off. Its in-memory
conversation cache and CUDA graphs are recreated when it is reloaded, so
they cannot resume state computed with a different vector. In a steered
worker, setting `experimental_speed_projection: false` on a request is
rejected rather than silently switching or reusing the wrong state.

The CUDA GGUF engine projects each residual stream after the block's FFN
write, including the layer-major prefill path and native target verification
for DFly. The draft model itself is not steered. A plain or resident-expert
run can use a vector on one GPU; multi-GPU and multi-slot workers are not
supported by this port. Other backends and model families are unchanged.

Format and projection adapted from [Tundra's Hy4.1 integration](https://github.com/alesha-pro/Tundra/commit/c5d5249016a5cf1e0450a1e9e31a6c623c18f889),
licensed under [MIT](../../notices/TUNDRA-HY41-CVEC-MIT.txt).
