# Optional DeepSeek V4.1 CPU expert kernels (PolyStrata)

Three independent experiments, disabled unless the environment value is exactly
`1`. Set the desired flags before starting the server; for example, on Windows:

```bat
set "DS4_CPU_IQ_GATE_FUSE=1"
set "DS4_CPU_IQ1M_RANGE=1"
set "DS4_CPU_IQ2S_BATCH=1"
```

The same keys can be supplied in the existing Python server run config `env`
object. Omit a key or set it to `0` for the upstream implementation. All flags
are process-wide; restart to change them.

| Flag | CPU expert work |
| --- | --- |
| `DS4_CPU_IQ_GATE_FUSE` | IQ1_S and IQ1_M gate/up pair: reuse the existing Q8_K activation preprocessing across both projections; clamp and apply SwiGLU within bounded row tiles. IQ2 formats have no corresponding preprocessing and keep their original gate/up path. |
| `DS4_CPU_IQ1M_RANGE` | IQ1_M single-token CPU projection: amortize the existing packed-activation preparation over the row range. Multi-token already has a batched path and is not changed by this flag. |
| `DS4_CPU_IQ2S_BATCH` | IQ2_S CPU projection: four rows per tile at one token, shared weight-grid decode for up to four activations of the same expert at multiple tokens. Odd row/token tails are handled. |

The gate/up flag takes precedence over IQ1_M range in the matching gate/up
pair; IQ1_M range still applies to its down projection. Their savings must
not be added. IQ2_S batched applies independently to IQ2_S projections. The
experiments are limited to the checked AVX2 arithmetic path and fall back to
the stock kernels elsewhere. No quantization, expert choice, routing, cache
layout, model weights, output type, sampler or checkpoint payload is changed.
The IQ1 preprocessors fall back to the existing exact non-prepared arithmetic
when their size/range checks fail. No other model uses these entry points.

Normal decode, prefill and speculative verification all use the same CPU
expert row functions. The new path never combines different experts or changes
the order of their accumulation. A single-token and a multi-token activation
line per applicable flag are emitted on first completed dispatch in both startup
calibration and evaluation (not per row), for example:

```
ds4: DS4_CPU_IQ2S_BATCH active (evaluation, single-token CPU expert rows)
ds4: DS4_CPU_IQ2S_BATCH active (evaluation, multi-token CPU expert rows)
```

Only the `evaluation` lines establish that an optimized CPU projection ran
after model load; `startup` lines can come solely from calibration. Neither
means that every expert, token or block used the path. GPU-resident and streamed GPU experts are unchanged.
If a relevant activation line is absent, a comparison is not measuring that
experiment. The adaptive CPU/PCIe lane and DSpark timing-based backoff algorithms remain
unchanged; changed CPU timings can shift their decisions. Persistent PCIe
calibration keys use independent namespaces for each nonzero effective flag
mask; a CPU with no eligible experiment uses the original zero-mask key.
This prevents cached class costs or a prior whole-device off verdict from
contaminating the other test arm. No old calibration entries are removed. Exact CPU projection
arithmetic does not guarantee bit-identical whole-model output across different
CPU/GPU placements or time-dependent speculative schedules.

The semantic checkpoint lookup identity already incorporates the DS4 environment
settings; changing active flags can select a separate namespace (unset and disabled/invalid values share the off identity) without deleting
existing files. A flag does not enable DSpark. Results can be compared using
the same input corpus and unchanged launch/sampling/context configuration,
each flag alone and their combination. Check CPU/PCIe placement and actual
draft activity when comparing timings.

The native `ds4_cpu_iq_test` tests all eight combinations through the production
CPU gate/up, quantize and down entry points against stock dot dispatch. It also asserts positive dispatch separately for startup and evaluation,
checks invalid flag values, forced AVX/SSE fallback, concurrent six-worker
rows and all eight calibration namespaces. Its optional `--bench` reports local single-worker ABBA timing on the
5120×2304 expert matrices using 64-row work intervals. This is a microbenchmark,
not an end-to-end Windows/RTX4090 speed claim. In particular fusion and range
share IQ1_M work, and IQ1_S savings may be small or negative depending on the
CPU. Use the existing full-model benchmark before changing defaults.
