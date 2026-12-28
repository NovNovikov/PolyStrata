# Muse / Strata-Glimmer: startup LoRA adapters

The native CUDA Glimmer executable can apply ordinary GGUF LoRA adapters
to the Muse language model at runtime without merging/requantizing the
base GGUF. LoRA is off by default.

Add to the existing startup arguments, in the intended order:

```
--lora "D:/Models/Muse-adapter.gguf"
--lora-scaled "D:/Models/second-adapter.gguf:0.6"
```

`--lora FILE` uses user scale 1.0; `--lora-scale FLOAT` changes the
immediately preceding adapter (or use `--lora-scaled FILE:FLOAT`).
Repeat these flags to stack adapters. Paths with spaces and Windows drive
letters are supported. In a Strata run config, put the entire ordered
stack in `user_args`, alongside any existing options. A manual edit to
the stack in `args` takes precedence over its previous generated copy.
Setup, Settings and launch rebuilds preserve the stack as one ordered
setting; deleting the entire stack from the previous launch suppresses
that installed stack on subsequent launches. An explicit launch-time
LoRA option replaces the entire stack for that launch (not just one
flag); a standalone scale without an adapter is rejected.
Adapters are fixed for the lifetime of a running engine; a process
can tear down and reload another adapter, but cannot host two live
nonzero Muse LoRA engines concurrently. A request with
`"lora": false` on an adapter-loaded Muse server returns 400. Restart
without the flags (or with scale zero) for unadapted inference.

The GGUF adapter must have `general.architecture=muse-glimmer`,
`general.type=adapter`, `adapter.type=lora`. Its complete F32, F16 or BF16
pairs use `blk.N.{attn_q,attn_k,attn_v,attn_gate,attn_output,ffn_gate,ffn_up,ffn_down}.weight.lora_{a,b}`
and optionally `token_embd.weight.lora_{a,b}` and `output.weight.lora_{a,b}`.
The embedding pair uses GGUF axes `[rank, vocab]` and `[rank, hidden]`.
Input embedding and output head adapters are independent even if the
unadapted head shares the base embedding table.
Ranks are 1..512 (summed rank at a site <=512); scale is user scale times
alpha/rank, or user scale if alpha is zero/absent. Invalid shapes, unknown
tensor targets, nonfinite factors or scales and unsupported adapter variants
are rejected rather than quietly ignored. GGUF writers may preserve up to
two trailing singleton axes on each matrix; those do not change its
interpretation. An out-of-bounds error reports the file length, data and
tensor offsets, expected payload length, and dtype. If those bytes are
past the end of the file, check the download size or checksum before
retrying. To validate the same adapter payloads without loading the model
or allocating VRAM, run:

```
strata-glimmer --info MODEL.gguf --lora ADAPTER.gguf --mmproj PROJECTOR.gguf
```

Omit `--mmproj` to check only the adapter. The projector check reads the
tensor metadata and ranges; it does not encode images or validate every
weight value. Rebuild all engine objects when updating from a build that
used a different native GGUF tensor descriptor layout.

For a standard PEFT adapter directory containing `adapter_config.json`
and `adapter_model.safetensors` for Muse Glimmer 1.5 30B:

```
python tools/muse_peft_lora_to_gguf.py PATH_TO_ADAPTER OUTPUT.gguf
```

This local converter needs only Python. It retains the original F32/F16/BF16
factor bytes except for Q/K B row order: the PEFT rotate-half layout is
converted to the native GGUF interleaved layout, within each head, as the
base Muse converter does. A factors are not permuted. It rejects unsupported
targets, modules_to_save, bias, DoRA, rsLoRA, rank/alpha patterns, nonstandard
geometry and incompatible types. Do not feed raw PEFT layout factors to a
GGUF loader without performing that conversion.

## Runtime scope and cost

- Native NVIDIA CUDA, **one GPU**. Solo, paged continuous batching, and
  image-containing prompts share the same adapted text projection paths.
  Vision projector adapters, HIP/Metal/SYCL, multi-GPU and the legacy
  persistent `--kv-spill-dir` tier are unsupported and explicitly refused.
- Q/K/V and attention-gate deltas are applied after the base linear
  projections (including fused K/V), before QK norm, RoPE, KV writes
  and attention-gate sigmoid. The output projection uses the actual gated
  attention result. FFN gate/up deltas precede SwiGLU, and the down delta
  uses the actual activated vector. DFlash's target verification uses the
  same adapted target/taps; the draft's shared output head also receives
  the output-head delta before scoring. Token embeddings are adapted before
  normalization on CPU and GPU, including the draft's shared anchor and
  mask token lookups. Image projector rows and the independently trained
  draft transformer are not adapted.
- Fused base projection kernels remain in use where their results are
  materialized. When an adapted FFN or output projection needs an FP32
  activation, the corresponding gate/quant fusion is bypassed. A LoRA
  on the output head disables the exact bitplane argmax acceleration.
  Adapter factors are allocated as FP32 on GPU, using the existing Strata
  delta kernels. VRAM is budgeted before model placement. If an adapted
  FFN layer would be partly CPU-resident, startup fails with an explicit
  message: lower context or select `--cpu-ffn 0` if VRAM permits.
  CPU-offloaded FFN layers which do not have FFN adapters remain supported.
- No LoRA kernels are launched for zero-scale adapters or when no
  adapters were supplied. No base quantization kernel is changed.
  LoRA numerical overhead and speed depend on rank, count, quantization,
  context, and GPU; no performance claim is made without actual measurement.
- Native semantic disk checkpoints include SHA-256 identity of ordered
  factor bytes, types, rank and effective scales; content-identical copies
  can reuse across restart while different scales, order, content or the
  unadapted model cannot. Live RAM/paged caches never switch adapter
  identity within a process. Old checkpoints remain in the usual quota
  and are invalidated by executable identity as on any new build.

## Verification

`glimmer_lora_host_test` tests the real native GGUF loader, all projection
types, stacked factors, identity and rejection on CPU.
`tools/test_muse_peft_lora_to_gguf.py` checks the converter and individual
Q/K output rows against an independent oracle. The HTTP Muse checkpoint
test includes launch-stack order and per-request startup-only guard.

The native GPU regression is
`glimmer_unit_tests --filter test_muse_lora_runtime`. It builds a synthetic
F32 Muse base, an independent CPU-merged reference and a low-rank adapter on all eight projections, the input
embeddings and the output head, compares full-vocabulary teacher-forced logits, and
requires zero-scale bit parity and a nonzero adapter effect. This is a
real CUDA test, not a mock. Run it on the target GPU before relying on
numerical parity; clean compilation alone does not establish it.
A production RTX 4090/Windows run should also compare greedy output and
checkpoint hits with real GGUFs, including DFlash on/off and image_url
history. The development cloud has no GPU.
