# Run Hy4.1-Flash GGUF across CUDA, HIP, Metal, and SYCL

[Optional control vectors (CUDA)](CONTROL_VECTORS.md) · [All optional performance A/B switches](PERF_EXPERIMENTS.md)

[简体中文](README.zh-CN.md) · [Apple Silicon (Metal)](README_MAC-Metal.md)

## Models (`AngelSlim/Hy4.1-flash-GGUF`)

Keep both GGUF shards in the same directory (Shard 2 is identical across all Hy4.1 quants and automatically deduplicated on disk to save 59 GiB per extra quant; legacy Hy4.0 Shard 2 files are rejected by full SHA-256 verification). Pass the directory or the first shard as `MODEL`.

| Model | GGUF files | Routed bank | Recommended hardware |
|---|---|---:|---|
| `IQ2_CH` | `Hy4.1-flash-IQ2_CH-00001-of-00002.gguf`, `Hy4.1-flash-IQ2_CH-00002-of-00002.gguf` | `41.44 GiB` | 12–24 GB VRAM + 64 GB RAM, Arc Pro B70, 64 GB unified rigs |
| `IQ2_AH` | `Hy4.1-flash-IQ2_AH-00001-of-00002.gguf`, `Hy4.1-flash-IQ2_AH-00002-of-00002.gguf` | `49.73 GiB` | 64–96 GB Macs, 24–32 GB VRAM + 80–128 GB RAM |
| `Q4_K_M` | `Hy4.1-flash-Q4_K_M-00001-of-00002.gguf`, `Hy4.1-flash-Q4_K_M-00002-of-00002.gguf` | `83.35 GiB` | 128 GB+ RAM / unified memory, 32–96 GB VRAM |

Companion assets (optional, auto-attached when present):
- **DFly2.1 Drafter:** `Hy4.1-flash-DFly2.1-Q8_0.gguf` (`907,787,200` B, default ON with adaptive backoff, up to 7 lossless draft tokens/step)
- **SigLIP2 Vision:** `mmproj-Hy4.1-flash-bf16.gguf` (`971,849,088` B, CPU default with 0 VRAM on `< 22 GB` discrete GPUs, GPU on `>= 24 GB` / UMA, override with `--vision-mode cpu|gpu`)

## Hardware and memory

Supported across **NVIDIA CUDA, AMD HIP, Apple Silicon Metal, and Intel Arc SYCL** (Windows, Linux, macOS).

With **30×512 SWA ring KV compaction**, 128K context requires only **`1.70 GiB` FP16** (or **`< 1.0 GiB` Q8_0**) instead of `5.91 GiB`, lifting Apple Silicon Metal's context limit to `128K–256K+`.

Use `--plan` on the target card to inspect the GPU expert pool and SWA KV budget. The 59.01 GiB FP8 E4M3 Engram table in Shard 2 streams asynchronously from NVMe/SSD on demand. Existing local Hy4.0 `.strata` packs remain discoverable and runnable read-only.

## Build

Run these commands from the checkout root. The RTX 4090D uses `CMAKE_CUDA_ARCHITECTURES=89`. For another GPU, use its compute capability or `native`.

```bash
cmake -S engine -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -G Ninja
cmake --build build --target strata --parallel 16

python3 -m venv .venv
.venv/bin/python -m pip install -r terminal/requirements.txt -r terminal/requirements-monitor.txt
```

- The CUDA build uses the GGML sources shipped under `engine/third_party`. Keep `libstrata_kq.so` beside `strata` for K-quant prefill. Offline Python installation requires local wheels.
- `requirements-monitor.txt` installs Textual for the terminal screens. A headless HTTP service can use `requirements.txt` alone and launch with `--no-tui`.
- The CUDA build includes the GGUF vision projector reader. Pillow is in `requirements.txt`. Keep `libstrata_kq.so` beside `build/strata` for quantized prefill.

## Launch and query

The launcher selects the engine from the main model file. A hy4-flash GGUF uses `strata`. A native SQ `.strata` model uses `strata-hy4`. The steps below use GGUF.

With the build above, the launcher finds `build/strata` automatically. Set `MODEL` once in your shell to the model directory or first GGUF shard.

```bash
export MODEL=/path/to/Hy4-flash-Q4_K_M_MTP_Q8_0
./tools/hy4_flash/launch-hy4-flash.sh --plan
./tools/hy4_flash/launch-hy4-flash.sh
```

The first launch prepares `pack/` in the model directory. Set `PACK` to a writable directory if necessary. The launcher plans the expert pool, MTP depth, prefill chunk and CPU expert settings using the model and available hardware. The plan is an estimate; actual memory usage depends on the request.

When the service is ready, query its OpenAI-compatible endpoint from another terminal:

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"hy4-flash","messages":[{"role":"user","content":"What is two plus two?"}],"temperature":0,"reasoning_effort":"none","max_tokens":20}'
```

Add `--no-tui` for headless operation. Stop the default service with `.venv/bin/python terminal/strata.py launch --stop --preset hy4-flash`. If you set `PRESET` or `PORT`, use that preset when stopping or that port when calling the API.

### Speculative decoding

The launcher selects built-in MTP automatically when the model and available VRAM support it. To enable DFly, download the published [hy4-flash DFly Q8_0 drafter](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/blob/main/hy4-flash_dfly_Q8_0.gguf) to a separate directory. Keep `MODEL` set to the main model, as in the launch example above.

```bash
./tools/hy4_flash/launch-hy4-flash.sh --dfly-model /path/to/drafts/hy4-flash_dfly_Q8_0.gguf
```

With a 16 GiB VRAM budget and a 33,024-token context limit, the Q8_0 DFly drafter needed about 1 GiB of the planned budget. The GPU pool for trunk experts was 4.90 GiB with DFly and 4.22 GiB when MTP was enabled with its draft experts in host RAM. With the full model, we measured each workload once using 4,096 input tokens and 512 generated tokens. DFly increased decode speed from 36.8 to 38.7 tok/s for prose and from 37.5 to 47.6 tok/s for code relative to the default with drafting off.

Passing `--dfly-model` selects DFly. The default is three draft tokens per verification window. Add `--draft-tokens 4` to try four or `--plan` to preview the settings.

**Experimental, opt-in DFly accepted-prefix expert admission (CUDA):**
add `--dfly-defer-expert-promotion` to the native engine's run-config
`user_args` alongside the existing DFly flags. It is **off by default**.
The option requires a single GPU and the window supply route for partially
resident experts. Full GPU residency has nothing to promote. Unsupported
partial/peer paths fail explicitly rather than silently using the old policy.
No additional VRAM staging allocation is made. The partial-tier experiment
`STRATA_HY4_FLASH_DFLY_NO_WINDOW=1` is incompatible and is refused before
the first output (for a resident tier, before loading its RAM complement).

During a verify pass, misses use the existing rotating 32-expert overflow
slots (deduplicated per layer), and speculative-only hits do not change heat
or CLOCK bits. After rewind commits the anchor and accepted prefix, only
eligible GPU misses of those rows can enter the permanent tier. Already
resident accepted hits and new admissions are protected for the replay.
If the exact overflow copy is still present it can move device-to-device;
otherwise it is fetched again from host backing. This can add H2D traffic
for accepted experts, while preventing rejected guesses from evicting hot
experts or causing complement D2H exchanges. Speedup is therefore workload
dependent and not claimed without an A/B measurement.

Set `STRATA_HY4_FLASH_DFLY_EXPERT_LOG=1` for one
`HY4_DFLY_EXPERT_ROUND` line per committed/rolled-back verification window;
`HY4_DFLY_EXPERT_TOTAL` reports cumulative totals at expert-worker shutdown.
Counters distinguish accepted/speculative routing entries (hits/misses),
deduplicated accepted/rejected staged expert bytes, extra promotion H2D/D2D,
complement evictions D2H, and admitted/evicted/denied experts. DFly's usual statistics keep target
forward time (`verify_ms`) separate from `rewind_ms` and the subset spent
on expert promotion (`promotion_ms`); the request's offload counters include
the final committed replay. CPU activation
traffic is not included in these **expert-weight byte** counters. Run the
same model, context, prompt, seed and draft width with the flag removed and
present; compare output tokens, DFly acceptance and timings.

**Windows CUDA, partial expert residency:** DFly continues to verify multiple tokens together with CPU/GPU expert offload, but the whole-window CUDA graph is off by default. Some Windows drivers invalidated capture after the initial eager passes. In an existing launcher/config, only previously generated automatic graph settings are migrated; explicit overrides are retained. The other graph modes (full-resident verification and ordinary decode) are unchanged. To explicitly experiment with whole-window recording, use `STRATA_HY4_FLASH_WINDOW_GRAPH=1`; `=0` is the narrow workaround for an older engine. If a capture fails before launch and the stream, device and expert mailboxes can be proven unchanged, the new engine discards it and retries the same exact window eagerly. It never retries an attempted graph launch or a failed GPU execution. An unrecoverable device or expert-service error requires restarting the worker.

Use the engine's default CPU expert worker count or `--pool-workers N` appropriate to the CPU. Setting more workers than the process's available threads can heavily slow expert verification; the startup warning gives the recommended count.


## Launch options

| Option | Default | Meaning |
|---|---|---|
| `MODEL` | Required | Main model directory or first GGUF shard. |
| `STRATA_BIN` | Auto-detected | Optional path to the GGUF engine if you built it elsewhere or want to select a specific build. |
| `PACK` | `<model directory>/pack` | Prepared pack directory, created on first launch. |
| `GPU` / `PORT` / `PRESET` | `0` / `8080` / `hy4-flash` | GPU index, HTTP port and saved preset. |
| `CTX` | `196608` | Maximum context in tokens. |
| `EXPERT_VRAM` | Automatic | GPU trunk expert budget in GiB. See `--plan` for the selected context and drafter. |
| `MTP=on/off` or `--mtp on/off` | Automatic | Enable or disable built-in MTP. |
| `DRAFTING` or `--drafting` | `auto` | `auto`, `mtp`, `dfly` or `off`. |
| `DFLY_MODEL` or `--dfly-model PATH` | Unset | External Q8_0 DFly GGUF. |
| `DRAFT_TOKENS=N` or `--draft-tokens N` | MTP automatic, DFly `3` | MTP accepts 1–7, DFly 1–5. When MTP is enabled, the full model typically drafts three and Prune25 drafts one. |
| `KV` | `int8` | Latent KV precision, `int8` (Q8_0) or `fp16`. |
| `CPU_MISS_MAX` | `16` | Maximum cache misses computed on the CPU per layer. Zero disables CPU expert execution. |
| `--resident-experts` | Off | Split expert storage between VRAM and RAM. |
| `--vision on/off` | `off` | Accept `image_url` in chat requests. The main model decodes image requests. Text-only requests can use the selected drafter. |
| `STRATA_HY4_FLASH_VISION_SHARD` | Auto-detected with vision on | Select the mmproj GGUF if it is outside the model directory or there are multiple candidates. With a single `mmproj*.gguf` beside the main model, use `--vision on` alone. |
| `--set KEY=VAL` | Unset | Override a generated environment setting or advanced engine argument. |

### Engine settings

Use `--set KEY=VAL` to override the launcher's settings.

| Setting | Default | Meaning |
|---|---|---|
| `STRATA_HY4_FLASH_CPU_WORKERS` | `32` | CPU expert worker threads. |
| `STRATA_HY4_FLASH_CPU_TIER` | best available | CPU expert row kernels: `scalar`, `avx2` or (default on CPUs with AVX-512 VNNI) the VNNI tier. All tiers give the same bits; this only caps the speed tier, for tests and diagnosis. |
| `STRATA_HY4_FLASH_PREFILL_CHUNK` | Hardware-dependent | Tokens per prefill chunk, for example `512`, `1024`, `2048`, `4096` or `auto`. |
| `STRATA_HY4_FLASH_PREFILL_BORROW` | Selected by the launcher | `1` allows prefill to borrow VRAM from the trunk expert pool. Use `0` to disable it. Split residency (`--resident-experts`) skips borrowing. |
| `STRATA_HY4_FLASH_PREFILL_LAYER_MAJOR` | `1` | Process long prompts layer by layer. Can be disabled under a tight VRAM budget. |
| `STRATA_HY4_FLASH_PREFILL_GROUP_ROWS` | `1024` | Prefill row capacity per expert. For an `exceeds row capacity` error, try `2048`. |
| `STRATA_HY4_FLASH_MTP_HOST_EXPERTS` | Automatic | Place the MTP experts in host RAM under tight VRAM budgets, saving about 3.6 GiB on the full model. |
| `STRATA_HY4_FLASH_ENGRAM_IO` | `mmap` | Read Engram rows through the page cache or request `direct` for direct I/O. |

For supported single-GPU configurations with a full host copy, the launcher considers available VRAM, chunk size and the expert pool budget. With borrowing enabled, it can allocate the allowance for larger prefill chunks to the decode expert pool. When prefill needs workspace, the engine temporarily reduces the number of GPU expert slots. On return to decode it restores pool capacity and refills slots. KV cache, dense weights and the drafter retain their own budgets.

Append `--plan --output json` to your launch command and inspect `plan.hy4_flash_prefill.borrow` and `chunk`. Add `--set STRATA_HY4_FLASH_PREFILL_BORROW=0` to compare the budget with borrowing disabled. In the engine log, `HY4_FLASH_PREFILL_LOAN phase=prefill` and `phase=decode` record the actual loan and return. The `scratch` field is in bytes.

- [Semantic disk checkpoints](SEMANTIC_CHECKPOINTS.md) for text, native vision and DFly.

### Resident prefill VRAM admission

On a single CUDA GPU (fixed KV reservation, normally 20 GiB or larger), the
resident partial expert serving path tries to allocate the entire configured
layer-major superchunk residual and the largest packed whole-layer expert
staging bank before allocating the permanent expert tier. These buffers
remain allocated across requests, DFly verification, and disk checkpoint
restore. They are borrowed by layer-major calls and do not need a new
allocation after decode warms its scratch and graphs. Small non-layer-major
prefills can subdivide the idle layer bank into one or two compact expert
staging rings, then drain and return it before the next request.
If the pair allocation succeeds but the unpublished expert tier fails with
a confirmed OOM, the allocator releases the whole uninitialized residency
and attempts the original dynamic admission once.

`--expert-vram` remains a cap; the allocator may choose fewer slots to leave
room for the actual prefill buffers, still-unloaded dense/indexer/drafter
weights, scratch, and `--vram-reserve-mib` (default 768 MiB).
The old host/dynamic or streamed expert path remains available when the
whole reservation cannot fit; this is reported, not silently forced.
Explicit `STRATA_HY4_FLASH_PREFILL_LAYER_MAJOR=0`, diagnostic modes,
one-shot non-serving calls, and `STRATA_HY4_FLASH_PREFILL_LM_R=host` bypass
the persistent allocation; `vram` retains its existing allocation request.
An explicit `--vram-reserve-mib` also applies in the dynamic fallback,
beside its legacy scratch guard. Automatic and explicit ping-pong may allocate a second bank if live free
VRAM covers it, the remaining (not yet allocated) planned scratch,
remaining dense weights and the user's free target.

The startup `HY4_PREFILL_RESERVE plan/committed` lines show exact bytes and
whether both allocations were admitted. `HY4_PREFILL_ROUTE` reports the
reserved-device, dynamic-device or host path with live free memory and
required bytes. This is a conservative budget, not a guarantee of inference
speed or a promise that an unrelated application cannot consume free VRAM.

### Opt-in: full owning RAM backing for resident experts

On a single discrete NVIDIA CUDA GPU, add the following flags to the existing
native launch (including Windows GGUF shards):

```text
--resident-experts --resident-experts-full-ram
```

The default `--resident-experts` split is unchanged. With the new flag, every
**trunk** expert has one immutable owning host copy, including those cached in
VRAM. Expert misses upload from that copy; eviction no longer copies the victim
weights GPU→RAM. The expert VRAM budget and admission/routing policy are the
same. Engram remains mmap-backed. DFly/CPU experts and the ordinary prefill
paths still work; the flag does not change the draft model's own allocation.

This needs roughly the entire padded expert weight size in RAM, not just the
RAM complement. For example, a 95.3 GiB split host pool plus 3.15 GiB cached
expert payloads is roughly 98.4 GiB host backing with the new option, plus
bounded staging/model runtime overhead. The engine checks actual available
physical RAM, commit and process limits. If insufficient, it refuses startup
rather than silently returning to split residency. If pinning is unavailable,
the log explicitly reports complete pageable/registered host backing with
bounded pinned staging; the backing is still complete and immutable. No second
whole host copy is created. Multi-GPU/UMA and older/unavailable implementations
are rejected; the launch flag requires a rebuilt supported CUDA engine.

Compare the same model, prompt, expert VRAM, context and DFly settings with and
without the new flag after restarting the worker. Startup logs
`HY4_FLASH_RESIDENT storage=full-ram` report host/GPU bytes and transport.
`HY4_FLASH_RESIDENT_DMA request mode=... miss_h2d_bytes=... eviction_d2h_bytes=...`
reports completed resident expert-miss uploads and eviction-weight downloads
for each request (not logits, activations, Engram, or metadata). In full-RAM
mode eviction D2H must be zero; the layer-major prefill H2D/D2D counters are
logged separately as before. Measure actual tokens/s on your GPU; eliminating
eviction D2H does not guarantee a particular speedup.


### Native Hy4 image checkpoints

The CUDA native Hy4 engine now reuses exact vision projections and target KV
for GENI requests. Keep using `--vision-shard mmproj.gguf` and the existing
`--hy4-checkpoint-dir`, `--hy4-checkpoint-mib`, `--hy4-checkpoint-count` options.
No extra vision cache flag is needed. The live/parked comparison includes
ordered fully-consumed image spans, not just the repeated image placeholder ID.
A changed image, geometry, order, or truncated image can only resume before
its first incompatible row. The same text-only pre-image prefix remains
eligible. MTP image requests still bypass paired text KV caching; DFly image
requests remain target-only. Text-only DFly and MTP are unchanged.

The native DSI1 bundle contains resized RGB pixels and exact geometry. The
worker binds SHA-256 of those normalized pixels, projector/runtime identity,
and canonical F32 projection bytes. Unchanged images reuse the exact same
rows in a bounded 512 MiB active RAM set plus delete-on-close scratch; disk
LRU and normal appends cannot evict this active set. Duplicate images share
projection rows. Old reused images do not upload projection rows or read
spill files during subsequent prefill. Only the image rows in the actually
recalculated chunk enter VRAM. A changed projector requires worker restart.

The same locked checkpoint directory holds exact image sidecars and P/L/S/F1/F2
KV marks. Sidecars use at most one quarter of the disk budget; together the
chosen marks and required projections fit the configured total. A projection
scan is read-only on disk; sidecar publication belongs to the jointly
admitted KV plan, not to an arbitrary or cancelled encode. For vision, the
plan is read-only until the full prompt succeeds. Up to 96 MiB of exact SWA
mark captures are kept across chunks; completed global KV/indexer rows
remain append-only. Cancelling before the full-prompt commit preserves the
previous P and its sidecars even with one snapshot slot. Once that bounded
disk commit starts, it completes before STOP is reported or an answer token
is emitted, so cancellation cannot strand an evicted old P with no new P.
A tight quota
may retain P/L and drop S/F, rather than claim a hit on different image rows.
Private active spill is separate, bounded to 1–8 GiB with disk checkpoints
(or 8 GiB maximum when disk checkpoints are off); it never survives
the process. Genuine read/geometry/capacity errors produce a clear failure
or exact cold fallback, never a placeholder-only match.

`--vision-mode auto` selects from actual live free device memory, reserved
headroom and the image geometry, after the model/drafter are loaded.
Explicit `cpu` and `gpu` remain supported. CPU and GPU validate the same
GGUF tensor formats (including Q8_0 matrices and FP16/BF16 vectors); CPU
reads Q8_0 directly without dequantizing the entire projector to a second
RAM copy. Non-finite newly encoded or loaded projection rows are rejected.
The projector is held only
while missing images are encoded and destroyed before target prefill;
Auto can switch to CPU on a recoverable CUDA allocation failure. The
`HY4_FLASH_VISION` log records new encodes, RAM/disk/spill hits, duplicate
count, actual encoding backend (or `cache`), and live memory estimates.
