# DeepSeek V4.1 Flash 1214 semantic checkpoints (PolyStrata)

Opt-in on the existing single-request engine:
```
--dsv41-checkpoint-dir "D:/Strata/cache" --dsv41-checkpoint-mib 32768 --dsv41-checkpoint-count 32
```
Or a run config:
```json
"dsv41_checkpoints": {"directory": "D:/Strata/cache", "max_mib": 32768, "max_files": 32}
```
Native directories use a dedicated `deepseek41` subdirectory; Muse and Hy4 stores do not mix. Without the flag the existing engine, parallel scheduler, adaptive expert cache and legacy session slots remain unchanged.

The actual HTTP template determines exact P/L/S/F1/F2 depths: before the final prompt token; latest completed assistant turn; system prefix; current and preceding fifth-turn milestones. DeepSeek's shipped template rewrites reasoning according to the final user turn, so milestones are marked in a verified full-history render, not guessed from a truncated template. Alternate templates only use a boundary if its prefix is exact. Image placeholder depths are remapped after normalized DSI1 expansion.

A disk snapshot saves the state at a completed prefix: target and DSpark SWA/partial compressor state, completed compressed latent rows/index keys, original tokens and canonical Engram token history (including vision sentinels). In semantic mode the engine stops and seeds DSpark at real boundaries before capturing; it does not use the historical fused snapshot optimization which only captured trunk rings exactly. The final prompt token is always evaluated again to produce fresh logits. Runtime expert weights are not duplicated by this cache.

Exact BF16 projected image rows are preserved in the active conversation and persisted with the normalized image content, complete numerical projection identity, ordered token span and byte digest. Sidecars are committed after a successful validated prompt. A missing or corrupt sidecar never authorizes reuse of an unmatched image-bearing checkpoint. New images are normally encoded; an evicted sidecar on cold restart can require fresh encoding/re-prefill, and an active working set larger than the configured projection budget is rejected rather than silently accepting a different projection.

The identity includes actual open model/shard/companion files and their change markers, loaded metadata, executable, initial expert placement/profile, GPU and numerical options/environment. A changed initial profile or incompatible numerical configuration can cause a cache miss. The cache retains exact computed prefix state, not a promise that a fresh calculation with different kernel/chunk scheduling produces identical floating-point rounding.

Committed-file quotas apply across the store; image sidecars have a quarter-budget limit. Temporary storage requirements are described below. State staging is bounded by the disk quota and current available RAM/Windows commit, with headroom; memory-constrained snapshots are explicitly skipped. Checkpoint I/O is cancellable between chunks and native transfers. Partial canceled prefill cannot publish semantic states. The server reports actual reuse and save statuses (including bounded misses). `strata_checkpoint:false` reads but does not publish; `cache_prompt:false` neither reads nor publishes semantic states and clears the request's live context after answering.

Current restrictions: Windows/Linux only, `--serve --parallel 1`. The legacy disk session slot feature (`STRATA_DS4_SLOT_KEEP=1`) is an alternate store, not used concurrently. The approximate `STRATA_DS4_DISK_SKIP_W`/`STRATA_DS4_RAM_SKIP_W` paths are refused because they may skip different experts according to dynamic residency. No restrictions are added when semantic checkpoints are off. Other hardware backends are not validated by the CUDA builds.

Host and HTTP synthetic tests exercise state container, semantic milestones, image identity, quotas, cancel and restarts. A physical CUDA test can use `POLY_DSV41_CHECKPOINT_NATIVE_ARGV` with the exact native executable/model and `POLY_DSV41_CHECKPOINT_NATIVE_IDS` with a legal text-token sequence; repeat with a DSpark model and without it. Real production inference, VRAM and speed remain hardware-dependent.

The configured quota caps committed files. New partials and hard-linked transaction backups can temporarily retain old and new payloads, requiring additional free disk space. On an unsupported filesystem or a staging/IO failure, image-related publication is skipped or rolled back; the prior checkpoint remains available when the filesystem permits recovery. A process killed during a prepared image transaction rolls it back on the next launch. STOP before commit rolls back the transaction.


### DeepSeek expert RAM and recent cache (Strata 0.2.47)

For GGUF with explicit `--mmap-experts off`, the loader sizes the actual
CPU expert copies, including host copy-spares, after placing primary and
helper GPU experts and allocating the copy metadata. When that complement
does not fit available RAM or system commit, it converts only enough automatic
recent/PCIe landing slots to permanent GPU experts. It checks the budget
again after freeing the temporary staging memory. It does not change allocated
VRAM, move a peer expert, change the GPU swap spare or prefill borrow range,
or force PCIe streaming off. The upstream fast host backup for borrowed
prompt space is retained when the trimmed recent cache makes enough room.
If that still cannot satisfy the full copy, an automatic backup may be
released; an explicit `DS4_TAIL_RAM_BAK` choice is not overridden.

If the host copy still cannot fit, startup names the shortage instead of
quietly leaving part of the expert set on disk. An explicit `DS4_RECENT` is
not modified; an incompatible explicit value fails with a message. The
test overrides `DS4_COPY_GB` and `STRATA_DS4_RAM_TIER` continue to own their
copy policy. Auto/on mmap modes and the DSpark layer placement rules are not
changed.
