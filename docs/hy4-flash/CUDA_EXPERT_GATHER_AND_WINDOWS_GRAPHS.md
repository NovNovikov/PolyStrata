# Hy4.1 experimental CUDA decode paths

Both switches are off by default. Set them in the **native worker's** environment (or the launcher config's `env`) before launching; no rebuild is needed to change either switch. Compare one switch at a time with the same model, prompt, context, quantized KV, VRAM reserve and expert pool.

## `STRATA_HY4_FLASH_GPU_GATHER_EXPERTS=1`

Use with CUDA, `--resident-experts --resident-experts-full-ram`, and the default enabled resident direct DMA. Compare against that same full-RAM configuration with the switch unset. A split-RAM baseline does not isolate this change.

One mapped-host allocation replaces the existing immutable pinned full-RAM expert source, not a second copy of it. One GPU kernel gathers the gate, up and down payloads of up to 32 missing experts into their existing GPU destinations. It observes separate plane strides and sizes; it reads/writes neither padding nor GGUF/Engram mmap. The same supplier path services ordinary and DFly decode misses. Prefill layer streaming and startup upload still use the existing paths. The supplier waits for its stream to finish before publishing the slots to the compute stream, and never retries a group on DMA after a gather may have written it.

Check for `HY4_FLASH_GPU_GATHER first_group` in the logs. The startup line can report mapping unavailable (the original DMA is used); non-vector-aligned, oversized, or repeated destination groups also use ordinary ordered copies. The teardown line reports gather groups and logical traffic; normal offload counters still include those bytes, although it is GPU loads rather than copy-engine DMA. Physical PCIe link traffic/efficiency needs hardware measurement. This experiment targets small decode batches and can be slower than copy-engine DMA.

## `STRATA_HY4_FLASH_WINDOW_GRAPH_SAFE=1`

This selects a guarded graph path for **Windows CUDA SM8x, one GPU, partial resident expert tier, DFly exact verification**, after the indexer has engaged, with the dense arena and graph-safe attention geometry. It supersedes the older `STRATA_HY4_FLASH_WINDOW_GRAPH=0` on that route, so the control launch need not be edited. A global `STRATA_HY4_FLASH_GRAPHS=0` or `STRATA_HY4_FLASH_DFLY_GRAPH=0` still prevents capture. Other platforms, ordinary decode and full-resident DFly are unchanged. Incompatible diagnostic/host-observer cases stay eager; in particular this experiment does not record checkpoint host downloads.

The first real window of each width and four-token indexer carry is eager and provisions its scratch; inputs, weights and mailboxes are prepared outside recording. At capture the CUDA model work stays on one compute stream: no shared-expert or attention-gate event forks, no optional conditional child graph, no scratch growth. Device inputs and supply mailboxes are included in lifetime/shape invalidation. The independent expert service's stream, routing, rollback and committed-prefix logic are unchanged. On Windows the worker submits the graph stream before waiting on a GPU-written mailbox. If an unlaunched capture is invalidated and CUDA cleanup plus the mailbox proof succeeds, the worker retires the experiment's graphs and retries the same window once eagerly. A failed submitted graph is never retried as if it were unlaunched.

Check for `HY4_FLASH_WINDOW_GRAPH_SAFE captured` and `replay`; an eager warm-up alone is not proof of graph replay. Logs print the reasons for eager-only admission and any recording fallback. No Windows/RTX benchmark or reproduction of the original driver failure was performed in the GPU-less build environment. Compare identical greedy outputs, accepted draft rows, stop/cancel and resumed checkpoints on real hardware before evaluating t/s.
