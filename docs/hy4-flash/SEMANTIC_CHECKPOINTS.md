# Hy4.1-Flash semantic disk checkpoints

Opt in on a single NVIDIA CUDA GGUF worker with fixed KV reservation:
```json
"hy4_checkpoints": {"directory": "D:/Strata/cache/hy4", "max_mib": 32768, "max_files": 32}
```
Equivalent user arguments: `--hy4-checkpoint-dir DIR --hy4-checkpoint-mib 32768 --hy4-checkpoint-count 32`.
Omit the directory or set a limit to zero to disable. The private
`strata-hy4-v1` subdirectory contains exact token IDs and compressed latent KV.
Use an SSD and do not share these cache files. Stop the worker before deleting them.

The HTTP chat path follows P/L/S/F1/F2 in retention priority, rounded down to
the indexer's pooling boundary. The last prompt token is always evaluated
again to obtain logits. When editing the immediately preceding user turn,
the latest completed assistant in the input provides L. Checkpoints are
captured before reply decoding can overwrite a sliding window. Existing live
KV and RAM conversation parking are preferred whenever they cover a longer
prefix. No disk payload is read when live reuse wins. An aligned live donor
can materialize missing semantic marks at or behind its usable depth when all
actual SWA predecessor tags are still intact.

Snapshots include all logical sparse MLA latent/rotary rows, physical SWA
rings and position tags, and completed indexer pools; the partial carry is
always empty at the chosen depth. Engram reuses the exact token history.
DFly captures the target tail anew, rather than trying to restore a
speculative verification window or draft state. Files bind model/draft
shards, vector basis/scale/ranges, engine binary, CUDA and GPU, configuration,
and numerical environment. Local file identity detects replacement and
ordinary in-place writes without dragging expert mappings into the working
set. The identity is collected before model load, rechecked before READY and
before/after disk transfers. A replacement disables this worker's disk cache.
`HY4_CHECKPOINT restore_ms=...` logs the elapsed whole RAM/disk lookup/restore
separately from prompt compute time. Shared store locking, atomic publication, byte/file limits, and checked
payload integrity are inherited from the Muse disk store.

`cache_prompt:false` disables reuse in that request;
`strata_checkpoint:false` permits disk reads but not writes. Direct native
GEN clients can opt in using `hck=read` or `hck=DEPTH,...` with at most five
ranked positive depths shorter than the prompt. Non-chat routes do not
automatically request disk checkpoints.

Semantic marks no longer cut a prefill superchunk: every layer copies just
the ring rows that will be overwritten, into a bounded host arena. Sparse MLA
rows and completed indexer pools are streamed directly from their committed
prefix after the forward. Marks publish atomically only after the entire
forward succeeds. Existing marks do not allocate an arena. There are no
additional GPU allocations and no change in compute tile width or DFly's
logits/tail. Diagnostic `HY4_CHECKPOINT_PREFILL route=inline` reports captured
marks, host bytes and save time; `HY4_FLASH_LAYER_MAJOR` reports the number of
actual layer traversals and expert bytes. Ring snapshots use up to 96 MiB of
request-local RAM. If that arena cannot be allocated, native falls back to
exact cuts (`route=split`) rather than dropping marks. Set
`STRATA_HY4_FLASH_CHECKPOINT_SPLIT=1` to test the old traversal against the
same checkpoint workload; numerical identity includes this environment flag.

Image-bearing requests, MTP (separate legacy drafter), multi-GPU, elastic KV
and legacy pack state are not yet supported by this disk port. Image requests
continue through their original execution path without claiming a disk hit;
text-only requests can still use disk in a vision-enabled worker. DFly2/2.1
uses this port. A missing capability in an older binary leaves ordinary
inference intact. No Windows RTX4090 generation timing has yet been measured.

### Request flags (native GGUF workers)

On either native launch executable, `cache_prompt: false` bypasses live/RAM
prefix reuse and disk restore for that request, even if the disk cache was not
configured or another process owns the directory. Use
`strata_checkpoint: false` to avoid retaining the new turn; it can still read
existing checkpoints when `cache_prompt` is enabled. Set both for a one-off
request with neither reuse nor retention. Image requests use a separate native
vision bundle and do not read or write these text checkpoints.
