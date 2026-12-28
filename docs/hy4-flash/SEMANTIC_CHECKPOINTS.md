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
automatically request disk checkpoints. Captures add bounded synchronous
copy/write time at prefill boundaries.

Image-bearing requests, MTP (separate legacy drafter), multi-GPU, elastic KV
and legacy pack state are not yet supported by this disk port. Image requests
continue through their original execution path without claiming a disk hit;
text-only requests can still use disk in a vision-enabled worker. DFly2/2.1
uses this port. A missing capability in an older binary leaves ordinary
inference intact. No Windows RTX4090 generation timing has yet been measured.
