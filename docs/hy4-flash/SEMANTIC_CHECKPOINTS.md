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
GEN/GENI clients can opt in using `hck=read` or `hck=DEPTH,...` with at most five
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
request-local RAM. For text, if that arena cannot be allocated, native falls back to
exact cuts (`route=split`) rather than dropping marks. Set
`STRATA_HY4_FLASH_CHECKPOINT_SPLIT=1` to test the old traversal against the
same checkpoint workload; numerical identity includes this environment flag.

Native GENI workers additionally advertise `hy4_vision_checkpoints=1` when
the same store supports image-bearing requests. Their semantic identity
includes exact ordered FP32 projected image spans, not merely placeholder
tokens. Marks are rounded down to a complete image boundary and indexer
alignment; no partial-image snapshot is admitted. Disk sidecars and KV
snapshots share the same lock and byte quota. The separate legacy MTP,
multi-GPU, elastic KV and legacy pack state are not supported by this disk
port. DFly2/2.1 uses this port for text; image requests use target-only
generation. A missing capability in an older binary leaves ordinary
inference intact. No Windows RTX4090 generation timing has yet been measured.

### Diagnosing a full or partial prefill

A new native worker advertises `INFO hy4_checkpoint_diagnostics=1`. Every
accepted generation reports one `HY4_CACHE_REUSE` (wire `CKDIAG`, terminal
`[strata] checkpoint reuse:`) before prefill, and on normal completion or
cancellation one `HY4_CACHE_SAVE` (`CKSAVE`) before DONE. Older workers
remain compatible; the terminal says once when the capability is absent.
The native request counter is local to the worker, not a user or conversation
identifier. No token IDs, prompts, hashes, image contents or file paths are
included.

* `prompt`, `reused`, `recalc_planned`, `source` are the actual prompt
  length, chosen usable prefix, remaining work and donor
  (`live`, `ram`, `disk`, `none`). `policy` explains when reuse is disabled.
* `live_lcp` is the exact token prefix, even if not all of it is present
  physically. `live_available` is bounded by the committed KV/indexer
  cursor. `live_aligned` additionally applies the indexer pool alignment
  and excludes the final prompt token (needed for logits). `live_best` is
  the actual deepest legal position after validating *all* SWA ring tags.
  `live_swa_first/last/intervals` describe the inclusive bounds and number
  of disjoint valid depth intervals; the bounds alone do not guarantee
  every intervening depth is valid. `swa_gap` explains why a matching
  text prefix can require full recomputation.
* `ram_lcp` is the greatest token prefix over searched parked conversations;
  `ram_best` is the greatest usable aligned depth over them.
  `ram_donor_lcp` and `ram_swa_*` describe that best candidate, even if it
  was not ultimately chosen. `ram_park` reports parking admission/skip
  reasons. RAM bytes/evictions describe this worker's actual cache.
* `disk_files` is the indexed file count; `disk_eligible` counts shallower
  marks, `disk_key_matches` counts matching filenames,
  `disk_deepest`/`disk_key_depth` are their respective deepest depths.
  `disk_exact_depth` is the deepest attempted candidate whose header,
  identity and token IDs were verified, **not** necessarily a usable KV
  image. `disk_requested_depth` is the deepest matching candidate beating
  the live/RAM donor; `disk_restored` is the depth actually restored after
  payload and SWA verification. `disk_attempted/rejected` and
  `disk_last_failed_depth/disk_failure` explain fallback. A mismatching
  filename does not tell whether the profile or text changed; the combined
  `identity_or_prefix_mismatch` reason is deliberate and does not cause
  extra header reads or payload hashing. `disk_store` distinguishes a
  disabled/unconfigured, unsupported, locked, I/O-failed or changed-model
  store from a ready store; `disk_plan` distinguishes restore-only and
  disabled request policy.
* For vision, prompt/token counts are the actual expanded image-placeholder
  sequence sent to the native engine. `image_common` limits the raw text LCP
  on exact ordered image-span identities; `live_image_limit` further applies
  committed length, and the RAM equivalents report the selected parked
  candidate. `image=diverged/partial/missing` distinguishes a changed
  ordered span, a prefix ending inside an image, or a span absent on one side.
  `matched` means all encountered complete spans match, not that every
  image in the entire prompt has been compared. `projection_*` preparation
  counts are exact per-request encoder/cache events; `vision_prepare_ms`
  and `vision_plan_ms` are separate from prompt computation and KV
  restore. `vision_commit_ms` is the deferred sidecar/KV publication part
  of the completed prompt phase; it is not counted twice as prefill. Projection bytes/files/evictions describe the same locked disk
  store separately from KV bytes/files/evictions; both consume its quota.
  `projection_planned_depth` and `projection_approved_marks` report read-only
  planning before prefill. The final `projection_persisted_depth`,
  `vision_commit` and `vision_capture_bytes_peak` report actual publication
  or cancellation. A capture before the final successful prompt is not a
  saved mark; `cancelled_before_commit` leaves the previous disk state
  untouched, and `commit_skipped_primary_unavailable` explains when no
  new marks are published because the highest-priority one is unavailable. Once successful prefill
  crosses the publication point, ordinary STOP waits for its bounded commit;
  a process kill or storage failure during the multi-file commit can still
  leave an earlier mark evicted before its replacement is available. That
  is a safe cache miss, not a guarantee of transactional replacement. A
  `vision_commit=commit_finished` record means the publication attempt
  finished; inspect individual mark outcomes for successful saves.
  `vision_mark_unavailable` means
  that an image-dependent mark could not be admitted (quota, unavailable
  exact rows, cancellation or I/O). No false reconstruction of historical
  image identities or hashes is performed to diagnose a miss.
* The final `marks` list pairs each aligned planned depth with its
  save outcome. Quota bytes/files, current occupancy and evictions are
  reported without extra searches; `disk_evictions` is observed by this
  worker since opening the store (including startup quota trim),
  `disk_evicted_now` during this request. A historical eviction by another
  worker is unknowable from missing files. Mark status describes that
  request's save attempt, not a guarantee of persistence forever.
* A value of `-1` means not measured/not applicable; zero means no matching
  or usable depth was observed. `restore_ms` is separate from
  `prefill_ms` (prompt-phase wall time including checkpoint captures/saves
  but excluding initial reuse/restore and post-prefill sampling/drafter
  overhead). `prefill_complete=0` means the prompt phase was interrupted;
  its elapsed time includes partial work until cancellation returned.
  `first_output_ms` is the elapsed post-restore wall time until the first
  emitted token, or -1 if none. `recalc_done` counts completed
  prompt rows, not partial work in an interrupted forward pass. An error
  after the early diagnostic does not claim successful final work.

### Request flags (native GGUF workers)

On either native launch executable, `cache_prompt: false` bypasses live/RAM
prefix reuse and disk restore for that request, even if the disk cache was not
configured or another process owns the directory. Use
`strata_checkpoint: false` to avoid retaining the new turn; it can still read
existing checkpoints when `cache_prompt` is enabled. Set both for a one-off
request with neither reuse nor retention. Image requests use a separate native
vision bundle and do not read or write these text checkpoints.
