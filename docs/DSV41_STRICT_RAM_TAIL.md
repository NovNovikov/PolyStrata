# DeepSeek strict full-RAM expert mode

For GGUF DeepSeek V4.1/1214, `--mmap-experts off` without `DS4_COPY_GB`
or the explicit RAM tier means that every routed expert has its weights in
GPU memory or in anonymous system RAM after the model has loaded. Engram
tables retain their separate mapped implementation. This is not a guarantee
against operating-system paging of anonymous RAM; pinning depends on available
Windows commit and CUDA registration capacity.

DeepSeek's physical-RAM budgeting leaves **3 GiB** (3,221,225,472 bytes)
available to the rest of the system, formerly 8 GiB. This applies to
automatic and explicit expert copies, borrowed-tail backing, prewarming
and the optional layer cache. All placement/late-allocation checks still
use actual available RAM; Windows commit remains independently capped
with its original reserve of max(8 GiB, 10% of physical RAM). The separate
demand-store pressure policy and its floors are unchanged.

### Windows CUDA pinned host memory

The page-lock capacity is separate from available physical RAM. Expert copies
remain complete in RAM; their optional registration is deferred until the
engine has allocated its operational host buffers (prompt ring staging,
route/response, swaps, PCIe staging, recent table updates, penalty rows and
explicit DSpark dump). GPU vision host weights are loaded earlier. For
ordinary file-backed borrowing, anticipated file-restore staging also gets
best-effort priority, preserving zero/partial-worker and lazy fallback.
Optional penalty rows are reserved early when possible, and exact pageable
rows remain available if page-locking fails; non-strict recent table
allocations retain their ordinary lazy retry. Expert pinning is not disabled
merely because the decode lane is off: prefill can still use those host pins.
A partial registration is kept for profile-ranked in-place expert pulls; the
remaining copies still use the existing staging. There is no new percentage
cap. A positive `STRATA_DS4_PIN_GB` continues to cap copied expert registration,
including the whole-arena `DS4_COPY_PIN` attempt; explicit
`STRATA_DS4_PIN_BY_NEED=0` keeps the all-or-none behavior. An unsuccessful
whole-arena registration rolls back already registered chunks before optional
partial registration. The final borrowed-tail RAM buffer can still be pinned
under its existing size rule, after the operational buffers. No additional
expert copies are created and no live experts are unregistered during
inference to satisfy another allocation. Calibration still measures the
actual staged/mapped paths after this registration phase.

The prefill and vision paths can borrow the expert tail's VRAM. All bytes
needed for a loan, including a partially covered slot's complete step, must
have a verified host backup before any GPU slot is overwritten. When the exact
CPU-expert complement needs more RAM, an automatic tail backup may shrink by
whole steps (recent/landing slots are still reclaimed first). If no backup was
allocated earlier, the engine considers a new one only from actual surplus
after all CPU expert copies, and only for a legal useful prompt/vision loan.
Unused automatic backing is returned, and a resize never holds two arenas.
The effective
maximum prompt chunk is then bounded by the actual retained backup; if a separate scratch area fits above the configured free-VRAM reserve,
the engine can use an ordinary unborrowed chunk instead. If neither safe
backing nor separate scratch fits, prefill uses the regular 16-token window
path. The context length and DSpark configuration are unchanged. Strict peer-helper
GPU mode (not ordinary layer-split/TP) uses the host-routed serial window
path, because the chunk and async paths cannot use peer expert placements;
strict peer requests need `--parallel 1 --threads off`, and the
effective TP is 1; incompatible parallel/threaded requests fail at startup. This does not affect a single GPU.
If an explicit backup setting forbids shrinking it, a full-copy memory
shortfall remains a clear startup failure. A disabled tail backup permits
unborrowed prefill, not restoration from the model's files.

The engine reports retained RAM backing, the actual safe chunk ceiling, and
bytes restored from RAM after a loan. A strict worker never falls back to
re-reading routed expert weights from the model file during generation.
If GPU vision cannot obtain a backed loan, existing vision fallback/error
handling applies; forced GPU mode is not silently overridden in strict full-RAM mode. Failed backup
preparation refuses the loan before changing slots. A failed transfer that
cannot safely restore expert state terminates the worker instead of returning
tokens from corrupt expert weights.

Explicit positive demand store (`--ssd-cache`, `DS4_STORE_GB`) and runtime
file-verification diagnostics (`DS4_CHECK_SWAPS`, `DS4_CHECK_LEND`,
`DS4_DBG_SLOTS`) conflict with strict full copies; remove those options or
choose the non-strict mode. Ordinary `auto`, `on`, and explicit hybrid
copy/tier paths keep their existing behavior apart from the new physical-RAM reserve.

NUMA-split host copies are staged as complete matrix rows before TP selection,
and recent fills copy only each member’s correct gate/up and down slices.
Expert table publications coalesce repeated addresses in host order and
are checked; a failed/overflowed update stops
the strict worker before those owners can be used. Recent-fill upload or event
failures cannot publish an unconfirmed slot or leave a stuck fill; a drain
timeout refuses the loan even if the last fill subsequently completes.
Strict Metal mode skips optional CPU-expert zero-copy and file lookahead
(not ordinary GPU-resident experts), since those paths cannot safely use
the copied and dynamically moved host weights. Non-strict modes are unchanged.

The semantic checkpoint identity records the effective chunk geometry.
Separately, disabled/invalid values of the exact opt-in DSpark head and CPU IQ
flags now share the absent flag identity. A current serial worker accepts
`cache_prompt:false` even with no semantic checkpoint directory; it bypasses legacy mark/pin
publication as well as read/reuse, including image requests. The API does
not send the new option to older workers.
