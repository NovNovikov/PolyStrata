# DeepSeek V4.1: isolate three 0.2.47 decode changes

These experiments compare three specific differences from PolyStrata
`d307e9a` (the older DeepSeek implementation). Everything defaults to the current
behavior. Set the desired keys **before** the engine launches, exactly `1` to
enable; omitted or `0` means off. The options are independent of
`DS4_CPU_IQ_*` and `DS4_DSPARK_HEAD_PREFIX`.

| Flag | Old behavior tested |
| --- | --- |
| `DS4_LEGACY_EVICTION` | Do not allocate, track or decay the added per-window heat/last-use tables. Restore the old permanent expert victim (lowest long-term heat), recent-slot fill and landing victim (empty, then least recently used eligible). Does **not** disable expert cache, LAND, recent slots, or RAM store. New ownership, in-flight copy and tail-backup invalidation checks stay intact. The change matters even with LAND off. |
| `DS4_LEGACY_H_QUANT_SERIAL` | For CPU expert intermediate activation quantization, use the caller instead of dispatching pool 0 when two or more rows and non-Q1_0 down weights meet the new pool condition. Q1_0 LUT work keeps its original pooled path. All row math/bytes and output addresses are unchanged. |
| `DS4_LEGACY_POOL_SPIN` | Restore d307e9a's per-spin steady-clock deadline check (instead of checking every 256 spins), including its original sleep/wake loop. Affects all DeepSeek Pool workers, including the CPU expert lane and reader pools, not the ticket/job ownership protocol, worker counts, affinity, or spin budget. |

A successful evaluation emits an `active (evaluation: ...)` line for the
applicable legacy path. The pool line requires an actual worker to observe an
evaluation generation, not merely spawning a pool. No line means the relevant
path has not run. The same binary supports all combinations. Nonzero legacy
masks have independent PCIe lane calibration keys, combined with the effective
CPU-IQ mask; all-zero legacy preserves the old key. Old calibration entries
and semantic checkpoints are not removed. The semantic checkpoint lookup identity distinguishes active legacy flags; absent, 0
and invalid values share the inactive namespace. The timing-only DIAG switch
does not change that hash. The existing executable identity and loaded model/
placement still apply: a newly built EXE does not promise reuse of the previous
binary's disk checkpoints.

## One load, not four: short diagnostic

The three flags above are for an optional full A/B, not a requirement to
repeat a long benchmark. For **one short ordinary serial request** (e.g. 128–256
new tokens on a representative prompt, after the current model loads), use
current behavior and only enable the host timing diagnostic:

```bat
set "DS4_LEGACY_EVICTION=0"
set "DS4_LEGACY_H_QUANT_SERIAL=0"
set "DS4_LEGACY_POOL_SPIN=0"
set "DS4_LEGACY_DIAG=1"
set "DS4_PROF="
set "DS4_PROF_SYNC="
```

The current launcher's JSON `env` overrides shell variables. In **both**
`config.json` and `launch.json`, remove the `DS4_PROF` and `DS4_PROF_SYNC`
keys entirely (setting them to 0 or an empty JSON string is not sufficient).
Set `DS4_LEGACY_DIAG` in the effective launcher run configuration. If either
profiler key is still present, the native program refuses to load the model,
rather than wasting a long startup/profile run. Keep the existing model, resident expert profile, CPU threads,
sampling, context and DSpark settings unchanged. The diagnostic does not launch
extra requests, clear cache, invoke a benchmark, change a sampling option, or
recompute a prompt. It records ordinary work only after startup, does not
introduce CUDA events/synchronizations, and emits stderr lines (the server's `engine.log`) after prefill
and after decode (also on cancellation). It is off by default. Per-request
measurement is supported for the ordinary serial server (`--parallel 1`) and
CLI prompt/decode; the parallel-conversation server leaves it inactive rather
than mixing requests.

Each field is `total milliseconds / call count / item count`. Important fields:

- `cache_tick`: inclusive cache tick wall time; item count is tokens passed to ticks.
- `heat_tick`: **only** the added heat-clock/decay scan, items is layer count; zero with legacy eviction.
- `heat_route_updates`, `heat_adopt_updates`: counts of individual added metadata writes (events in items, batches/layers in calls), with zero ms deliberately. Timing every routed pick would itself distort decode; the direct write cost and indirect placement effect are not inferred from these counts.
- `victim_main`, `victim_fill`, `victim_land`: only victim selection on each path;
  items is candidate extent, not the number of successful evictions.
- `h_quant_pool`, `h_quant_serial`: wall time for intermediate quantization;
  `h_quant_non_q1_eligible` is the subset whose scheduling the second switch changes.
  The item count is rows.
- `pool_submit`, `pool_first_claim`, `pool_wait`: non-h-quant pool submission,
  submission-to-first-recorded worker job claim, and caller wait time; `h_pool_*`
  contains the same measurements for h-quant only. Items is jobs. First claim counts only batches where a worker actually claimed a job; a
  generation noticed after all caller jobs are done does not count. It measures
  scheduling latency, not isolated OS wakeup. Wait includes unfinished computation, not just scheduler overhead,
  and timings overlap; **do not sum them**.

The measurement is host wall time with a small timing/counter overhead, not a
claim that total decode speed is exactly the same as a run without diagnostics.
Divide decode totals by its emitted token count for per-token context. Prompt
timings report newly read tokens. A failed/cancelled prefill may report an
unknown token count (-1) and partial work; the next request has a new snapshot.

The diagnostic identifies which work occurred and its wall-time cost without
four model loads. It is not a causal A/B for the legacy policies: changing
eviction changes dynamically resident experts and their history; a context/KV
restore does not restore that placement or adaptive PCIe decisions. The worker
wait loop is chosen when workers are created. A true old-vs-new decode
comparison requires a controlled separate start with the desired flag and an
identical prompt/profile. No unmeasured speedup is promised. Disable
`DS4_LEGACY_DIAG` for unbiased end-to-end comparisons; use already-collected
identical baselines where valid rather than repeating them.

The native tests exercise exact old victim selection exclusions, six-worker
batch ownership and wakeup, Q1_0/non-Q1 intermediate byte parity, all eight
legacy masks with diagnostics off/on, malformed values, isolation of all 64
legacy/CPU-IQ calibration namespaces, and request snapshot cleanup.
