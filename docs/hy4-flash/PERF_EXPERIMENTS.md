# Hy4.1 single-build performance experiment matrix

All switches below are independent opt-ins (unset or `0` is the same-build
control). The expert-bank admission source-index correctness fix is **always
on**. Build `strata` once for Windows CUDA SM89, then restart only the native
worker between cases. Keep earlier optional deferred expert promotion OFF for
this comparison. A fresh worker avoids carry-over of the routing heat and
DFly timing history. Cache files are additionally partitioned by the native
HY4 environment identity; use independent checkpoint/session directories.

## Common baseline and original corpus

Use the previously measured Hy4.1 Q5_K_M model, `--resident-experts
--resident-experts-full-ram`, DFly2.1 `--draft-max 3 --draft-window confidence`,
context 131072, Q8 KV, 5 CPU expert workers, prefill chunk 512, same fixed
expert cap 5.19 GiB, `--vram-reserve-mib 768`, the same control vector and
synthetic prompts. All three original inputs (code, fiction, analysis) with
`cache_prompt=false`, temperature 0, seed 42, `max_tokens=1000`, thinking off,
three independent repetitions each. Keep the original synthetic-prompts.json
rather than creating similar prompts with different tokenization. Measure
cold first run and warm repeats separately. Full RAM is a shared control for
the bank and mapped-source experiments, not an additional per-case variable.

Generate the exact isolated **environment** matrix from the original
`fullram-launch.json` (does not launch or write anything by itself):

```powershell
py -3 tools/hy4_flash/experimental_perf_matrix.py --base-launch "fullram-launch.json" > hy4-experiments.json
```

The caller's benchmark runner takes each case's environment with the **same
newly built binary**, launch parameters, and prompts. Replace the old binary
path in the original `fullram-launch.json`; its recorded path points to an old
commit. `--base-launch` reads only the environment, not argv. For ordinary
decode take the argv and environment from the original no-DFly `launch.json`
(including its explicit session settings), not the DFly launch. Only one experimental switch is `1`
in any case; all others are explicitly `0`. The opt-in statistics are common
to the base and every case. Repeat with `--decoder ordinary` to get only
non-DFly experiments and launch without the DFly model/draft args. No rebuild
is needed. No user model path or token contents are logged by the new phase
counters.

| Switch (prefix `STRATA_HY4_FLASH_`) | Actual experiment |
|---|---|
| `PREFILL_BULK_DMA=1` | Pitched pinned FullRAM copies of contiguous runs, fewer host submissions |
| `PREFILL_ROUTE_HEAT=1` | Collect actual last-128 prompt router IDs to seed cache heat |
| `PREFILL_SPARSE=1` | Compact staged MMQ for text prompts ≤4352 tokens |
| `WINDOW_HOT_CPU_COLD_FIRST=1` | DFly window sends colder misses to CPU first |
| `WINDOW_WIDTH_BALANCE=1` | Per-width/pool CPU vs PCIe service model, probes |
| `DFLY_EXPLORE=1` | Confidence policy learns actual throughput with bounded exploration |
| `DFLY_W1_FAST=1` | Exact shared Q8 row in width-one DFly verification |
| `DECODE_EXTRA_CACHE=1` | Disposable L2 victim cache in preallocated whole-layer weights bank |
| `GPU_GATHER_EXPERTS=1` | Mapped pinned FullRAM GPU gather for decode misses |
| `WINDOW_GRAPH_SAFE=1` | Guarded Windows SM8x partial-DFly CUDA Graph route |

See the exact route requirements and positive execution markers in
[PREFILL_EXPERIMENTS](PREFILL_EXPERIMENTS.md),
[DFLY_PERF_EXPERIMENTS](DFLY_PERF_EXPERIMENTS.md),
[DECODE_EXTRA_CACHE](DECODE_EXTRA_CACHE.md), and
[CUDA_EXPERT_GATHER_AND_WINDOWS_GRAPHS](CUDA_EXPERT_GATHER_AND_WINDOWS_GRAPHS.md).
`DECODE_EXTRA_CACHE` and `GPU_GATHER_EXPERTS` are deliberately mutually
exclusive on this experimental revision; the prefill bulk and sparse routes
are alternatives. Do not combine experiments until individual results are in.

## Measurements and correctness

Require the feature's positive execution marker, not merely a set flag. A
route ineligible for a particular request or a safe fallback is **not** a
successful performance sample for that optimization. Record outputs and token
IDs privately where available, prompt size, reused count, actual GPU slot cap,
peak and minimum free VRAM, TTFT, PP/TG, offered and accepted draft counts,
H2D and D2H payloads, and new `HY4_PERF_PHASE`, `HY4_PERF_REQUEST`,
`HY4_PERF_DFLY_WIDTH`, plus feature-specific logs. The DFly first token is
sampled from the prompt tail and is not included in the verification rounds.
`promotion_ms` is a subset of rewind, not additive. The whole-layer prefill
bank's traffic is logged separately at `HY4_FLASH_LAYER_MAJOR` (do not count it
twice). A bytes/wall-time ratio is effective throughput, not physical PCIe
utilization; CPU/GPU/device service durations can overlap. Do not treat
`device_loop_excluded=1` as zero work. Compare output token IDs where exact
greedy equivalence is expected, and next-turn results after restore, edit,
restart, cancellation and repeated 4K/75K contexts. GPU/CPU numerical rounding
may vary where assignment is changed; never infer numerical equality from
matching output lengths. Test no flags before choosing a new default.

### Combining offload experiments

With width balancing and the extra expert cache both active, the supplier
keeps exact-key L2 hits on the GPU. This is also mandatory with fixed/ratio,
width-fit off, and cold-first off/on: only RAM misses are CPU candidates;
row caps and free primary-slot preference still apply. In auto mode without
width fitting, the existing early/late feedback governs the CPU cap rather
than contaminating the legacy pure-PCIe regression with D2D jobs. The
source-aware width fit models host upload, device copy, submission and CPU
work from completed windows, using mailbox wait estimates to price
overlap. The supplier protects all L2 readers across staging phases. Admission
is restricted to previously reused weights, with a bounded write budget and
no speculative overflow fills. A prefill loan still invalidates the bank.
The ordinary one-token async path (including DFly off) also classifies L2
readers before CPU assignment. They remain GPU jobs; the ratio counts all
primary misses, but only host misses compete for the CPU cap. The auto fit
uses actual H2D and D2D bytes and admission calls, with separate CPU fitting
and the existing CPU guard/probe settings. `HY4_FLASH_CPU_TIER_FIT` reports
its source-aware fit by expert pool; the legacy PCIe-only coefficients are
not measurements of the L2 path.

DFly Explore learns timing separately by actual eager or replay execution,
supplier/cache state, prefix-depth range and number of drafts proposed. Warmup,
graph instantiation, graph fallback and supplier-probe rounds cannot set
steady-state width costs. The supplier can try one neighboring split on selected
rounds without also probing the verify width. Timing survives between comparable
requests; confidence calibration is still fresh per request.

With perf stats enabled, the existing `HY4_PERF_DFLY_WIDTH` line also reports
execution mode counts, L2 source state counts, L2 reads and admission writes,
and how many rounds supplied width-training timing. These measurements do not
establish a performance improvement without a GPU run.

The joint fit records plan-publication wait separately from staging wait; the
CPU merge wait is after both. Early CPU completion establishes only a lower
bound on overlap, not a measured late-arrival duration. Coordinated supplier
probes rotate across router layers for each width and execution class, including
committed turns where the selected layer has no feasible neighbor. The
supplier's bounded cadence stays with native residency, separately for
actual width, eager/replay, cache state and deferred-promotion policy; both
the cadence and layer cursor are separate for each bucket. Short chats
do not reset it. Outer-width probe rounds are excluded. Only successful
nonempty commits consume a scheduled turn.

Sparse prefill remains opt-in and is not recommended as a speed optimization.
In the RTX 4090 experiment at commit 342adfe3, it did not reproduce any of
the nine control outputs (7,944 vs 6,846 total generated tokens); warm prefill
was 149.2 vs 527.7 tokens/s. This does not by itself prove an arithmetic error,
but exact output parity is unverified. It is not part of the five-flag combo.
