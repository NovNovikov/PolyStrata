# Hy4.1 single-build performance experiment matrix (historical)

This matrix applies to PolyStrata's pre-upstream experimental Hy4 worker only.
The upstream Strata 0.2.47 Hy4 worker does **not** implement these experiment
switches or `--resident-experts-full-ram`. Do not reuse the archived launcher
or feed the generated matrix to the current worker. Use the current launch
profile and the release's native options for a new comparison. Old profiles,
measurements and checkpoint files need not be deleted.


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
steady-state width costs. Outside the joint pair path below, the supplier can
try one neighboring split on selected rounds without also probing the verify
width. Timing survives between comparable requests; confidence calibration is
still fresh per request.

With perf stats enabled, the existing `HY4_PERF_DFLY_WIDTH` line also reports
execution mode counts, L2 source state counts, L2 reads and admission writes,
and how many rounds supplied width-training timing. These measurements do not
establish a performance improvement without a GPU run.

The joint fit records plan-publication wait separately from staging wait; the
CPU merge wait is after both. Early CPU completion establishes only a lower
bound on overlap, not a measured late-arrival duration. Outside the joint pair
path, coordinated supplier probes rotate across router layers for each width and execution class, including
committed turns where the selected layer has no feasible neighbor. The
supplier's bounded cadence stays with native residency, separately for
actual width, eager/replay, cache state and deferred-promotion policy; both
the cadence and layer cursor are separate for each bucket. Short chats
do not reset it. Outer-width probe rounds are excluded. Only successful
nonempty commits consume a scheduled turn.

### Joint width and CPU/GPU selection

When DFly confidence explore, auto width balancing, and the extra expert
cache actually run together on a partial tier, the round selects a **pair**:
verification width and window supplier. There is no additional required
flag for Combo5. Other combinations keep their independent policies.

* The starting point is the historical count-based CPU/GPU fit, **with**
  corrected L2 source classification and eviction rules. Thus this baseline
  is not a reproduction of 342adfe: use that exact executable for that
  comparison. Both arms keep verified L2 readers on GPU and respect the same
  CPU limits. The source-aware fit may propose a different split, but fitting
  individual layers no longer grants it control of subsequent rounds.
* On measured steady eager/replay rounds with a warm L2, intermittent
  **whole-pair** trials can try a rarely chosen width with either supplier.
  The counter is tied to the measured regime, not the output request. Each
  regime allows at most one trial per 16 continuing committed rounds during
  calibration, and one per 64 for maintenance when no arm is in active
  calibration. For each width, comparison evidence is stratified by
  expected emitted tokens, in bands no wider than one eighth of that
  width. **Only designated control baseline/source rounds** enter the
  comparative estimates. In particular, ordinary wide baseline selections
  often come from easy text; comparing them against forced source trials
  with hard text would systematically bias milliseconds per emitted token.
  Ordinary baseline/source timings update independent live width prices,
  and can disprove outdated evidence, but cannot prove a policy wins.
  The cursor gathers a bounded cohort of up to eight offers in a recurring
  matching confidence stratum, then rotates even if no usable timings
  arrived. It can defer a due trial until the target confidence reappears
  for at most 64 eligible global rounds, without spending an imaginary
  probe. Every second cohort offer excludes numeric perturbation.
  The controlled baseline and source remain fresh in 256 matching
  opportunities (not unrelated positions); a stratum absent for over 256
  global eligible rounds is forgotten. The currently selected profitable
  pair gets a clean control renewal of its older arm at age 192, charged
  against the same probe budget without resetting the cursor. Ordinary
  timing noise is not a change point. The shift detector uses non-overlapping
  eight-observation blocks of log wall time and log ms per output, a bounded
  same-stratum reference distribution and its estimated sampling error.
  Both measures must shift substantially in the same direction for two
  independent blocks before comparative evidence is invalidated. Live
  prices still update on every measured round. This is a conservative
  change indicator, not a significance claim for GPU throughput. This stratification controls the acceptance mix; it
  does not make different requests a counterfactual execution of the same
  token routes.
  Numeric fit exploration also remains active: each actual width and supplier
  regime has a persistent, rotating one-layer neighboring split probe per
  eight eligible committed windows, including alternate rare width/pair
  cohort offers; reserved clean offers do not consume the local cadence.
  A round with this local calibration is not a steady pair timing. If the
  planned CPU count is zero, two independent positive probes with CPU
  service time less than half of both fitted predictions invalidate only
  those stale CPU regressions. Real cold-start assignments then retrain
  them; the copy fits and expert cache survive. An ordinary positive
  observation or non-endpoint numeric probe discards the surprise counter.
  `HY4_DFLY_PAIR_CPU_REFRESH` logs a CPU-only model reset.
* The challenger must differ on at least one layer and beat the same-width
  baseline on both whole-round milliseconds and actual ms per emitted token.
  It needs at least four recent samples on each side, a 3% margin, and
  comparable calibrated draft confidence within the same stratum. Only a
  measured controlled loss that exceeds both the performance margin and
  estimated timing spread can trigger an increasing slow-candidate
  cooldown; a single slow observation must not destroy the comparison.
  The live cost guard can prefer baseline immediately whenever its current
  price is better.
  Coinciding assignments are not loss evidence. The actual legal chooser
  reports whether any layer had a positive CPU/RAM alternative. A window
  with no such option (for example all requested experts are already on GPU)
  measures the selected policy's live cost, but does not enter either
  comparative arm. A persistent all-local phase prices the common outcome
  and backs off pointless controls without clearing qualified distinct
  evidence; any measured real opportunity ends that idle cooldown.
  With a feasible alternative, all clean controlled outcomes (including
  coincident assignments) enter the actual matched policy price. A source
  must win on this aggregate, have at least four control samples per arm,
  and have observed an actually different assignment among its recent 32
  source controls; four different assignments are not required. Control
  pricing uses bounded exponentially weighted statistics, not just the
  favorable differing subset. Natural same-split executions price the actual
  source without selectively feeding the baseline only common positions.
  A rolling 32-outcome history of feasible source executions with no actual
  difference, enough common timing samples, and no currently demonstrated
  comparative gain permits a measured common-price update and bounded
  cooldown. An occasional run of equivalent assignments alone never
  invalidates a current matched win. Live source pricing uses up to 256
  effective measurements in a recurring context; the comparative freshness
  limit still applies independently. A fresh complete measured control
  cohort with an actual different assignment can replace a statistically
  incompatible older live estimate. The strongest measured near-incumbent
  challenger receives a bounded refresh even if fluctuations in live
  price temporarily displace it; this spends the existing control budget.
  The width decision uses measured pair wall times and current estimated
  accepted tokens. A failed, cancelled, terminal, diagnostic, shortened,
  graph-warmup/capture/retry or incompatible round cannot train the pair.
  A source-fit choice falls back to baseline if actual execution isn't the
  same steady graph/eager class with warm L2. Measurements are process-local;
  no fitted state is loaded from disk. DFly's wider proposal cap uses real
  comparable baseline width trials even when selected as probes, so a
  successful four-row verification does not indefinitely prevent evaluating
  five through eight rows. Unqualified distinct challenger trials and
  numeric layer calibration cannot trigger a wider proposal cap.
* For a conservative A/B, `STRATA_HY4_FLASH_DFLY_JOINT_SPLIT=0` keeps the
  count-based baseline only in the joint path (width and baseline-only width
  probes remain adaptive). The independent flags still disable their
  experiments. `HY4_PERF_DFLY_WIDTH` adds actual baseline/source, changed
  split, actual legal opportunity and probe counts; `STRATA_HY4_FLASH_DFLY_LOG=1` also emits
  `HY4_DFLY_PAIR` with the confidence bin, controlled ms per emitted token,
  separately measured live prices, confirmed shift counts, requested vs
  actual arm, wall time and emitted count. Per-arm averages are not counterfactual comparisons of
  the same tokens.

The host regression drives the real gate and supplier selectors with a cost
that depends on their chosen CPU rows and PCIe transfers. It checks both the
PCIe bottleneck and a rarely selected width with a genuinely beneficial
alternate split, including short requests. Further cases update both real
numeric fits through a CPU service-time change, recover from collapsing
source assignments, and exercise the real cap filter through the configured
maximum K=7. With all sixteen arms competing in a high-confidence stratum
and numerical probes active, a previously rare but profitable W4 supplier
must acquire fresh evidence and stay useful, including after widening and
a workload change. Additional mixed-confidence cases (randomized 12/25/50%
easy positions, all easy, and exact alternating easy/hard positions) require
sustained exploitation of the genuinely faster pair on easy positions,
compatible narrow choices on hard ones, and bounded progress when an
old confidence stratum disappears. Intermittent L2-hit and feasible
same-split coincidences (1/5/10%), plus a long genuinely all-local phase
followed by real allocation opportunities, check that transient equality
does not destroy a profitable policy and idle controls recover. Real
feasible split mixtures with 50% and 75% equality (including a periodic
75% pattern) must still improve the aggregate simulated output cost, including
the probes; 90%/100% equality without an advantage over the best baseline
width, a physically slower mixture, and a distinct-but-equal-price synthetic
control must not promote the challenger.
The stationary-noise cases multiply the
real selected CPU/PCIe service costs by common per-position factors (1.7x,
3x and heavy-tailed draws). A common persistent time-scale change must not
destroy the relative winner, and a real CPU/PCIe crossover must stop selecting
the formerly faster source fit. These are not predictions of GPU throughput. No improvement over the best measured configuration (Graph Safe
alone on 342adfe) is claimed without comparable native measurements.

Sparse prefill remains opt-in and is not recommended as a speed optimization.
In the RTX 4090 experiment at commit 342adfe3, it did not reproduce any of
the nine control outputs (7,944 vs 6,846 total generated tokens); warm prefill
was 149.2 vs 527.7 tokens/s. This does not by itself prove an arithmetic error,
but exact output parity is unverified. It is not part of the five-flag combo.
