# MiMo-V2.6-Flash (`strata-poly`)

`strata-poly`, PolyStrata's multi-architecture GGUF engine, runs Xiaomi's MiMo-V2.6-Flash (GGUF architecture
`mimo2`) for text: prefill and generation read the original GGUF in place, with no requantizing. The tested file is
`MiMo-V2.6-Flash-MOPD-Q2_K` from ggml-org: 48 layers, 256 routed experts per MoE layer with 8 active per token,
Q2_K gates and ups and MXFP4 downs, 117.7 GB in two files (the first holds the metadata and the tokenizer, the
second every tensor). Vision and audio are not run. The model's MTP head ships as a small separate file
(`mtp-MiMo-V2.6-Flash-MOPD-Q4_0.gguf`, 1.2 GB) and runs as the draft block's guesser through `--draft-model`.
A target GGUF with several embedded NextN layers remains target-only unless a matching separate
`--draft-model` is supplied; the engine warns instead of silently ignoring those layers. The MTP
join takes the target's residual before the LM head's output norm. The head still sees its normalized
input. Checkpoints made by builds that saved the normalized draft row must not be used by the new
draft path.


## What the architecture needs

- **Attention whose two sides differ.** Every layer reads one fused projection: 64 query heads of 192 key values
  over 4 (global layers) or 8 (window layers) key heads, whose keys are 192 values but values 128. Queries, keys
  and values leave turned by the position (NeoX rotary over 64 of the 192 values, base 1e7 on global layers and
  1e4 on window ones) and with no per-head norm. `kernels::attend()` indexes both caches with one dimension and
  `head_norm_rope()` always norms, so MiMo gets its own kernels, `mimo2_rope_split` and `mimo2_attend`, which keep
  the key and value widths apart and pass the values through unnormed.
- **39 of the 48 layers attend a window of 128 tokens** from a ring and add a learned sink logit a head to their
  softmax: the sink takes weight from the rows and weighs no value. The global layers (0, 5, 11, 17, 23, 29, 35,
  41, 47) attend every token so far.
- **The attention's output joins the residual times the GGUF's `attention.value_scale`** (0.707), which the engine
  applies after the output projection.
- **Routing is a sigmoid plus a selection bias, and the weights are the bare sigmoids made to sum to one**:
  pick the 8 largest of `sigmoid(logit) + bias`, weigh by `sigmoid / their sum`. No shared expert; the first
  layer's FFN is dense (16384 wide) and read where the expert tensors are absent.

## Running it

Start the server with the run config: `python serve/server.py --config strata-mimo-mopd-q2k.json`. The config's
engine args: `--no-disk --no-disk-expert-exchange --no-disk-exchange-cache --compact-scratch --coalesce-expert-dma
--rows-vram --max-context 131072 --read-chunk 32768 --prompt-batch 4096 --stage-mib 2048 --expert-swaps 64
--decode-attn-warps auto --window 2`, plus `--model` and `--draft-model` pointing at the two files. The weights go
to locked RAM and fixed VRAM and the model files close: the dense part and the attention fit in 24 GB of VRAM,
the 108 GB of routed experts live in system RAM and the card's expert cache keeps the busy ones, as on every
`--no-disk` model. The tokenizer pack is `PolyStrata-data/packs/mimo-mopd-q2k/tokenizer` (written by
`tools/strata_tokenizer.py` from shard 1; its pre-tokenizer is `qwen2`). Tool calls are the template's XML form
(`<tool_call><function=name><parameter=p>value`), which the server's `function` call format parses.

Mid-conversation system instructions keep their native MiMo system turns, including consecutive ones. The server
recognizes the exact MiMo template by its text, not the model name. For the bundled Qwen template it keeps
consecutive leading text-only system messages and maps later ones to user in place. For other templates it checks the
request's role sequence, tools and rendering mode: it tries an in-place user fallback if a system turn is
refused, missing or out of order. Such probes are bounded, not a proof of arbitrary custom Jinja behavior.
This does not move instructions to the start of the conversation. After upgrading, old cached
tokens can still match up to the first changed role, but the suffix rendered with the old user role must be
prefilled again. Assistant checkpoint locations are still verified against the actual prompt tokens.

## Optional DFlash sidecar (CUDA)

MiMo's native DFlash path uses the separate [ggml-org MOPD DFlash GGUF](https://huggingface.co/ggml-org/MiMo-V2.6-Flash-MOPD-GGUF),
not the smaller `mtp-…` file. In the existing MiMo server JSON, **replace** `"--draft-model", "…"` and its
`"--window", "2"` with `"--mimo-dflash", "D:/Models/dflash-MiMo-V2.6-Flash-MOPD-Q8_0.gguf", "--window", "8"`.
Use the actual downloaded filename. Start via the same `python serve/server.py --config …` command. The worker
reports `MiMo DFlash` at load and the server monitor labels it DFlash. Omit the option for exactly the previous
MTP/no-draft selection. An explicit `--window 2..8` caps verified rows (including the anchor); the drafter still
computes its trained eight-row noncausal block. `--window 0` selects eight, the native DFlash default. Drafts are
only guesses; normal target sampling, EOS and acceptance policy still decide the answer. Switching from an
ordinary verify width can change target kernel round-off and therefore ties. There is no speed claim without
measuring your model, flags and context; compare DFlash to MTP and draft off using the same workload.

This path accepts the official 65-tensor Q8_0 or BF16 sidecar with the MiMo-V2.6-Flash tokenizer, five feature
layers and trained mask row. Q8_0 is the first choice on a 24 GiB GPU: it adds roughly 2.1 GiB of fixed device
weights plus bounded scratch and a 20 MiB device KV tail, and ~633 MiB of resident host embeddings with
`--no-disk`. BF16 adds roughly 3.9 GiB of device weights plus larger conversion scratch, and ~1.16 GiB of host
embeddings. Alternatively use the [kernelpool compact Q8_0 sidecar](https://huggingface.co/kernelpool/MiMo-V2.6-Flash-MOPD-MXFP4-GGUF)
(`MiMo-V2.6-Flash-MOPD-DFlash-Q8_0.gguf`). It has 64 tensors, a separate F32 learned mask, no private
embedding or output matrix. The engine reuses the already-loaded target tables directly without another RAM
or VRAM allocation for them. The compact layout requires separate target embedding and output tensors in
Q8_0/BF16/F32 with the exact canonical MOPD token ID list (validated in full by SHA-256); the official
Q2_K and Q2_K_S target descriptors meet these requirements. For the compact Q8_0 file this avoids about
633 MiB of duplicate GPU output weights and 633 MiB of duplicate token-table RAM versus full Q8_0, and
uses about 1.45 GiB of fixed drafter weights plus the same scratch and KV tail. The separately quantized
weights and mask may produce different proposals; equal speed or acceptance is not established.
Changing the sidecar (including switching private/shared layouts) invalidates its old checkpoints by file
identity; the prior full sidecar path is unchanged.
Some configurations will no longer fit, or leave fewer routed experts in VRAM. This code keeps the
existing resident expert exchange and row loan paths; the drafter's fixed allocation is accounted for before
the expert cache. The staging planner keeps only the last 1024 rows for each required mark and actual prefill
end. If bounded host staging is unavailable, the target reads prompt batches sequentially and still emits the
same logical marks. In either mode, DFlash retains only committed positions: speculative K/V may not replace
the committed tail and rejected rows do not survive into the next proposal or checkpoint.

DFlash requires CUDA, one GPU, serial engine requests, `--prompt-batch` and `--read-chunk` greater than one
(defaults are valid). Regular CUDA graphs and `--no-graphs` are accepted; MiMo target KV remains FP16,
independent of the drafter weights' quantization. `--compact-graphs`,
`--batch`/parallel slots, layer splits, `--tail-skip`, `--skip-weight`, or simultaneous MTP are rejected. DFlash
does not add vision/audio support or adapter support to this engine. Models with custom DFlash layouts, including
Qwen DFlash and DSpark, are not interchangeable. The architecture follows Xiaomi's MOPD sidecar config and
[llama.cpp PR 29650](https://github.com/ggml-org/llama.cpp/pull/29650); Talus is a separate HIP implementation.

Both checkpoint policies below, manual SAVE/RESTORE and parking include a chronological, zero-padded draft
KV tail (20 MiB additional native state per saved mark before file packing). Disk and RAM budgets still apply.
They use a separate state identity from plain/MTP and from a different target/drafter revision. Switching modes
requires rebuilding the prompt cache once; old plain/MTP checkpoints remain available to their original mode.
Deliberate target placement switches such as `--no-gpu-experts`, CPU share, staging, exchange or requested
reserve also start a separate DFlash cache scope. This is not a guarantee of bitwise equality under the same
policy: learned expert heat and effective free VRAM can evolve, changing CPU/GPU rounding between runs.
Prefer separate `--session-dir` paths for the two configurations so parking labels cannot compete for quota.
The server and `strata-poly --mimo-dflash-preflight` validate sidecar descriptors and effective flags before a
switch can retire the active worker. This preflight does not allocate VRAM or test whether the model fits.
The opt-in `tools/test_mimo_dflash_hardware.py --config … --dflash … --output … --mode semantic` smoke test
uses the actual worker and HTTP endpoints with isolated logs and files, checks native greedy token IDs against
no-draft, requires observed accepts and rejects, then tests live edit, wrong-mode rejection, restart/RESTORE,
and one-shot. Repeat with `--mode prompt-end` for that policy. Run on the GPU with the real local models;
the host suite and SM89 build cannot establish numerical parity, throughput, VRAM or Windows graph replay.

## Conversation checkpoints

A matching server and `strata-poly` keep the end of the initial system/developer block, the
end of the latest historical assistant turn, and the end of each fifth such turn as a stable
milestone. The preceding milestone overlaps for three turns: turns 10–12 retain E5 and E10,
turn 13 drops E5; E10 stays through turns 15–17. At turn 10, E10 is also the latest, so it
occupies one slot, not two. Leading instructions are one block; a system inserted later is
not a new root. A position is used only if its rendered tokens are an exact prefix of this
request. Invisible empty assistant messages do not advance the count.

The full overlap needs `--prompt-cache 5` or more (default 6): up to four semantic positions
plus the mandatory pre-last-prompt-token state for logits. Explicitly smaller caps are never
raised: the prompt-end slot is reserved first, then latest, root, current milestone and previous
milestone, in that order. At cap 4 the old milestone gives way when all four would be distinct;
at 0 the prompt cache remains off. A manual SAVE can additionally capture the live sequence end.
Automatic saves and parks for a completed milestone prompt stop at that real prompt-end
checkpoint; they do not manufacture a checkpoint for the generated suffix. A one-shot
(`strata_checkpoint: false`) can retain matching history marks for the next regular request
without creating missing ones or re-reading the prefix. Its deferred server autosave contains
the prompt-end only. When two files match, the server prefers the prefix actually reachable
with this request's required marks, not just the longest token hash. This does not truncate
the live engine or a manual SAVE. The automatic index lists the positions actually written.
Cap negotiation does not change RAM floors or either disk quota. Legacy binaries retain their
old checkpoint policy. Existing files remain readable. On migration or an edited prefix, an
absent required checkpoint must be rebuilt starting from a real earlier state, sometimes from
zero; a matching prefix in a different conversation is not a guarantee of an available state.

### Optional: freeze prompt ends, save the generated end

Set **`"checkpoint_mode": "prompt-end"`** at the top level of the server config (for
example `strata-mimo-mopd-q2k.json`, **not** inside engine `args`) and restart the
launcher. Or pass `--checkpoint-mode prompt-end` to `serve/server.py`. Rebuild
`strata-poly` as well as updating the server. This mode needs the matching solo Poly
engine; an old binary or batch engine does not silently substitute a different policy.
Omit the setting or use `semantic` to get the default policy above.

There is **no latest-assistant (L) checkpoint** in this mode. S remains the verified
initial instruction block. P is the state immediately before the final native prompt
token (the engine reads that token for logits). E is the live end **after decode**, at
the number of tokens the engine actually committed; an emitted but uncommitted last
token is not part of E. With `--slot-save-auto`, server files index and save E as well
as P. Automatic engine parks keep E too, independently of server autosave. Reuse
requires matching tokens, including the rendered generation header; a difference inside an
answer can make P useful when E no longer matches. On image requests the updated
engine compares the embedded rows too before replacing a better live state.

| Historical assistant count in this request | Frozen P retained, apart from current P |
| --- | --- |
| 5 | P5 is both the current P and F1 |
| 6–9 | F1 |
| 10 | F1; P10 becomes F2 |
| 11–12 | F2 and F1 |
| 13–14 | F2 |

Repeating the same assistant count does not move an existing F if its token prefix still matches.
F is an **actual earlier P**, not a re-render of an historical assistant. If turn 5 was
skipped, no F1 is manufactured. A changed history or image discards incompatible hints;
a missing hint never forces prefill or a shorter restore. A bounded journal
(`.poly-prompt-ends-v1.json` in the engine's session directory, otherwise in the enabled
server autosave directory) remembers up to 512 observed ordinal/prefix identities, not
prompts or KV. Without disk caching it stays in RAM. Deleting the journal loses labels,
not sessions. Old manual saves remain readable. The server keeps this automatic index
separate by mode, template, model shard file identities at load, KV format and expert
routing settings. Use a separate **engine parking directory** for each model and incompatible
configuration as usual: engine-managed parks are separate from this server index.

`--prompt-cache 4` suffices for S, both overlapping Fs and P. With a smaller limit P
comes first, then S, the current F and the previous F; P coinciding with F uses one
slot. E is the one additional state already allowed for a full SAVE. At 0 automatic
checkpoint creation stays off. Existing autosave minimum sizes, idle/one-shot rules,
memory admission and disk limits still apply. Full files can be larger than in the
default mode and capturing a distinct E takes an additional native state copy. If the
cache RAM floor or allocation refuses that copy, P stays usable and the automatic
full file is skipped; a later explicit SAVE can try again. A new full auto file
whose packed size plus index exceeds the entire server store cap is discarded
without evicting older usable files. Staging still needs free disk space.

## What was checked before the first run

`poly_mimo2_attn_test` compares both new kernels against a separate scalar double reference: the split and the
turn at several positions, causal edges at the window's 127/128/129, the model's window of 128, the ring's wrap,
GQA for 16 and 8 queries per key head, sinks in and out, and the position held on the card for recorded launches.
All 30 cases pass on an RTX 4090. `poly_route_test` checks the card's routing against the hosts' for gate 1 with
256 experts and 8 chosen: 0 picks differ, weights within 2.9e-07. `poly_mxfp4_test`: 0 failures. The GGUF's
geometry reads through `serve/models.py` as `mimo2 / Q2_K / available`.

## Decode, measured on 4090 + 128 GB (2026-11-08)

Protocol: one 50 000-token prompt read, 1024 tokens generated at temperature=0 with the draft block on; the same
protocol measured DeepSeek V4 Flash at 19.4-21.3 tokens/s on this machine. The run-to-run drift of the same config
across sessions is about +-9%, so every number below compares phases measured back to back in one session.
Decode went from 9.30 to about 19.5 tokens/s in one day:

- **Decode-attention warps** (`--decode-attn-warps auto`): +90%. The global attend at 50 K read at ~37 GB/s
  useful because each warp walks its keys through a serial online-softmax chain; spreading keys across up to 32
  warps per block raises what the card does usefully to ~70 GB/s.
- **Split-K for single-row calls** (`auto`): rows-1 attends x1.76 (1998 to 1136 us a global layer at 50 K);
  measured no gain at 2-4 rows, so the auto rule applies it to rows 1 only.
- **Draft depth `--window 2`**: +20% (16.27 to 19.53 tokens/s at 50 K, +22% at short context). The shipped nextn
  head accepts 99.4% of first guesses (510/513) and almost nothing deeper - a 4-guess block accepted 0.91 tokens
  a verify and re-read the rejected rows' experts, about 1.9 expert-read rows a token where 1.0 of two-token
  forwards needs 1.0. One guess per forward stops paying for rejects. The answer's token ids were identical
  1024/1024 with and without the deep block: the draft only proposes and the verify enforces the greedy answer,
  so the flag cannot change the text.
- **The hot-expert exchange cache** (2026-11-06, already live on every `--no-disk` model): +7%.

The wall that remains is two pieces, both with a proven nature, and four levers died measuring at them:

- **~32 ms a token of CPU experts** streaming Q2_K from locked RAM at 62-70 GB/s, the machine's DDR5 roofline:
  ~230 picks x 9.50 MiB a token at the 50 K hit rate. Rejected by measurement: rotating hot experts into VRAM
  through the disk-exchange path (the hit rate rose 39% to 47% and CPU time fell 2.5 ms, but the exchange's stream
  fence cost more, net -0.9%, and short contexts lost 15%); leaving low-weight experts out at 3% (`--skip-weight`,
  -7.3 points of draft acceptance for no speed); any deeper draft block, per above.
- **~14 ms a token of attention at 50 K**, the softmax-chain ceiling itself: four launch shapes (warps, split-K,
  compiled batches, one fetch grouped over the 16 GQA rows) were measured and the useful bytes already equal what
  goes through the card. The prefill's tensor-core path reads 16 rows in the same ~28 ms a verify forward spends
  on 2, so it needs acceptance depth the draft does not have, not another launch shape.
- **The queue's wait is the attention, not the router**: a GPU-phase probe (events inside the captured graph)
  puts the router GEMV and the score copies at 0.017 ms a layer, 0.18 ms a token, 0.3% of the wall - which
  measures device-side top-k dead.

## Open

- Expert-level output parity against llama.cpp on long generated text: the kernel, routing and mxfp4 tests are
  green and agents use the model daily, but nobody has diffed a long generation against llama.cpp token-for-token.
- A deeper draft needs a drafter whose acceptance survives position 2; the shipped nextn head's does not
  (measured above). The optional DFlash sidecar addresses this, but its hardware speed is not yet measured.

### Disk budget for parked conversations

The engine's `--session-dir` is separate from the server's manual SAVE/RESTORE and
`kv-cache/auto` files. `--session-max-mib` (default 16384, 0 for no cap) budgets
the total bytes of the actual files there, including parent files of a delta.
Under pressure, a new park replaces the oldest-written cache files that can
safely be removed, not whichever conversation was used least recently. The
current and incoming conversation, and the bases needed by files not being
evicted, stay. Checkpoint contents and the SAVE format are unchanged.

Opening an already-overfull directory does not delete anything. On the next
park, the engine can rotate old files whose original automatic filenames match
their session header. Manually named, incompatible, or damaged files are not
deleted to make room. They still count toward the budget. The engine reports a
skipped park if it cannot safely reclaim enough bytes or cannot stage the new
packed file while keeping `--session-min-free-mib` free. A skipped park does not
prevent the next request from running. Do not remove isolated files by hand:
another file might depend on their rows. Use a separate directory for each
running engine and for manually saved sessions.

The budget applies after a successful rotation. It is not a peak space limit:
the new file has to be staged, flushed and published before any old cache file
can be retired. If the disk itself has only the configured reserve left, parking
cannot safely stage a replacement, even if the cache contains evictable files.
If the first deletion fails, the engine tries to roll back the new file.
If a later deletion fails, it keeps the new file, reports the overage and
remeasures the directory on the next park. A second engine cannot use the same
parking directory concurrently. Inside the parking directory the `park-v1-`
namespace, legacy token-hash parking names and the writer lock are reserved.

### RESTORE memory (strata-poly)

Manual and automatic RESTORE first prepare a replacement for the **live** slot.
A memory refusal neither empties the engine's parked slots nor drops their
session paths. The current conversation and other cached prefixes are still
candidates for the next GEN. The server keeps an auto-save after a memory
refusal or a reported I/O failure, even if the diagnostic wording changes.

GEN skips an unreadable parked candidate for that request only. It can reuse
another matching prefix immediately and retry the original on the next GEN,
subject to the usual cache capacity and disk rotation. A live conversation
that continued from a parked file keeps its new checkpoints; SAVE uses the live
states instead of reloading the older ones from disk.

GEN selects the needed prefix **before** loading parked states. It prioritizes
the resume point and requested anchors, not every historical state in a long
chain. Other positions stay indexed on disk. A shorter context can still
reuse a fitting branch of a larger ancestor. Under memory pressure a resume
point that is neither an anchor nor the prompt-end checkpoint can be used
just for the device transfer and then released. Required anchors and the
prompt-end state need physical room, not additional parking headroom.
Optional warm history still observes the floor. For three distinct earlier
semantic anchors plus the prompt-end checkpoint, use at least
`--prompt-cache 4`; a smaller limit can prevent SAVE and is not silently
increased.

The RAM checks are independent:

- The new buffers, including the temporary ones, have to fit in available
  host memory while the old conversation is still live. The sample respects
  host, cgroup and configured memory limits. Unknown availability refuses.
- A stand-alone RESTORE replaces the **one active conversation**. Its IDs
  and checkpoints can use available RAM even below
  `--conversation-cache-min-free-mib`. This includes a first load and files
  saved with a different prompt-cache setting. Repeating RESTORE does not
  add a parked slot per load.
- The floor protects **optional cache growth**. Without `--session-dir`,
  RESTORE can normally keep a second copy of the active device rows for RAM
  parking. If the copy would not fit or its net growth would cross the floor,
  RESTORE streams the rows instead. SAVE can also stream them. A later RAM
  park checks headroom even if all the rows already have host copies.
  Planned LRU victims can offset lasting growth with their private heap
  storage, never the incoming physical peak. A refused park evicts nothing.
  Disk parking and its separate disk budget are unchanged.

RESTORE logs bytes, not rounded MiB. `resident` counts retained token IDs,
checkpoint bytes, any retained row bytes and their entry/Spill objects.
`temporary` counts the record index, one packed decoding window (up to 1 MiB,
zero for raw files) and, for `row_mode=streamed`, one reusable row buffer.
`growth` reports the increase after releasing the outgoing slot's own
storage, not a second allocation or an automatic refusal. `peak` is the
sum of these **new** buffers. `file` is the disk size, not a RAM requirement.
These are requested buffers, not measured RSS or a guarantee against
concurrent activity, allocation overhead, or device/driver failures.

A malformed packed record is checked before modifying the device. A device
failure or new I/O fault after writes have started is fatal, not an ordinary
refusal: resuming from a partially overwritten KV would be incorrect.


### Disk session compatibility

MiMo's native checkpoints (manual SAVE, automatic semantic / prompt-end saves and disk parks) bind their state
to the loaded target and effective drafter GGUF revisions, every split shard, the native state ABI and effective
inference settings. A restart of the same files can reuse a saved prefix. A model or drafter replacement, a
cache-affecting option change, or a legacy checkpoint without an identity instead gives a cold read; old
files are not silently restored or deleted. This is an open-file identity (file ID, size, write/change times
and a header sample), not a whole-model checksum. Do not edit GGUFs in place while an engine is using them.
Disk saves are disabled when the input revision cannot be established or routing can skip experts according
to their current residency. In-memory checkpoints and unrelated model formats are unchanged.
