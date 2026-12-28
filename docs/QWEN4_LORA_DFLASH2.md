# Qwen4-35B LoRA with DFlash2 (CUDA)

This backport targets the existing Qwen4-35B-A3B native GGUF runtime and its
LoRA support, with explicit arguments to the engine. It does not change the
installed launcher, Python server UI, defaults, or MTP mode. Use a CUDA build
of the generic LoRA engine that includes Qwen4 and DFlash2 (not the separate
standalone Qwen4 host). The release tag exposes Qwen4 DFlash2 on
CUDA compute capability 7.5 or later; the RTX 4090 is 8.9. The initial validation
path is a single GPU and one request at a time.

## Make the draft pack

Use `config.json` and `model.safetensors` from
[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/e2d573467f835d61d460885e34eb2b0fdd52f187)
at revision `e2d573467f835d61d460885e34eb2b0fdd52f187`. With Python and NumPy:

```text
python terminal/tools/dflash2_pack.py model.safetensors config.json qwen4-35b-a3b-dflash2.q4_0.pack --q4_0
```

The upstream release's ordinary Q4_0 pack is 405,419,008 bytes
(SHA-256 `0396fbc9a0569ec33e3890408491ccb1dc7e5c2fc5e771a58763293beed21d29`).
On Windows check it using `Get-FileHash -Algorithm SHA256 <path-to-pack>`.
Do not substitute a Flash-Next DFlash2 pack: the Qwen4 target has width 2048,
vocabulary 248320, and taps 19, 23, 27, 31, 35, captured at the next block's
input. The loader checks the hidden size, vocabulary, and tap positions
before committing GPU memory to the drafter. Qwen4 and layer-split launch
require ascending taps; a legacy one-card pack with distinct out-of-order
taps retains its original channel order.

## Switch the existing Qwen4 launcher entry

Use the engine from this branch in the Qwen4 entry (item 8). Keep its model
`--pack`, `--native`, `--native-dense-gguf`, `--ple-gguf`, LoRA, context
and checkpoint options. Do not copy model locations or flags from another
Qwen entry. Replace the MTP options (including its `--spec` and
`--spec-min-p` tuning) with one explicit DFlash2 configuration:

```text
--draft dflash2 --draft-model "<absolute path to the Qwen4 draft pack>" --draft-tap block-input --draft-fallback none --spec 6
```

Set `STRATA_DF2_HEAD=native` in the engine's launching environment to use
the whole target vocabulary and avoid loading the MTP layer or supplying its
vocabulary file. The whole vocabulary may cost more per proposal than the
subset head. A PowerShell setting before launching the server is
`$env:STRATA_DF2_HEAD = 'native'`; for a batch launcher it is
`set "STRATA_DF2_HEAD=native"`. Alternatively, unset that variable and supply
`--mtp-draft-vocab "<absolute path to a matching draft_vocab.bin>"` if
using the subset head. If the launcher already uses `--prefill-head-alias`,
use the subset path or remove that flag for the whole-vocabulary draft head.
The existing `--mtp DIR` is also accepted as a
location for `DIR/draft_vocab.bin`: with `--draft-fallback none`, the MTP
layer is not loaded. Do not pass an unrelated model's vocabulary file.

If the original entry uses pipelined windows, explicitly select
`--pipeline-windows 0` for this single-GPU test. Use a different server
`slot_save_path` **and** engine `--session-dir` for DFlash2-only and MTP.
The server's auto-save index does not namespace the extra MTP KV layout,
so checkpoints from the two profiles should not share stores.

The logs should name the DFlash2 drafter and state that no MTP layer was
loaded. Qwen4 rejects `--draft auto` and `--draft-fallback mtp` before
loading a model. An explicit `--draft-fallback none` launch should fail
visibly if DFlash2 cannot start. A verify-window failure is returned to the
caller; the engine does not retry an ambiguous CUDA failure on potentially
modified KV/GDN state. For the MTP comparison or to switch back, remove
the DFlash2 flags and environment variable and restore the original MTP
options. No automatic drafter selection is needed here.

The draft pack itself is unadapted. The target verifier still uses the LoRA
weights, including the adapter's contribution to its output projection.
DFlash2 proposal acceptance can change with the adapter. Draft tap history
is not part of disk sessions; restoring a target checkpoint can mean lower
acceptance on the first rounds, not loss of the target checkpoint.

## Verify

```text
python -B -m unittest discover -s terminal/tools -p test_dflash2_q4_pack.py
```

Those tests use synthetic safetensors data. To exercise the Windows/CUDA
engine instead, run the opt-in native case in
`terminal/serve/tests/test_poly_semantic_protocol.py` with
`POLY_SERVER_ROOT` pointing to the separate Poly server checkout and
`POLY_QWEN_ENGINE_ARGV` set to the JSON array of absolute executable and
isolated Qwen4 arguments above. Keep paths absolute, omit `--serve` (the
server adds it), and don't reuse the live server's session directory. The
test sends synthetic tokens, checks four checkpoints plus the prompt end in
AUTOSAVE, RESTOREs, and checks reuse after a changed suffix.

For the drafting check, set `POLY_QWEN_DF2_BASELINE_ARGV` to the JSON array
of absolute executable and common native-model options, including a single
`--lora` path to an output-head-only GGUF adapter. Omit all draft, window,
slot and cache-directory options; the test
sets those it needs. Set `POLY_QWEN_DF2_PACK` to the absolute Qwen4 pack path.
Run `test_poly_semantic_protocol.py` with the same `POLY_SERVER_ROOT`. The
opt-in case starts two separate engine processes, one at a time, and compares
token IDs at greedy sampling with identical prompts. It tests LoRA off and
on, disables lookup drafting, verifies the active drafter from the engine
log, and requires positive proposals only in the DFlash2 process. If the
head-only baseline yields the same greedy tokens with LoRA off and on, that
fixture cannot verify the output-head path and the test fails. Set
`POLY_QWEN_DF2_TEST_IDS` to a JSON array of synthetic in-vocabulary token IDs
on which the adapter shows an effect if the default prompt does not. Both
cases use scratch directories and neither needs an existing chat or cache.
These checks do not measure throughput or predict draft acceptance on your
own prompts.
