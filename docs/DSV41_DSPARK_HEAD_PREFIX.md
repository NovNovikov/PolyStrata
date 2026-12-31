# Optional DeepSeek V4.1 draft head prefix (PolyStrata)

`DS4_DSPARK_HEAD_PREFIX=1` skips unused output positions when the DSpark draft
limit is smaller than the model's draft window. It is **off by default**.
For example, set it in the same Windows batch file before the server starts:

```bat
set "DS4_DSPARK_HEAD_PREFIX=1"
```

For a Python server run config this can also go in its existing `env` object.

Use the regular DSpark options (e.g. `--dspark on --dspark-block 3`). The existing
`DS4_DSPARK_MAX` override still takes priority over `--dspark-block`. The flag
does not enable DSpark or override its automatic memory policy.

It applies to serial generation on one pre-Blackwell NVIDIA CUDA GPU with a
Q5_K, Q6_K, Q8_0, or BF16 output head. It is a no-op on other backends or head
formats, in the parallel scheduler, with a full-width or unlimited draft
limit, and with DSpark off or `DS4_DSPARK_DUMP` set. A compatible engine
reports the output width at startup. The draft model's embeddings, attention
window, layers and KV state stay full width. Only the unused output-head rows,
their Markov steps, sampling and confidence are omitted. The target verifier,
seed/counter, confidence cut and checkpoint format are not changed. The semantic checkpoint
lookup identity already includes DS4 environment settings: turning this
option on or off uses a different identity; absent and disabled/invalid values share the off identity. No existing checkpoints are
erased by the switch.

Timing-based DSpark backoff is unchanged. On the tight-VRAM profile (up to
17 GiB usable VRAM after reserve), faster rounds can change when the engine
drafts or falls back to plain decoding. This can change sampled sequences at a
fixed seed without changing the verifier's target distribution. A 24 GB card
with a normal reserve is outside this profile.

For an A/B, use the same model, draft limit, input and sampling settings.
Require the `DSpark head prefix: K of T output rows` startup line on the
enabled arm and positive `timings.draft_n` on both arms (or positive offered
drafts in the native log). With no actual drafts, this comparison does not
test the optimization.

The head keeps the full launch's per-row arithmetic and dispatch width for
its retained rows. Native CUDA tests check the retained logits, greedy and
sampled proposals, confidence, and sampled distributions against full-width
output. No VRAM savings or generation speedup is implied: the full window's
scratch is still allocated and the wall-time effect must be measured.
