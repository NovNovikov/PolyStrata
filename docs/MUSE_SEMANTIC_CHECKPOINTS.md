# Muse / Strata-Glimmer: semantic disk checkpoints

This is the CUDA, single-slot path in `strata-glimmer`, for text and
native `--mmproj` images. The usual live KV reuse stays enabled. Opt in via
the Muse run config (relative paths are relative to the engine working directory):

```json
"muse_checkpoints": {
  "directory": "D:/Strata/cache/muse",
  "max_mib": 32768,
  "max_files": 32
}
```

Or append to the existing native engine arguments:
`--muse-checkpoint-dir DIR --muse-checkpoint-mib 32768 --muse-checkpoint-count 32`.
Omit the directory or set either limit to zero to disable disk checkpoints.
Use a private SSD folder; the `strata-muse-v1` subdirectory contains model
state **and exact prompt token IDs**, not anonymous artifacts. Delete that
subdirectory after stopping the server to clear it. It is not the existing
`--kv-spill-dir` tier or the image embedding cache.

## What is saved and restored

- The HTTP chat path uses the Poly Qwen milestone policy: **L** is the end
  of the most recent completed assistant in the input, **S** is the stable
  instruction prefix, and **F1/F2** are the current and (early in a five-turn
  block) previous five-assistant milestones. It also reserves **P**, the
  current prompt except its last token. The rank under a small quota is
  P/L/S/F1/F2, with duplicate or non-exact template prefixes omitted.
- The server renders exact token boundaries; the native engine expands each
  image placeholder using the projector's actual row count, then captures
  the resulting depths **before** the reply can overwrite SWA. A checkpoint
  never splits an image's projected rows. If the last
  user message is edited after a long reply, L before that user turn is the
  best applicable milestone. A swipe can reuse P. A changed older assistant
  may fall back to F1/F2 or S. No conversation identifier is required.
- The native engine picks the longest exact disk prefix **only if longer
  than usable RAM**. Ordinary appends avoid payload reads when RAM wins and
  avoid rewriting already stored marks. If a desired older mark is no longer
  in the live ring, it is not recreated by gratuitous full replay.
- Full-history K/V rows and only the usable local-window rows are saved.
  DFlash-2's paired K/V history belongs to the same file. Each file is
  self-contained; global rows can be duplicated across different marks.
  Transfers use bounded staging rather than a second full context in RAM.
  Disk writes are synchronous at a prefill boundary, so creating new snapshots
  can increase time to first token. A temporary file may briefly use
  additional disk space before atomic publication and quota reclaim.
- A picture-bearing prefix binds the loaded mmproj, each picture's SHA-256
  over its normalized source bytes and exact F32 projector output, and its
  ordered position/extent. Different filenames with identical bytes can
  match; replacing, adding, removing or reordering pictures cannot match past
  the first changed picture. Pre-image snapshots can be shared with a text
  prompt. The model still runs the image encoder before disk lookup, but does
  not re-prefill matching image rows through the language model. This
  opt-in path does not use lossy BF16 entries in the image embedding cache;
  if the encoder's effective precision changes its output, it is a safe miss.
  A source image over 64 MiB, more than 512 MiB of projected F32 rows in
  one request, or input that cannot be prepared with exact identity falls
  back to the original streaming image path, without semantic checkpoints.
  These bounds do not limit ordinary image inference.
- A different model/drafter shard identity, build, KV format or layout never
  shares an exact snapshot. Identity is conservative: it includes the complete
  executable's content fingerprint (including incremental relinks), CUDA and
  cuBLAS versions, GPU identity, CPU SIMD, effective numerical paths and
  matrix layouts, and the environment knobs consulted by Glimmer. Changing
  automatic prefill chunk/precision or kernel settings invalidates older
  snapshots. If elastic KV growth evicts weight repacks and changes the
  running numerical layout, this process stops disk checkpoint I/O; ordinary
  live inference continues. Incomplete/corrupt files fall back to another
  validated mark or cold prefill; a rejected partial GPU transfer from a
  corrupt file cannot be treated as live state. Disk I/O is ordinary cache
  I/O, not authenticated storage for files obtained from others.
- `"cache_prompt": false` disables reuse and skips disk for that request.
  `"strata_checkpoint": false` can reuse a saved match but creates no new
  snapshot. Old binaries, paged batching, external pre-projected embeddings
  (GENI/IMG), explicit-position commands and HIP/Metal/SYCL do not use
  semantic disk I/O. Their
  normal inference stays unchanged. Manual `/slots/{id}?action=save|restore`
  is not the Muse interface and returns 501 rather than sending an unsupported
  command. Qwen and Hy4.1 paths are unchanged.

The engine advertises `INFO ... muse_checkpoints=1` only for an enabled
configuration, and `muse_vision_checkpoints=1` if it can bind the loaded
mmproj. Its log contains `semantic checkpoint saved N tokens` and
`semantic checkpoint restored N tokens`; the normal RESUME and OpenAI
`usage.prompt_tokens_details.cached_tokens` report the actual expanded
depth, including image rows. The file format and quotas are unchanged. As
with any new executable, the binary fingerprint invalidates snapshots from
the previous build; old files are reclaimed by the normal quota policy.

## Verification

- `glimmer_checkpoint_test` tests modulo ring ranges, wire framing, atomic
  store/restore, exact-prefix validation, model/format separation, two quota
  types, effective numerical identity/environment/build mismatch, cancellation,
  corrupt-tail rejection, multiline picture expansion and exact picture
  sequence/projector mismatch, without a GPU.
- `terminal/serve/test_muse_checkpoints.py` drives the real HTTP handler
  with a deterministic synthetic line backend. It verifies the actual
  requested boundaries, an edit after a >2K-token generated reply, restart,
  swipe, append, continue, branching, empty conv_id, cache-off and old engines.
  Image cases drive `image_url` through the same HTTP handler and check
  restarts, reused depths, changed ordering/content, and text↔image fallback.
- For real numeric validation test separate runs of the native executable
  with the same GGUF, precision and greedy sampling, with and without a
  paired DFlash drafter. Check cold token output against a restart/rollback
  after SWA wraps, and require a log-confirmed restore, not just matching text.
  Prefill chunk boundaries can select different existing arithmetic kernels;
  native exactness and performance must be measured on actual hardware.

The native wire/token parity gate in the same Python module is opt-in. Set
`POLY_MUSE_CHECKPOINT_NATIVE_ARGV` to a JSON array with the absolute rebuilt
`strata-glimmer` executable, absolute GGUF paths and at least 8192 context.
Do not pass live cache directories, `--serve`, `--parallel` or `--mmproj`.
Run the module once plain and once with the model's real DFlash arguments.
The gate runs one engine at a time with temporary cache and fails if a cold
or SWA-evicted edit does not restore L or changes greedy output token IDs.


For the additional vision gate, set `POLY_MUSE_VISION_CHECKPOINT_NATIVE_ARGV`
to the same kind of absolute argv **including** the matching `--mmproj`.
Do not supply image-cache arguments. The test makes two tiny PNGs, requires
an exact image-bearing restore after eviction and after process restart,
checks that a changed image uses only the preceding text checkpoint, and
compares generated token IDs with cache disabled. Repeat with and without the
actual DFlash drafter. An SM89 compile/link and synthetic passes do not verify
native Windows/RTX 4090 numeric parity.
