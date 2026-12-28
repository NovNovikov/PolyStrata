# Qwen4 LoRA semantic checkpoints

This ports the Qwen219 checkpoints through `a44058962` to the Qwen4 LoRA
engine based on `83e673463`. It is for the PolyStrata Python server used by
the Qwen launcher (tested against `928a08035`, `serve/server.py`), not a
replacement launcher or an alternative model backend.

* Use the server's standard **semantic** checkpoint mode, a single non-batched
  engine without layer split or peer device, and **`--prompt-cache 6` or
  larger** for the full S / F1 / F2 / L set. These are computed by the server
  from the rendered prompt, not inferred a second time by the GPU engine.
  INFO lists positions in tokens, not message indices. The reported capability
  is at most five slots: four historical marks plus prompt end. A separate
  physical slot is reserved for an independent explicit pin. With a smaller
  cache, the server applies its priority order to the negotiated capacity.
  An unsupported setup advertises zero, so it does not fall back to
  saving generated ends automatically. Manual SAVE keeps its normal
  availability; a truly old binary without the capability still has its
  original server fallback.
* `GEN ... checkpoints=... milestone=1` materializes the required matching
  states. A deep cache hit is retained if all earlier required points exist;
  otherwise resume before the first missing point. A one-shot
  `ckpt=0 retain=... milestone=1` only carries forward already-matching
  points and captures the new prompt end. It does not become an ordinary
  parkable turn.
* `AUTOSAVE <path>` writes a **prompt-only** image from the recurrent
  checkpoint after all but the last input token. It crops KV to the same
  depth; it never relabels the post-generation state. A missing required
  state refuses the automatic save. `SAVE <path>` still saves the
  actual consumed session, including a safe partial prefill, with the
  checkpoints that exist and can fit under the memory limit.
  The last INFO mark and SAVED depth are the depth actually
  written. Optional streaming and default manual SAVE remain available;
  AUTOSAVE uses bounded streaming whichever manual mode is configured.
* Previous disk files remain readable. Pin metadata is an optional trailer
  only when a pin is written; an older binary is not claimed to read files
  carrying the new trailer. RESTORE clears the outgoing request's semantic
  policy, not the incoming file's explicit pin. LoRA enablement, Loop key,
  control-vector setting and image identity continue to guard reuse.
* This does **not** advertise MiMo's native-vs-file comparison
  (`poly_auto_v1`) or its special full-SAVE-end / observed-F policy
  (`poly_prompt_end_v1`). The latter is a different server mode, not the
  prompt-end state present in every semantic AUTOSAVE. Legacy server
  commands remain supported.

## Checks

Run the CPU targets `conv_cache_test`, `conversation_file_test`,
`session_save_reclaim_test` and the normal LoRA / Loop tests. The Python
protocol test requires the separate Poly server checkout, Jinja2 and regex:

    POLY_SERVER_ROOT=/path/to/PolyStrata-main python -B terminal/serve/tests/test_poly_semantic_protocol.py

The smoke test in that file additionally accepts a JSON argv in
`POLY_QWEN_ENGINE_ARGV` for a **separate, dedicated** native engine with its
usual Qwen4 pack and LoRA arguments. Do not start a second loaded model over
an existing instance on a full GPU. It uses synthetic token IDs, temporary
session files, a prompt-only round trip and a deliberate suffix edit. The
subprocess-only protocol tests do not establish numerical GPU parity.
