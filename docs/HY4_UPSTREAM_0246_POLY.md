# Hy4.1-Flash: upstream Strata v0.2.46, with PolyStrata cache features

The CUDA forward/prefill, resident-expert placement, DFly and new stock
three-tier executor come from Strata v0.2.46
(`d339af10f7739b49ffcf49349250d7aef39a45a3`). Previous experimental
performance flags `--resident-experts-full-ram` and
`--dfly-defer-expert-promotion` are intentionally retired, not replacements
for upstream placement. Do not retain obsolete performance tuning from the
frozen 0.2.44 branch unless you explicitly intend to experiment with it.

## Normal launch and checkpoints

Use a locally built PolyStrata binary; an upstream package has no Poly-only
flags. A configured checkpoint/control-vector profile rejects a binary
missing its required flags before loading the model.

Standard setup, explicit GGUF pack, external or mmap Engram, DFly2.1
(including the older Q8_0 alias schema) and vision remain available. Model
and pack file identities, including external Engram/token-map changes, are
checked before exact disk reuse. The chosen draft's identity is used; an
unavailable optional draft can fall back to the stock generation path.

Stock mode (no semantic directory) uses upstream's 3-tier session parking
and suffix/reply ledger. Poly's corrections check actual physical SWA tags
(including target and MTP state), preserve complete image boundaries and
validate the whole projected image digest. Stock session files now use
`STHY4PK3`; old v1/v2 text files remain readable by format, but old numerical
identity or v2 image files safely cold-miss. Exact stock projection rows
have a separate bounded sidecar store inside the session directory, with
the stock 4 GiB free-space floor; a failed/insufficient cache write never
invalidates a completed generation. The semantic mode below is the
stronger exact restart contract: it jointly publishes P/L/S/F1/F2 marks
and their required image rows.

Enable Poly semantic marks through native CLI / launcher user arguments:
```
--hy4-checkpoint-dir "D:/Strata/cache/hy4" --hy4-checkpoint-mib 32768 --hy4-checkpoint-count 32
```
or run-config JSON:
```json
{"hy4_checkpoints":{"directory":"D:/Strata/cache/hy4","max_mib":32768,"max_files":32}}
```

The HTTP handler calculates exact semantic marks on conversation boundaries.
On cold/edit requests, computation stops at missing aligned marks instead
of forcing the old one-pass prefill route; the new upstream prefill kernels
are preserved. This can add prefill invocations on a cold prompt. After a
successful prompt, the complete publication is committed; cancellation
before that boundary restores the prior disk state. Diagnostics distinguish
restore time, computed prefill and first output. Only complete exact
snapshots with checked physical state qualify for reuse.

The semantic store uses a fresh `strata-hy4-v2` namespace and cannot reuse
incompatible frozen-engine snapshots. Native `--cvec`, `--cvec-scale`, and
`--cvec-layers` are supported; the fixed vector is part of semantic numerical
identity. CVEC-only stock mode keeps live/RAM parking but disables stock disk
parking; use the semantic directory for vector-dependent disk reuse.

Semantic checkpoints currently require a single CUDA worker, full authoritative
F16/Q8/F32 KV (elastic VMM supported), no MTP, mirrored KV, expert mask or
nonzero residency-biased route prior. Unsupported profiles fail closed.
Stock MTP + image turns isolate target-only vision from paired text draft
state. Experimental SM120 planar Q8 mirror is not supported with serve
rollback. Older SM70/75 legacy indexer envelope is disabled by default for
exact serve reuse; explicit enable with cache reuse is rejected.

## Windows DFly graph fallback

The stock upstream window-graph default remains unchanged. On the old
Windows RTX 4090 implementation the real four-row DFly verification at
position 12135 once failed during graph capture (`hc_pre gated reduce`,
followed by a failed reset). That old observation is not a measurement of
the new 0.2.46 implementation. If the same capture error occurs, stop that
worker and explicitly launch with:

PowerShell:
```powershell
$env:STRATA_HY4_FLASH_WINDOW_GRAPH = "0"
```
or put `"STRATA_HY4_FLASH_WINDOW_GRAPH":"0"` in the run configuration's
explicit user environment. This only disables the verification-window graph;
it does not disable DFly, change expert pool placement, or replace upstream's
whole-token graph defaults. The old bounded retry/pool optimization was not
ported; a failed forward pass is not treated as a successful checkpoint.
A checkpoint committed from a previously successful complete prompt is
still valid even if later generation fails. Actual throughput/driver behavior
must be checked on the target GPU rather than inferred from compilation.

Windows direct resident GGUF reads continue to use true positioned ReadFile,
not memcpy from expert mmap pages. Engram remains independently selectable
by upstream's mmap/async model policy.
