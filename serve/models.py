"""serve/models.py - the models this installation has, and what each one is.

A model is a run config: a strata-<name>.json that setup wrote, with the engine, its arguments and the tokenizer.
The registry lists them.  What a model is comes from its own file where it has one (a GGUF says its architecture,
its size, its context and whether it carries a draft block), and models.json in the same folder may add to that
or correct it: an object of model names, each with any of the keys of an entry.

    {"qwen3.6-35b-a3b": {"display_name": "Qwen3.6 35B-A3B", "notes": "the daily one"}}

Nothing here starts or stops an engine: that is the server's (Service.switch_model).
"""
from __future__ import annotations

import json
import os
import re
import struct
import sys
import threading
import time
import weakref
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in ("", None):
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from serve.model_artifacts import arg as _arg, draft_enabled, mimo_dflash_problem, split_paths

# what an architecture is run by, and what the registry calls it
BACKENDS = {
    "glm5-next": "glm5-next", "glm5next": "glm5-next",
    "qwen35moe": "qwen35moe",
    "clover_moe": "clover_moe",
    "gemma4": "gemma4",
    "deepseek4": "deepseek4",
    "lfm2moe": "lfm2moe",
    "flint": "flint",
    "kolibri1": "kolibri1",
    "mimo2": "mimo2",
}
# a routed expert's tensors: they stay in the file and are held in VRAM as far as it has room
EXPERT = re.compile(r"\.ffn_(gate|up|down|gate_up)_exps\.weight$")
_seen: dict = {}   # (path, file identity, size, timestamps) -> parsed header or stable negative snapshot
_file_locks = weakref.WeakValueDictionary()
_file_locks_guard = threading.Lock()
_clock = time.monotonic
LIST_RETRY_SECONDS = 2.0  # bound repeated header I/O for genuine failures discovered by model-list polling


def _file_lock(path):
    # Hold a strong reference while waiting/reading. A different file is never held behind the actual parse.
    with _file_locks_guard:
        lock = _file_locks.get(path)
        if lock is None:
            lock = threading.Lock()
            _file_locks[path] = lock
        return lock


def _file_key(path, name):
    st = path.stat()
    return (name, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _cached_header(snapshot, path, hits=None):
    if hits is not None:
        hits[path] = snapshot["_read_at"]
    if "_error" in snapshot:
        # Store only the message, not an exception traceback retaining the parser's temporary data.
        raise _MetadataError(snapshot["_error"], path)
    return snapshot


def _gguf(path: Path, *, fresh=False, hits=None, retry_before=None) -> dict:
    """A cached listing is nonblocking; serialize cache misses and explicit fresh reads of one file."""
    name = os.path.normcase(os.path.abspath(path))
    if not fresh:
        # Keep a snapshot available to ordinary routing while an explicit refresh parses a header.
        # Atomic get cannot raise a KeyError even if that refresh subsequently invalidates this key.
        cached = _seen.get(_file_key(path, name))
        if cached is not None:
            return _cached_header(cached, path, hits)
    with _file_lock(name):
        return _gguf_locked(path, name, fresh, hits, retry_before)


def _gguf_locked(path, name, fresh, hits, retry_before):
    # Recheck the file and cache after waiting: a concurrent miss/refresh may have published already.
    key = _file_key(path, name)
    cached = _seen.get(key)
    if cached is not None:
        if not fresh:
            return _cached_header(cached, path, hits)
        # A model-list retry may have waited for a concurrent refresh of this file. Reuse its new result.
        # An actual switch (retry_before=None) always rereads the selected headers.
        if retry_before is not None and cached["_read_at"] >= retry_before:
            return _cached_header(cached, path)
    try:
        out = _read_gguf(path, key)
    except (OSError, ValueError, KeyError, TypeError, struct.error) as err:
        # Cache a stable failure as a negative snapshot, replacing any former success. Otherwise
        # every request would parse a malformed but unchanged unrelated file. A changed/disappeared
        # file is not a stable failure for this key, and is retried using its new stat next time.
        try:
            stable = _file_key(path, name) == key
        except OSError:
            stable = False
        if stable:
            _seen[key] = {"_error": str(err), "_read_at": _clock()}
        else:
            _seen.pop(key, None)
        raise
    except BaseException:
        _seen.pop(key, None)
        raise
    _seen[key] = out
    return out


def _read_gguf(path, key):
    from gguf_reader import GGUFFile
    g = GGUFFile(path)
    after = path.stat()
    if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) != key[1:]:
        raise OSError(f"{path.name}: model changed during preflight")
    m = g.metadata
    arch = str(m.get("general.architecture") or "")
    dense = experts = 0
    for t in g.tensors:
        n = t.expected_bytes() or 0
        if EXPERT.search(t.name):
            experts += n
        else:
            dense += n
    # a split file's other parts hold most of the experts: the first part's sizes are then a lower bound
    parts = int(m.get("split.count") or 1)
    return {
        "backend": BACKENDS.get(arch, arch or "unknown"),
        "runnable": arch in BACKENDS,
        "display_name": m.get("general.name") or m.get("general.basename"),
        "size_label": m.get("general.size_label"),
        "context_trained": m.get(arch + ".context_length"),
        "layers": m.get(arch + ".block_count"),
        "experts": m.get(arch + ".expert_count"),
        "experts_used": m.get(arch + ".expert_used_count"),
        "mtp": bool(m.get(arch + ".nextn_predict_layers")),
        "nextn": m.get(arch + ".nextn_predict_layers") or 0,
        "split_no": m.get("split.no"),
        "split_count": m.get("split.count"),
        "draft_tensors": frozenset(t.name for t in g.tensors if ".nextn." in t.name),
        "dense_bytes": dense, "expert_bytes": experts, "parts": parts,
        "types": g.by_type(),
        "_read_at": _clock(),
    }


class _MetadataError(ValueError):
    """A validation that depends on a parsed header (and can therefore be stale)."""

    def __init__(self, message, *paths, fallback=()):
        super().__init__(message)
        self.paths = set(paths)
        self.fallback = set(fallback)


def _gguf_set(path: Path, read=_gguf):
    first = read(path)
    if first["split_no"] not in (0, None):
        raise _MetadataError(f"{path.name}: expected the first shard (split.no=0)", path)
    try:
        parts = split_paths(path, first["parts"])
    except ValueError as err:
        raise _MetadataError(str(err), path) from None
    tensors = set(first["draft_tensors"])
    for i, piece in enumerate(parts[1:], 1):
        if not piece.is_file():
            # A cached split.count may itself be stale. Retrying only the first header preserves the
            # same missing-shard diagnosis when the shard really is absent.
            raise _MetadataError(f"missing shard {i + 1} of {len(parts)} ({piece})", path)
        try:
            tail = read(piece)
        except (OSError, ValueError, KeyError, TypeError, struct.error) as err:
            # Even a genuinely bad tail may no longer belong to the model if the cached first
            # header's split.count was changed. Prefer its own refresh, then check the first header.
            raise _MetadataError(str(err), piece, fallback=(path,)) from None
        if tail["split_no"] not in (i, None) or tail["split_count"] not in (len(parts), None):
            raise _MetadataError(f"{piece.name}: split metadata does not match shard {i + 1}",
                                 piece, fallback=(path,))
        tensors.update(tail["draft_tensors"])
    return first, tensors


def _mimo_draft(g, trunk_tensors, draft_tensors):
    layers, nextn = int(g["layers"] or 0), int(g["nextn"])
    prefix = f"blk.{layers - nextn}.nextn."
    # This mirrors Engine::load_shape's choice: exactly one embedded block outranks an external
    # one. An unsupported embedding/head disables the block rather than reporting MTP enabled.
    used = trunk_tensors if nextn == 1 and prefix + "eh_proj.weight" in trunk_tensors else draft_tensors
    if draft_tensors is not None and (used is None or prefix + "eh_proj.weight" not in used):
        raise _MetadataError(f"draft GGUF lacks {prefix}eh_proj.weight")
    return bool(used is not None and prefix + "eh_proj.weight" in used and
                prefix + "embed_tokens.weight" not in used and prefix + "shared_head_head.weight" not in used)


def _params(label) -> tuple[str | None, str | None]:
    """("35B", "3B") from a size label like "35B-A3B": all the parameters, and the ones a token uses."""
    m = re.match(r"^(\d+(?:\.\d+)?[BMK])(?:-A(\d+(?:\.\d+)?[BMK]))?", str(label or ""), re.I)
    return (m.group(1), m.group(2)) if m else (None, None)


def _quant(name: str, types: dict) -> str | None:
    """The quantization a file's name states (UD-Q3_K_M, 3.0bit, ...), or else its most common tensor type."""
    m = re.search(r"((?:UD-)?I?Q\d[A-Z0-9_]*|\d(?:\.\d)?bit[\w-]*|APEX[\w-]*|BF16|F16)", name, re.I)
    if m:
        return m.group(1)
    quantized = [t for t in types if t not in ("F32", "F16", "BF16")]
    return quantized[0] if quantized else None


def _aliases(value) -> list[str]:
    """The config's other names for the model (#297: a list, or one comma-separated string); [] for anything else."""
    if isinstance(value, str):
        value = value.split(",")
    return [x.strip() for x in value if isinstance(x, str) and x.strip()] if isinstance(value, list) else []


def describe(config: Path, *, fresh=False, cfg=None, retry_after: float | None = 0.0) -> dict | None:
    """The registry's entry for a run config, or None when the file is not one.

    Lists use the file-stat cache. A refused cached header can be retried after retry_after seconds
    (None: never retry a refusal, for ordinary request routing; 0: a direct diagnostic retries immediately).
    A switch passes fresh=True and the actual normalized config before the live worker stops.
    """
    if cfg is None:
        try:
            cfg = json.loads(Path(config).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return None
    if not isinstance(cfg, dict) or not cfg.get("exe") or not isinstance(cfg.get("args"), list):
        return None
    args = [str(a) for a in cfg["args"]]
    cwd = Path(cfg.get("cwd") or ROOT)
    model = _arg(args, "--model")
    path = (cwd / model) if model and not Path(model).is_absolute() else Path(model) if model else None
    exe = Path(cfg["exe"]) if Path(cfg["exe"]).is_absolute() else cwd / cfg["exe"]
    ctx = _arg(args, "--max-context") or _arg(args, "--ctx")
    dflash_path = _arg(args, "--mimo-dflash")
    draft_path = _arg(args, "--draft-model") if draft_enabled(args) else None
    e = {
        "id": str(cfg.get("model_name") or Path(config).stem.replace("strata-", "", 1)),
        "config": str(config),
        "display_name": None, "backend": "qwen4exp", "path": str(path) if path else None,
        "quantization": None, "params_total": None, "params_active": None,
        "context": int(ctx) if ctx and str(ctx).isdigit() else None,
        "multimodal": bool(cfg.get("vision")),
        "aliases": _aliases(cfg.get("aliases")),
        "mtp": False,
        "ram_gb": None, "vram_gb": None,
        "status": "available", "problem": None,
    }
    tok = Path(cfg.get("tokenizer") or "")
    if not exe.exists():
        e["status"], e["problem"] = "unavailable", f"the engine is missing ({exe})"
    elif not (tok / "vocab.json").exists():
        e["status"], e["problem"] = "unavailable", f"the tokenizer is missing ({tok})"
    if path is not None and path.suffix == ".gguf":
        if not path.exists():
            e["status"], e["problem"] = "unavailable", f"the model file is missing ({path})"
        else:
            # A file may be rewritten in place with unchanged size and timestamps (notably on Windows).
            # If cached metadata causes a refusal, retry the cached reads once. Healthy listings still do
            # no GGUF-header I/O. A switch separately forces all reads of the selected config to be fresh.
            values, hits, reread = {}, {}, set()
            cutoff = _clock() - retry_after if retry_after is not None and retry_after > 0 else None

            def read(p):
                if p not in values:
                    values[p] = _gguf(p, fresh=fresh or p in reread, hits=hits,
                                      retry_before=cutoff if not fresh and p in reread else None)
                return values[p]

            def refresh_cached(paths):
                if retry_after is None:
                    return False
                suspect = hits.keys() & paths if paths else set(hits)
                if cutoff is not None:
                    suspect = {p for p in suspect if hits[p] < cutoff}
                if not suspect:
                    return False
                for p in suspect:
                    values.pop(p, None)   # a cached parse failure had no successful value
                    hits.pop(p)
                reread.update(suspect)
                return True

            def read_model():
                g = read(path)   # keep the detected backend even when the remaining files are absent
                e["backend"] = g["backend"]
                g, primary_tensors = _gguf_set(path, read)
                draft_tensors = None
                if draft_path and "--mimo-dflash" not in args:
                    dpath = cwd / Path(draft_path)
                    if not dpath.is_file():
                        raise FileNotFoundError(f"missing draft model ({dpath})")
                    _, draft_tensors = _gguf_set(dpath, read)
                mtp, drafting = False, None
                if "--mimo-dflash" in args:
                    problem = mimo_dflash_problem(args, cfg)
                    if problem:
                        raise ValueError(problem)
                    if g["backend"] != "mimo2":
                        raise _MetadataError("--mimo-dflash requires a MiMo-V2.6-Flash target", path)
                    sidecar = cwd / Path(dflash_path)
                    df, _ = _gguf_set(sidecar, read)
                    if df["backend"] != "dflash":
                        raise _MetadataError("--mimo-dflash expects a DFlash GGUF", sidecar)
                    drafting = "DFlash"
                elif draft_enabled(args):
                    mtp = (_mimo_draft(g, primary_tensors, draft_tensors) if g["backend"] == "mimo2"
                           else bool(draft_path or g["mtp"]))
                return g, mtp, drafting

            try:
                while True:
                    try:
                        g, mtp, drafting = read_model()
                    except _MetadataError as err:
                        # Prefer the offending tail. If that did not fix the refusal, its cached
                        # first header may instead have declared a stale split.count. A missing
                        # MTP tensor may involve any shard of the two models.
                        if not refresh_cached(err.paths) and not (err.fallback and refresh_cached(err.fallback)):
                            raise
                    else:
                        # Keep the original display fields and "no engine" diagnostic if this
                        # architecture remains unsupported, but permit a corrected same-stat header.
                        if g["runnable"] or not refresh_cached({path}):
                            break
            except (OSError, ValueError, KeyError, TypeError, struct.error) as err:
                e["status"], e["problem"] = "unavailable", f"the model file cannot be read ({err})"
            else:
                e["backend"] = g["backend"]
                e["mtp"] = mtp
                if drafting is not None:
                    e["drafting"] = drafting
                e["display_name"] = g["display_name"]
                e["params_total"], e["params_active"] = _params(g["size_label"])
                e["quantization"] = _quant(path.name, g["types"])
                if g["parts"] == 1:
                    # the file is read in place: all of it is file cache at most, and VRAM holds the dense
                    # weights whole and the experts as far as the card has room
                    e["ram_gb"] = round((g["dense_bytes"] + g["expert_bytes"]) / 1e9, 1)
                    e["vram_gb"] = {"least": round(g["dense_bytes"] / 1e9 + 1.0, 1),
                                    "all": round((g["dense_bytes"] + g["expert_bytes"]) / 1e9 + 1.0, 1)}
                if not g["runnable"]:
                    e["status"], e["problem"] = "unavailable", f"no engine here runs a '{g['backend']}' model"
    if e["status"] != "available":
        e["mtp"] = False
    # the name setup gave it, else the file's own (a file's can be a converter's leftover), else the id
    e["display_name"] = cfg.get("display_name") or e["display_name"] or e["id"]
    return e


def discover(root: Path = ROOT, *, retry_after: float | None = LIST_RETRY_SECONDS) -> list[dict]:
    """Every model of the installation, by name.  Two configs of one name: the newer file is the model."""
    root = Path(root)
    try:
        extra = json.loads((root / "models.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        extra = {}
    out: dict[str, dict] = {}
    for p in sorted(root.glob("strata-*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        e = describe(p, retry_after=retry_after)
        if e is None or e["id"] in out:
            continue
        more = extra.get(e["id"]) if isinstance(extra, dict) else None
        if isinstance(more, dict):
            e.update({k: v for k, v in more.items() if k not in ("id", "config", "status", "problem")})
        out[e["id"]] = e
    return sorted(out.values(), key=lambda e: e["id"])


def find(models: list[dict], name: str) -> dict | None:
    """A model by its name, by a config file's name, or by the one name that contains what was typed."""
    name = name.strip()
    low = name.lower()
    for e in models:
        if low in (e["id"].lower(), Path(e["config"]).name.lower(), Path(e["config"]).stem.lower()):
            return e
    close = [e for e in models if low and low in e["id"].lower()]
    return close[0] if len(close) == 1 else None


def resolve(models: list[dict], name) -> dict | None:
    """#38: the model a request's `model` names: its name, one of its aliases or its config file's name, exactly (case
    aside).  Never a part of a name, as find() takes: a client must not start a switch by a name that only looks
    like one of them."""
    if not isinstance(name, str) or not name.strip():
        return None
    low = name.strip().lower()
    for e in models:
        config = Path(e["config"])
        if low in (e["id"].lower(), config.name.lower(), config.stem.lower(), *(a.lower() for a in e.get("aliases", ()))):
            return e
    return None


def line(e: dict, current: str | None = None) -> str:
    """One line of a listing."""
    size = "-".join(x for x in (e["params_total"], "A" + e["params_active"] if e["params_active"] else None) if x)
    vram = e["vram_gb"]
    need = f"VRAM {vram['least']:g}-{vram['all']:g} GB, file {e['ram_gb']:g} GB" if vram else ""
    mark = "*" if e["id"] == current else " "
    what = ", ".join(x for x in (size, e["quantization"], e["backend"], f"context {e['context']}" if e["context"] else "",
                                 "images" if e["multimodal"] else "", e.get("drafting") or ("MTP" if e["mtp"] else ""), need) if x)
    tail = "" if e["status"] != "unavailable" else f"  [{e['problem']}]"
    return f"{mark} {e['id']:28s} {what}{tail}"


def main() -> int:
    for e in discover():
        print(line(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
