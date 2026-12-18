"""Small provenance index for Poly prompt-end mode. No prompt text, token sequences or KV on disk.

Each record labels a *previously captured* native P, never a requested prefill point. Tokens and
image identities must still match, and GEN only keeps the hint if its chosen slot really has it.
A lost journal (or a turn skipped before first observation) costs a hint, never a rewind.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from serve.slot_save_auto import prefix_hashes


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=True, separators=(",", ":")).encode("ascii")).hexdigest()


class PromptEnds:
    limit = 512

    def __init__(self):
        self.rows = {}  # insertion order, oldest observed first
        self.path = None

    def select_store(self, directory):
        path = Path(directory) / ".poly-prompt-ends-v1.json" if directory else None
        if path == self.path:
            return
        self.rows.clear()
        self.path = path
        if path is None:
            return
        try:
            with path.open("rb") as f:
                data = f.read(128 * 1024 + 1)
            if len(data) > 128 * 1024:
                return
            rows = json.loads(data)
            if not isinstance(rows, list):
                return
            for r in rows[-self.limit:]:
                if (isinstance(r, list) and len(r) == 4 and type(r[0]) is str and len(r[0]) == 64
                        and type(r[1]) is int and r[1] > 0 and not r[1] % 5
                        and type(r[2]) is int and r[2] > 0 and type(r[3]) is str and len(r[3]) == 64):
                    self.rows[tuple(r)] = None
        except (OSError, ValueError, RecursionError):
            pass

    @staticmethod
    def model_stamp(engine):
        """Stamp the actual inputs at engine load, not when a later GEN or SAVE happens."""
        spawn = getattr(engine, "spawn", None)
        identity = getattr(engine, "model_path", "")
        if not spawn or not identity:
            return _digest(identity)
        args, cwd = spawn[1], spawn[2] or "."
        path = (Path(cwd) / identity).absolute()
        explicit = "--model" in args
        split = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", path.name)
        count = max(1, int(split[2])) if split else 1
        stamps = []
        for i in range(1, count + 1):
            f = path if i == 1 else path.with_name(f"{split[1]}-{i:05d}-of-{split[2]}.gguf")
            try:
                st = f.stat()
                stamps.append([str(f), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns])
            except OSError:
                # Can't establish cross-process compatibility for a declared model.
                if explicit:
                    return os.urandom(16).hex()
                stamps.append(str(f))
        # Same shape and weights do not imply the same KV when expert routing
        # or the KV representation changed. A checkpoint count is not such a knob.
        flags = {k: v for k, v in zip(args, args[1:]) if k in
                 ("--tail-skip", "--skip-weight", "--cache-bias", "--kv")}
        env = spawn[4] if len(spawn) > 4 and spawn[4] is not None else os.environ
        if "STRATA_ROUTE_TAIL_SKIP" in env:
            flags["--tail-skip"] = env["STRATA_ROUTE_TAIL_SKIP"]
        return _digest([stamps, sorted(flags.items())])

    @staticmethod
    def scope(model, template, engine, keys):
        identity = getattr(engine, "poly_load_stamp", None)
        if identity is None:  # protocol adapters without a native process lifecycle
            identity = PromptEnds.model_stamp(engine)
        return _digest([model, identity, template.source, keys])

    @staticmethod
    def _identity(sha, p, spans):
        return _digest([sha, [s for s in spans if s[0] < p]])

    def remember(self, scope, ordinal, ids, depth, spans):
        if not ordinal or ordinal % 5 or depth != len(ids) - 1 or depth < 1:
            return
        sha = prefix_hashes(ids, [depth])[depth]
        key = (scope, ordinal, depth, self._identity(sha, depth, spans))
        if key in self.rows:
            return
        self.rows[key] = None
        if len(self.rows) > self.limit:
            del self.rows[next(iter(self.rows))]
        if self.path is None:
            return
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=".poly-prompt-", delete=False,
                                             mode="w", encoding="ascii") as f:
                tmp = f.name
                json.dump(list(self.rows), f, separators=(",", ":"))
            os.replace(tmp, self.path)
        except OSError:
            pass  # optional, RAM provenance still works
        finally:
            if tmp and os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    def _matches(self, scope, ordinal, ids, spans):
        latest = ordinal - ordinal % 5
        want = [k for k in (latest, latest - 5 if ordinal % 5 < 3 else 0) if k > 0]
        rows = [r for r in self.rows if r[0] == scope and r[1] in want and r[2] <= len(ids) - 1]
        if not rows:
            return {}
        hashes = prefix_hashes(ids, [r[2] for r in rows])
        matches = {}
        for _, k, p, tag in rows:
            if self._identity(hashes[p], p, spans) == tag:
                matches[k] = max(p, matches.get(k, 0))
        return {k: matches[k] for k in want if k in matches}

    def plan(self, scope, ordinal, ids, spans, limit):
        # The same ordinal may be retried with more input. A compatible observed
        # F is immutable even when its native copy cannot fit this request.
        matches = self._matches(scope, ordinal, ids, spans)
        hints = list(dict.fromkeys(p for p in matches.values() if p < len(ids) - 1))
        return hints[:limit], matches.get(ordinal, 0)

    def match(self, scope, ordinal, ids, spans, limit):
        return self.plan(scope, ordinal, ids, spans, limit)[0]
