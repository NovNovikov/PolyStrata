"""serve/slot_save_auto.py - automatic disk sessions (stage 1 of the disk-checkpoint port).

Manual POST /slots/0?action=save|restore (Service.slot_action) covers named files.  This
adds the automatic half on top of the same SAVE/RESTORE engine lines, mirroring
NovNovikov/llama.cpp's --slot-save-auto design:

- after a clean solo request completes, SAVE the whole session under auto/<sha>-<n>.bin;
- before the next solo request's GEN, RESTORE the longest stored prefix of its ids;
- bounded store: max count / max bytes, LRU by mtime, auto files only (a manual save is
  never touched);
- floor: prefixes below the minimum are not worth a multi-GB write (about 1.2 GB per
  63K-token conversation);
- opt-in and off by default: with it off nothing here runs and the default path is
  byte-identical to the release.

Matching is by token prefix (sha256 of the ids) plus the request's cache keys (model,
sampling, turn).  A mismatch re-reads the prompt: always correct, at most slower.

Stage 1 saves whole sessions only (the tail).  Message-boundary slices (first answer,
last answer end, fifth-from-end) are stage 2 and need no engine changes either; only
incremental deltas would (engine C++).

Stage 2: the stored file still holds the whole session, but it is indexed under every
turn-start prefix inside it (first answer start, fifth-from-end start, ... - the same
turn markers turn_key() and keep_start() use, so this is template-agnostic).  A restore
loads the whole file and the engine reuses the matching prefix from it (its own
checkpoints cover the rest; a short tail past the last boundary is read again).  The
last-answer-end boundary is its next turn's start, off by that tail.  Hashes for all
boundaries come from one pass (hash copies), so indexing costs O(tokens), not
O(tokens x boundaries).  Metas without "prefixes" (stage 1) read as one pair.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

AUTO_SUBDIR = "auto"
SESSION_SUFFIX = ".bin"
META_SUFFIX = ".json"


def auto_dir(base: str | os.PathLike) -> Path:
    """The automatic store inside the slot save path (private to this user, like it).

    Its own subdirectory, unreachable by the manual API (filenames cannot hold a
    separator): everything strict-named inside is ours, and only ours is ever indexed,
    evicted or swept here."""
    path = Path(base) / AUTO_SUBDIR
    os.makedirs(path, mode=0o700, exist_ok=True)
    return path


def prefix_sha(ids, n: int) -> str:
    """sha256 of the first n prompt ids (deterministic across starts)."""
    h = hashlib.sha256()
    for t in ids[:n]:
        h.update(str(int(t)).encode("ascii"))
        h.update(b",")
    return h.hexdigest()


def turn_starts(ids, markers) -> list[int]:
    """Every turn-start position in the token stream (the turn_ids markers, as turn_key()
    and keep_start() read them; a marker echoed inside text reads as a start too)."""
    mark = set(markers or ())
    if not mark:
        return []
    return [i for i, t in enumerate(ids) if int(t) in mark and i > 0]


def prefix_hashes(ids, positions) -> dict[int, str]:
    """sha256 of every requested prefix length in one pass (identical to prefix_sha)."""
    want = sorted({int(p) for p in positions if 0 < int(p) <= len(ids)})
    out: dict[int, str] = {}
    h = hashlib.sha256()
    ids = list(ids)
    for i, t in enumerate(ids, 1):
        h.update(str(int(t)).encode("ascii"))
        h.update(b",")
        while want and want[0] == i:
            out[i] = h.copy().hexdigest()
            want.pop(0)
        if not want:
            break
    return out


def boundary_pairs(ids, markers, floor: int) -> list[tuple[int, str]]:
    """(length, sha) of the whole sequence plus every turn-start prefix (longest first)."""
    n = len(ids)
    positions = turn_starts(ids, markers) + [n]
    hashes = prefix_hashes(ids, positions)
    return sorted(((length, hashes[length]) for length in positions
                   if length >= floor and length in hashes), reverse=True)


def entry_name(sha: str, n: int) -> str:
    return f"{sha[:16]}-{int(n)}{SESSION_SUFFIX}"


def meta_name(session: str) -> str:
    return session + META_SUFFIX


def sidecar_name(session: str) -> str:
    """The engine's sidecar beside a session bin: strata-dsv41 writes <stem>.meta (tokens, checkpoints,
    identity) next to the file it is told to save.  Qwen's saves carry no such file, so counting and
    removing one is a no-op there."""
    if session.endswith(SESSION_SUFFIX):
        return session[:-len(SESSION_SUFFIX)] + ".meta"
    return session + ".meta"


def strict_auto_name(name: str) -> bool:
    """Only our own <16 hex>-<digits>.bin names (never a manual save, never a link target)."""
    stem, dot, ext = name.partition(".")
    if dot != "." or ext != SESSION_SUFFIX[1:]:
        return False
    sha, dash, num = stem.partition("-")
    return (dash == "-" and len(sha) == 16 and all(c in "0123456789abcdef" for c in sha)
            and num.isascii() and num.isdecimal() and int(num) > 0)


def write_meta(dir: Path, session: str, meta: dict) -> None:
    """The sidecar, written AFTER a successful SAVE (meta-last: a torn write never indexes)."""
    meta = {**meta, "v": 1, "at": int(time.time())}
    tmp = dir / (meta_name(session) + ".tmp")
    tmp.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, dir / meta_name(session))


def read_meta(dir: Path, session: str) -> dict | None:
    try:
        return json.loads((dir / meta_name(session)).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None


def _meta_length(meta: dict) -> int:
    """The full length for ordering (a corrupt value sorts first, never crashes)."""
    try:
        return int(meta.get("ntokens") or 0)
    except (TypeError, ValueError, OverflowError):
        return 0


def list_entries(dir: Path) -> list[tuple[str, dict]]:
    """(session, meta) of every complete auto pair, longest first."""
    out = []
    try:
        names = os.listdir(dir)
    except OSError:
        return out
    for name in names:
        if not strict_auto_name(name):
            continue
        meta = read_meta(dir, name)
        if not isinstance(meta, dict) or meta.get("v") != 1:
            continue
        try:
            if not (dir / name).is_file() or os.lstat(dir / name).st_size <= 0:
                continue
        except OSError:
            continue
        out.append((name, meta))
    out.sort(key=lambda e: (-_meta_length(e[1]), e[0]))
    return out


def entry_pairs(meta: dict) -> list[tuple[int, str]]:
    """Indexed (length, sha) pairs, longest first (stage-1 metas read as one pair)."""
    pairs = meta.get("prefixes")
    if isinstance(pairs, list) and pairs:
        out = []
        for item in pairs:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                continue
            try:
                length, sha = int(item[0]), str(item[1])
            except (TypeError, ValueError, OverflowError):
                continue
            if length > 0 and len(sha) == 64:
                out.append((length, sha))
        return sorted(set(out), reverse=True)
    try:
        return [(int(meta.get("ntokens") or 0), str(meta.get("sha256") or ""))]
    except (TypeError, ValueError, OverflowError):
        return []


def images_match_prefix(saved, current, length: int) -> bool:
    """Whether image identities and their positions agree inside this token prefix.

    A legacy file has no image coordinates. Before the request's first image it remains a candidate;
    beyond that, do not claim a match which the index cannot verify. The engine still checks every restore.
    """
    if current is None:
        return True  # legacy caller without image coordinates
    def prefix(spans):
        if not isinstance(spans, list):
            return None
        out = []
        for item in spans:
            if (not isinstance(item, (list, tuple)) or len(item) != 3 or
                    not isinstance(item[0], int) or not isinstance(item[1], int) or
                    isinstance(item[0], bool) or isinstance(item[1], bool) or
                    item[0] < 0 or item[1] <= item[0] or not isinstance(item[2], str)):
                return None
            if item[0] < length:
                out.append(tuple(item))
        return out
    actual = prefix(current)
    if actual is None:
        return False
    old = prefix(saved)
    return not actual if old is None else old == actual


def match_depth(meta, hashes, n, image_spans=None, required=None):
    """Deepest usable index hint and deepest raw match. The engine verifies the actual file."""
    matches = {length for length, sha in entry_pairs(meta) if hashes.get(length) == sha
               and images_match_prefix(meta.get("image_spans"), image_spans, length)}
    raw = max(matches, default=0)
    if required is None:
        return raw, raw  # unchanged legacy policy
    # GEN must read its last token for logits. It must also stop at the first
    # missing earlier mandatory point; a matching hash beyond that cannot boot it.
    limit = min((p for p in required if p not in matches), default=n)
    return max((p for p in matches if p < n and p <= limit), default=0), raw


def find_best(dir: Path, ids, keys: str, model: str, floor: int,
              entries=None, max_saved_tokens: int = 0, image_keys=None, image_spans=None,
              required=None) -> tuple[str, dict] | None:
    """The longest stored prefix this prompt starts with (keys equal, prefix hash equal).

    With negotiated milestones, rank only as far as the first missing required
    checkpoint allows GEN to resume. Otherwise the raw matched length decides.
    When two files match the same length, the one whose tokens end closest to the match
    wins: size == length means the whole state mounts (nothing is re-read), anything
    past the match is only checkpoints and a more expensive restore."""
    n_all = len(ids)
    all_entries = entries if entries is not None else list_entries(dir)
    entries = []
    for session, meta in all_entries:
        if meta.get("model") != model or meta.get("keys") != keys:
            continue
        if max_saved_tokens > 0:
            try:
                saved = int(meta.get("saved_tokens") or meta.get("ntokens") or 0)
            except (TypeError, ValueError, OverflowError):
                continue
            if saved > max_saved_tokens:
                continue
        entries.append((session, meta))
    if not entries:
        return None
    want: set[int] = set()
    for _, meta in entries:
        for length, _ in entry_pairs(meta):
            if floor <= length <= n_all:
                want.add(length)
    if not want:
        return None
    hashes = prefix_hashes(ids, sorted(want))
    best = None
    for session, meta in entries:
        try:
            size = int(meta.get("ntokens") or 0)
        except (TypeError, ValueError, OverflowError):
            size = 0
        usable, raw = match_depth(meta, hashes, n_all, image_spans, required)
        if not raw:
            continue
        same_images = int(bool(image_keys) and meta.get("image_keys") == image_keys)
        # When every estimate is zero, still try the best raw legacy hint. Old
        # sidecars did not necessarily enumerate all physical checkpoints.
        rank = (usable, raw if not usable else 0, same_images, -max(0, size - (usable or raw)))
        if best is None or rank > best[0]:
            best = (rank, session, meta)
    if best is not None:
        return best[1], best[2]
    return None


def covered(dir: Path, model: str, keys: str, sha_full: str, entries=None) -> bool:
    """Whether this exact (model, keys, prefix) triple is already stored (dedup).

    The model and keys are part of the identity: two models serve the same tokens,
    and each must keep its own session."""
    for _, meta in entries if entries is not None else list_entries(dir):
        if (meta.get("model") == model and meta.get("keys") == keys
                and meta.get("sha256") == sha_full):
            return True
    return False


def evict(dir: Path, max_count: int, max_bytes: int, entries=None) -> None:
    """LRU by mtime over auto pairs only (manual saves are never touched).

    Always sweeps orphan .bin files with no valid meta first: a SAVE whose meta never
    landed (crash, refused write, full disk) is unusable and would otherwise leak.  This
    is safe because our own SAVE-then-meta flow is synchronous under the request FIFO:
    any meta-less file seen here belongs to a finished flow, never to one in flight."""
    try:
        names = os.listdir(dir)
    except OSError:
        return
    for name in names:
        if name.endswith(".meta") and strict_auto_name(name[:-5]):
            # (an engine sidecar whose session bin is gone by any hand: nothing can use it; Qwen has no such files)
            if not (dir / name[:-5]).exists():
                try:
                    os.remove(dir / name)
                except OSError:
                    pass
            continue
        if not strict_auto_name(name):
            continue
        meta = read_meta(dir, name)
        if isinstance(meta, dict) and meta.get("v") == 1:
            continue
        try:
            os.remove(dir / name)
            os.remove(dir / sidecar_name(name))     # (its engine sidecar too, when the engine wrote one)
        except OSError:
            pass
    if max_count <= 0 and max_bytes <= 0:
        return
    pairs = entries if entries is not None else list_entries(dir)
    items = []
    for session, meta in pairs:
        try:
            st = os.lstat(dir / session)
            mst = os.lstat(dir / meta_name(session))
        except OSError:
            continue
        items.append((min(st.st_mtime, mst.st_mtime), st.st_size + mst.st_size + _sidecar_size(dir, session), session))
    items.sort()
    total = sum(size for _, size, _ in items)
    while items and ((max_count > 0 and len(items) > max_count)
                     or (max_bytes > 0 and total > max_bytes)):
        _, size, session = items.pop(0)
        total -= size
        for name in (session, meta_name(session), sidecar_name(session)):
            try:
                os.remove(dir / name)
            except OSError:
                pass


def pair_bytes(directory: Path, session: str) -> int:
    """The retained cost, including the index and any engine sidecar."""
    return ((directory / session).lstat().st_size + (directory / meta_name(session)).lstat().st_size
            + _sidecar_size(directory, session))


def _sidecar_size(dir: Path, session: str) -> int:
    try:
        return os.lstat(dir / sidecar_name(session)).st_size
    except OSError:
        return 0      # (Qwen's saves carry no sidecar: this is 0 there, the cap math stays exactly as before)


def remove_pair(dir: Path, session: str) -> None:
    """Drop a rejected candidate (bad restore): its bin, meta and engine sidecar, never anything else."""
    if not strict_auto_name(session):
        return
    for name in (session, meta_name(session), sidecar_name(session)):
        try:
            os.remove(dir / name)
        except OSError:
            pass


class StoreIndex:
    """In-memory index of the auto store: one readdir per change, not per request.

    A single server owns its store (like the fork's server-owned auto-cache dir), so
    the (name, size, mtime) signature of the auto files detects every change.
    Callers pass entries() wherever list_entries() went; a signature mismatch (an
    outside writer, a crash mid-flow) falls back to a fresh read, never to stale data."""

    def __init__(self) -> None:
        self.sig = None
        self.cached: list[tuple[str, dict]] = []

    def signature(self, dir: Path):
        try:
            names = os.listdir(dir)
        except OSError:
            return None
        sig = []
        for name in names:
            if strict_auto_name(name) or (name.endswith(META_SUFFIX)
                                          and strict_auto_name(name[:-len(META_SUFFIX)])):
                try:
                    st = os.lstat(dir / name)
                except OSError:
                    continue
                sig.append((name, st.st_size, st.st_mtime_ns))
        return tuple(sorted(sig))

    def entries(self, dir: Path) -> list[tuple[str, dict]]:
        sig = self.signature(dir)
        if sig is None:
            self.sig, self.cached = None, []
            return []
        if sig != self.sig:
            self.sig, self.cached = sig, list_entries(dir)
        return list(self.cached)                          # a copy: callers must not mutate the index

    def invalidate(self) -> None:
        self.sig, self.cached = None, []
