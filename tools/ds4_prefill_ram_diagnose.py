#!/usr/bin/env python3
"""DeepSeek V4.1 prefill diagnosis on one user-launched engine; never reads user chats.

Run only on a prepared machine, after stopping other model workloads yourself::

    python tools/ds4_prefill_ram_diagnose.py --config strata-example.json --out NEW_DIR

The directory must not exist. Three repeated, interleaved pairs use the same token
arrays. GEN 1 emits a token without feeding it back; DONE verifies actual reuse.
Full A+B is measured as a whole: PP progress is not a trustworthy tail timer.
Diagnostic environment and cache policy are explicit options, never defaults.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

from ab_engine import long_prompt
from strata_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]

RAM_COPY = re.compile(r"^ds4: (\d+) of the CPU lane's (\d+) experts copied into RAM\b")
CPU_LANE = re.compile(r"^ds4: \d+ routed experts on the CPU lane ")


def ram_engine_options(args, env):
    """Replace inherited options; keep the engine's RAM/commit guard in force."""
    overridden = {"--mmap-experts", "--dspark"}
    clean_args = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in overridden:
            if i + 1 == len(args) or args[i + 1].startswith("--"):
                raise ValueError(f"{arg} is missing its value")
            i += 2
        elif any(arg.startswith(key + "=") for key in overridden):
            i += 1
        else:
            clean_args.append(arg)
            i += 1
    # "off" disables speculative decoding but still loads the draft weights.
    clean_args.extend(["--mmap-experts", "off", "--dspark", "none"])
    if "--no-expert-cache" not in clean_args:
        clean_args.append("--no-expert-cache")
    clean_env = {k: v for k, v in env.items()
                 if k.upper() not in ("DS4_COPY_GB", "DS4_BORROW")}
    # Otherwise prefill may borrow GPU-only expert slots and reload their
    # weights from disk, even after a complete copy of the CPU lane.
    clean_env["DS4_BORROW"] = "0"
    return clean_args, clean_env


def require_full_ram_copy(lines):
    copies = [RAM_COPY.match(line) for line in lines]
    copies = [m for m in copies if m]
    if not copies:
        raise RuntimeError("No confirmation that CPU-lane experts were copied into RAM; measurement refused.")
    copied, total = map(int, copies[-1].groups())
    if total == 0 or copied != total:
        raise RuntimeError(f"Only {copied} of {total} CPU-lane experts were copied into RAM; measurement refused.")
    return copied, total


def build_inputs(tok, prefix_len, tail_len):
    # Public project documentation only; IDs are cut once and reused verbatim.
    docs = []
    for name in ("README.md", "docs/DETAILS.md", "docs/INSTALL.md", "docs/MODELS.md"):
        path = ROOT / name
        if path.is_file():
            docs.append(path.read_text(encoding="utf-8"))
    if not docs:
        raise ValueError("No public project documentation available")
    text = "\n\n".join(docs)
    ids = tok.encode(text)
    if len(ids) < prefix_len + tail_len:
        raise ValueError(f"Project documents supply only {len(ids)} tokens; need {prefix_len + tail_len}")
    repeated = tok.encode(long_prompt(tail_len * 4))
    if len(repeated) < tail_len:
        raise ValueError("Synthetic input did not yield enough tokens")
    prefix = ids[:prefix_len]
    return prefix, {"words": repeated[:tail_len], "technical": ids[prefix_len:prefix_len + tail_len]}


def ids_hash(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()


def parse_done(line):
    f = line.split()
    if len(f) < 9 or f[0] != "DONE":
        raise ValueError(f"Unexpected DONE: {line}")
    return {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
            "decode_ms": float(f[4]), "finish": f[5], "reused": int(f[8])}


SUMMARY = re.compile(r"^maya ds4 serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms")
CHUNK = re.compile(r"^forward_chunks n (\d+) nc (\d+) per (\d+) yoco (-?\d+) keep (\d+) skip_rows (\d+) \(after (\d+), first point at row (-?\d+)\)")
STREAM = re.compile(r"^ds4 prompt stream, CUDA(\d+): (\d+) tokens in ([\d.]+) ms; (\d+) experts streamed: (\d+) from the files \(([\d.]+) GB, ([\d.]+) GB/s: ([\d.]+) GB from the disk unbuffered, ([\d.]+) GB through the page cache\), (\d+) from RAM \(([\d.]+) GB\)(.*); (\d+) likely ones queued early, (\d+) of them unpicked; the compute waited ([\d.]+) ms for reads(.*)$")
PROFILE = re.compile(r"^ds4 prof\s+(.+?)\s+([\d.]+) ms\s+([\d.]+)%$")
FEED = re.compile(r"^ds4 prefill feed pos=(\d+) tokens=(\d+) took=(\d+) final=(\d+) marks=(\d+) ms=([\d.]+) ok=(\d+)$")
DMA = re.compile(r"^ds4 prefill dma CUDA(\d+) chunk=(\d+) blocks=(\d+) calls=(\d+) bytes=(\d+) unique=(\d+) repeats=(\d+) read_wait_ms=([\d.]+)$")
DMA_TOTAL = re.compile(r"^ds4 prefill dma total CUDA(\d+) blocks=(\d+) unique=(\d+) repeats=(\d+) scope=flow-h2d-enqueued$")
CHUNK_GPU = re.compile(r"^ds4 prefill chunk GPU(\d+) chunk=(\d+) (.+) scope=gpu-stream-events$")
GPU_FIELDS = ("between_ms", "attn_rest_ms", "shared_ms", "moe_wait_ms", "engram_ms", "attn_mhc_ms",
              "attn_proj_ms", "compressor_ms", "q_rope_ms", "sparse_ms", "router_ms")


def parse_diagnostics(lines):
    chunks, streams, stages, feeds, dmas, totals, gpu_chunks = [], [], [], [], [], [], []
    passes = []
    pending = {"forward_chunks": [], "prompt_stream": [], "gpu_profile_stages": [],
               "flow_h2d_by_chunk": [], "flow_h2d_totals": [], "gpu_chunks": []}
    for line in lines:
        if m := CHUNK.match(line):
            v = list(map(int, m.groups()))
            item = dict(zip(("tokens", "chunks", "rows_per_chunk", "yoco_layer", "keep_rows", "skip_rows", "after", "first_mark_row"), v))
            chunks.append(item)
            pending["forward_chunks"].append(item)
        elif m := STREAM.match(line):
            v = m.groups()
            cache = re.search(r", (\d+) again from the layer cache \(layer-major, (\d+) chunks, ([\d.]+) GB of RAM\)", v[11])
            item = {"device": int(v[0]), "tokens": int(v[1]), "elapsed_ms": float(v[2]),
                            "streamed_blocks": int(v[3]), "file_blocks": int(v[4]),
                            "file_gb": float(v[5]), "file_gb_s": float(v[6]), "direct_read_gb": float(v[7]),
                            "page_cache_read_gb": float(v[8]), "ram_blocks": int(v[9]), "ram_gb_estimate": float(v[10]),
                            "layer_cache_blocks": int(cache[1]) if cache else None,
                            "early_blocks": int(v[12]), "unused_early_blocks": int(v[13]), "read_wait_ms": float(v[14]),
                            "actual_pcie_bytes": None}
            streams.append(item)
            pending["prompt_stream"].append(item)
        elif m := PROFILE.match(line):
            item = {"name": m[1].strip(), "gpu_ms": float(m[2]), "percent": float(m[3])}
            stages.append(item)
            pending["gpu_profile_stages"].append(item)
        elif m := FEED.match(line):
            item = {"pos": int(m[1]), "tokens": int(m[2]), "took": int(m[3]), "final": bool(int(m[4])),
                    "marks": int(m[5]), "wall_ms": float(m[6]), "ok": bool(int(m[7]))}
            feeds.append(item)
            passes.append({"feed": item, **pending})
            pending = {k: [] for k in pending}
        elif m := DMA.match(line):
            item = dict(zip(("device", "chunk", "blocks", "cuda_copy_calls", "h2d_bytes", "unique_pairs", "repeated_pairs"), map(int, m.groups()[:7])))
            item["read_wait_ms"] = float(m[8])
            dmas.append(item)
            pending["flow_h2d_by_chunk"].append(item)
        elif m := DMA_TOTAL.match(line):
            item = dict(zip(("device", "blocks", "unique_pairs", "repeated_pairs"), map(int, m.groups())))
            totals.append(item)
            pending["flow_h2d_totals"].append(item)
        elif m := CHUNK_GPU.match(line):
            parts = dict(part.split("=", 1) for part in m[3].split())
            if set(parts) != set(GPU_FIELDS):
                raise ValueError(f"Invalid chunk GPU profile fields: {line}")
            item = {"device": int(m[1]), "chunk": int(m[2]), **{k: float(parts[k]) for k in GPU_FIELDS},
                    "scope": "summed GPU stream-event intervals, not isolated wall time"}
            gpu_chunks.append(item)
            pending["gpu_chunks"].append(item)
    return {"forward_chunks": chunks, "prompt_stream": streams, "gpu_profile_stages": stages,
            "feeds": feeds, "passes": passes, "flow_h2d_by_chunk": dmas, "flow_h2d_totals": totals, "gpu_chunks": gpu_chunks,
            "coverage": "H2D submissions on flow path only; not hardware-measured PCIe traffic",
            "actual_pcie_bytes": None}


def tail_pass(result, mode, prefix_len, tail_len):
    """Use a reported single-device flow-pass duration, never PP or elapsed-prefix subtraction."""
    if mode not in ("continued", "fresh_full_split"):
        return {"available": False, "reason": "not an isolated tail pass"}
    diag = result.get("diagnostics", {})
    feeds = diag.get("feeds", [])
    expected_feeds = [(prefix_len, tail_len)] if mode == "continued" else [(0, prefix_len), (prefix_len, tail_len)]
    if feeds and [(f["pos"], f["tokens"]) for f in feeds] == expected_feeds and all(f["ok"] and f["took"] == f["tokens"] for f in feeds):
        return {"available": True, "feed_wall_ms": feeds[-1]["wall_ms"], "tokens": tail_len,
                "scope": "wall time of tail feed including checkpoint work; forced split for fresh_full_split"}
    chunks = diag.get("forward_chunks", [])
    streams = diag.get("prompt_stream", [])
    expected = [tail_len] if mode == "continued" else [prefix_len, tail_len]
    if [c["tokens"] for c in chunks] != expected:
        return {"available": False, "reason": "actual forward pass boundaries differ from the requested split"}
    matching = [s for s in streams if s["tokens"] == tail_len]
    if len(matching) != 1:
        return {"available": False, "reason": "expected exactly one single-device flow timing for the tail"}
    return {"available": True, "flow_pass_ms": matching[0]["elapsed_ms"],
            "scope": "engine flow-pass wall time; excludes work outside that pass", "tokens": tail_len}


def require_ram_flow(diag, start, end, mark, *, require_feed, require_no_yoco_skip):
    """Absence of the expected long-prompt evidence is not evidence of zero I/O."""
    cuts = [start, end] if mark is None else [start, mark, end]
    spans = [(a, b - a) for a, b in zip(cuts, cuts[1:])]
    expected = [n for _, n in spans]
    chunks = diag["forward_chunks"]
    streams = diag["prompt_stream"]
    if [c["tokens"] for c in chunks] != expected or [s["tokens"] for s in streams] != expected:
        raise RuntimeError(f"Expected single-device flow for passes {expected}; missing or mismatched chunk/stream diagnostics")
    if len({s["device"] for s in streams}) != 1 or any(s["ram_blocks"] <= 0 for s in streams):
        raise RuntimeError("Expected expert-flow work from RAM on one GPU per pass; measurement refused")
    if require_no_yoco_skip and any(c["skip_rows"] for c in chunks):
        raise RuntimeError("YOCO skip was observed despite --yoco-off; measurement refused")
    feeds = diag["feeds"]
    if require_feed or feeds:
        if ([(f["pos"], f["tokens"]) for f in feeds] != spans
                or not all(f["ok"] and f["took"] == f["tokens"] and f["final"] == (i == len(spans)-1)
                           for i, f in enumerate(feeds))):
            raise RuntimeError("Missing or incomplete DS4_PREFILL_DIAG feeds, or wrong pass boundaries; measurement refused")
    if require_feed:
        for p, chunk, stream in zip(diag["passes"], chunks, streams):
            copies = p["flow_h2d_by_chunk"]
            totals = p["flow_h2d_totals"]
            device = stream["device"]
            if ([(c["device"], c["chunk"]) for c in copies] != [(device, i) for i in range(chunk["chunks"])]
                    or len(totals) != 1 or totals[0]["device"] != device
                    or totals[0]["blocks"] != stream["streamed_blocks"]
                    or totals[0]["blocks"] != sum(c["blocks"] for c in copies)
                    or totals[0]["blocks"] != totals[0]["unique_pairs"] + totals[0]["repeated_pairs"]
                    or sum(c["h2d_bytes"] for c in copies) <= 0):
                raise RuntimeError("Missing or inconsistent DS4_PREFILL_DIAG H2D counters; measurement refused")


class Engine:
    def __init__(self, cmd, cwd, env, stderr, timeout):
        self.timeout = timeout
        self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1)
        self.lines = queue.Queue()
        self.errors = queue.Queue()
        self.stderr = stderr
        def pump():
            try:
                for line in self.proc.stdout:
                    self.lines.put(line.rstrip("\r\n"))
            finally:
                self.lines.put(None)
        self.stdout_thread = threading.Thread(target=pump, daemon=True)
        self.stdout_thread.start()
        def pump_stderr():
            try:
                for line in self.proc.stderr:
                    self.stderr.write(line)
                    self.stderr.flush()
                    self.errors.put(line.rstrip("\r\n"))
            finally:
                self.errors.put(None)
        self.stderr_thread = threading.Thread(target=pump_stderr, daemon=True)
        self.stderr_thread.start()
        self.ready_lines = self._until("READY ")
        if "multi=" in self.ready_lines[-1] and not self.ready_lines[-1].endswith("multi=1"):
            raise RuntimeError("Parallel engine mode is not supported by this diagnostic")

    def require_ram(self):
        lines = []
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                line = self.errors.get(timeout=max(0.001, deadline - time.monotonic()))
            except queue.Empty:
                raise TimeoutError("No CPU-lane placement report; measurement refused") from None
            if line is None:
                raise RuntimeError("Engine closed stderr before CPU-lane placement report")
            lines.append(line)
            if CPU_LANE.match(line):
                count, total = require_full_ram_copy(lines)
                placement = next((re.search(r"\bcpu_experts=(\d+) ram_experts=(\d+)\b", x)
                                  for x in self.ready_lines
                                  if x.startswith("INFO ") and "cpu_experts=" in x), None)
                if placement and tuple(map(int, placement.groups())) != (total, count):
                    raise RuntimeError("Engine INFO and startup RAM placement disagree; measurement refused")
                print(f"Verified: {count} of {total} CPU-lane experts copied into RAM.", flush=True)
                return

    def _until(self, prefix):
        result = []
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.001, deadline - time.monotonic()))
            except queue.Empty:
                raise TimeoutError(f"Timed out waiting for {prefix}") from None
            if line is None:
                raise RuntimeError(f"Engine exited while waiting for {prefix}: {self.proc.poll()}")
            result.append(line)
            if line.startswith("ERR "):
                raise RuntimeError(line)
            if line.startswith(prefix):
                return result

    def request(self, ids, expected_reuse, mark=None, *, require_flow=False,
                require_feed=False, require_no_yoco_skip=False):
        start = time.monotonic()
        mark_arg = f"marks={mark} " if mark is not None else ""
        self.proc.stdin.write("GEN 1 spec=0 " + mark_arg + ",".join(map(str, ids)) + "\n")
        self.proc.stdin.flush()
        lines = self._until("DONE ")
        done = parse_done(lines[-1])
        done.update(wall_ms=round((time.monotonic() - start) * 1000, 3), expected_reuse=expected_reuse,
                    ids_sha256=ids_hash(ids), progress=[x for x in lines if x.startswith("PP ")])
        diag = []
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                line = self.errors.get(timeout=max(0.001, deadline - time.monotonic()))
            except queue.Empty:
                raise TimeoutError("Engine did not emit the request's stderr summary after DONE") from None
            if line is None:
                raise RuntimeError("Engine closed stderr before the request summary")
            diag.append(line)
            m = SUMMARY.match(line)
            if m:
                if (int(m[1]), int(m[2]), int(m[3])) != (len(ids), done["reused"], len(ids) - done["reused"]):
                    raise RuntimeError(f"stderr summary does not match DONE: {line}")
                break
        done["stderr"] = diag
        done["diagnostics"] = parse_diagnostics(diag)
        raw_streams = [line for line in diag if line.startswith("ds4 prompt stream, CUDA")]
        if len(raw_streams) != len(done["diagnostics"]["prompt_stream"]):
            raise RuntimeError("An expert-stream diagnostic was not recognized; measurement refused")
        for stream in done["diagnostics"]["prompt_stream"]:
            if any(stream[k] for k in ("file_blocks", "file_gb", "direct_read_gb", "page_cache_read_gb")):
                raise RuntimeError(f"Expert reads from files during prefill: {stream['file_blocks']} blocks; measurement invalid")
        if any("the prompt path's room handed back:" in line for line in diag):
            raise RuntimeError("The engine borrowed expert VRAM and reloaded its slots; measurement invalid")
        if done["prompt_tokens"] != len(ids) or done["reused"] != expected_reuse or done["generated"] != 1:
            raise RuntimeError(f"Invalid test state: {done}")
        if require_flow:
            require_ram_flow(done["diagnostics"], expected_reuse, len(ids), mark,
                             require_feed=require_feed, require_no_yoco_skip=require_no_yoco_skip)
        return done

    def close(self):
        # This process is the one the user started through this script, never an existing server.
        if self.proc.poll() is None:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=60)
        self.stdout_thread.join(timeout=10)
        self.stderr_thread.join(timeout=10)
        if self.proc.stdin:
            self.proc.stdin.close()
        if self.proc.stdout:
            self.proc.stdout.close()
        if self.proc.stderr:
            self.proc.stderr.close()


def cases(prefix, tails, rounds, skip_full=False):
    modes = ("fresh_tail", "continued") if skip_full else ("fresh_tail", "continued", "fresh_full", "fresh_full_split")
    pairs = [(kind, mode) for kind in tails for mode in modes]
    for rnd in range(rounds):
        order = pairs[:]
        random.Random(1907 + rnd).shuffle(order)
        for kind, mode in order:
            yield rnd + 1, kind, mode, prefix, tails[kind]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="existing engine config JSON")
    ap.add_argument("--exe", help="use a separate diagnostic engine executable; does not change the config")
    ap.add_argument("--initial-profile", type=Path, help="use a fixed expert-profile snapshot, copied into this run")
    ap.add_argument("--out", type=Path, required=True, help="new results directory, must not exist")
    ap.add_argument("--prefix-tokens", type=int, default=16384)
    ap.add_argument("--tail-tokens", type=int, default=4096)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--chunk-log", action="store_true", help="compatibility flag: chunk logging is enabled by default")
    ap.add_argument("--yoco-off", action="store_true", help="diagnostic arm: set DS4_YOCO=0")
    ap.add_argument("--spec-prefetch-off", action="store_true", help="diagnostic arm: set DS4_SPEC_Q=2")
    ap.add_argument("--no-expert-cache", action="store_true", help="compatibility flag: expert swaps are always disabled here")
    ap.add_argument("--profile", action="store_true", help="enable DS4_PROF; timing may be distorted")
    ap.add_argument("--trace", action="store_true", help="record DS4_TRACE; timing may be distorted")
    ap.add_argument("--engine-diag", action="store_true", help="enable optional DS4_PREFILL_DIAG in a compatible engine")
    ap.add_argument("--skip-fresh-full", action="store_true", help="omit fresh A+B runs")
    a = ap.parse_args(argv)
    if min(a.prefix_tokens, a.tail_tokens, a.rounds, a.timeout) < 1:
        ap.error("token counts, rounds and timeout must be positive")
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
    if a.exe:
        cfg["exe"] = str(Path(a.exe).resolve())
    env = os.environ.copy()
    env.update({str(k): str(v) for k, v in cfg.get("env", {}).items()})
    try:
        args, env = ram_engine_options(cfg["args"], env)
    except ValueError as exc:
        ap.error(str(exc))
    if "--parallel" in args and int(args[args.index("--parallel") + 1]) != 1:
        ap.error("this diagnostic requires a single engine conversation")
    tok = Tokenizer.from_dir(cfg["tokenizer"])
    prefix, tails = build_inputs(tok, a.prefix_tokens, a.tail_tokens)
    # A reset prompt with a different first token forces the next prompt to start fresh.
    marker = next(i for i in range(len(tok.tokens)) if i != prefix[0] and all(i != t[0] for t in tails.values()))
    a.out.mkdir(parents=True, exist_ok=False)
    out = a.out.resolve()
    # Keep the user's persisted placement/hit profile untouched. Start from an exact copy.
    if "--expert-profile" in args:
        profile_index = args.index("--expert-profile") + 1
        profile_name = args[profile_index]
        profile_source = Path(profile_name) if profile_name != "none" else None
        if profile_source is not None and not profile_source.is_absolute():
            profile_source = Path(cfg.get("cwd") or ".") / profile_source
    else:
        profile_index = None
        profile_source = Path(args[args.index("--pack") + 1]) / "expert-profile.bin"
    if a.initial_profile is not None:
        profile_source = a.initial_profile.resolve(strict=True)
    if profile_source is not None:
        profile_copy = out / "expert-profile.bin"
        if profile_source.is_file():
            shutil.copyfile(profile_source, profile_copy)
        if profile_index is None:
            args.extend(["--expert-profile", str(profile_copy)])
        else:
            args[profile_index] = str(profile_copy)
    lib_dirs = cfg.get("lib_dirs", [])
    if lib_dirs:
        env["PATH"] = os.pathsep.join(map(str, lib_dirs)) + os.pathsep + env.get("PATH", "")
    env["STRATA_DS4_SLOT_KEEP"] = "0"  # never read/write another conversation's disk slot
    env["STRATA_DS4_REUSE"] = "1"
    if not a.skip_fresh_full:
        # Only the split arm passes marks=; ordinary cases do not request marks.
        env["STRATA_DS4_MARKS_INSIDE"] = "0"
        env["STRATA_DS4_RESTORE_POINTS"] = "1"
    env["DS4_CHUNK_LOG"] = "1"
    env["DS4_FLOW_STATS"] = "1"
    if a.yoco_off: env["DS4_YOCO"] = "0"
    if a.spec_prefetch_off: env["DS4_SPEC_Q"] = "2"
    if a.profile: env["DS4_PROF"] = "1"
    if a.trace: env["DS4_TRACE"] = str(out / "routes.bin")
    if a.engine_diag: env["DS4_PREFILL_DIAG"] = "1"
    cmd = [cfg["exe"], "--serve", *args]
    with open(cfg["exe"], "rb") as binary:
        exe_sha256 = hashlib.file_digest(binary, "sha256").hexdigest()
    metadata = {"command": cmd, "cwd": cfg.get("cwd"), "prefix_tokens": len(prefix),
                "mode": "ram-only; dspark not loaded; no expert swaps or VRAM borrowing",
                "exe_sha256": exe_sha256,
                "prefix_sha256": ids_hash(prefix), "tails": {k: {"tokens": len(v), "sha256": ids_hash(v)} for k, v in tails.items()},
                "initial_profile_source": str(profile_source) if profile_source else None,
                "environment": {k: v for k, v in env.items() if k.startswith(("DS4_", "STRATA_DS4_"))},
                "note": "C is the entire fresh A+B; PP events are not a measured tail duration."}
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (out / "input-ids.json").write_text(json.dumps({"prefix": prefix, "tails": tails}), encoding="utf-8")
    print("Starting one engine; loading a real model can take several minutes.", flush=True)
    engine = None
    with (out / "engine.stderr").open("x", encoding="utf-8") as stderr, (out / "requests.jsonl").open("x", encoding="utf-8") as records:
        try:
            engine = Engine(cmd, cfg.get("cwd"), env, stderr, a.timeout)
            (out / "ready.txt").write_text("\n".join(engine.ready_lines) + "\n", encoding="utf-8")
            engine.require_ram()
            flow = dict(require_flow=True, require_feed=a.engine_diag, require_no_yoco_skip=a.yoco_off)
            warmup = engine.request(prefix[:min(len(prefix), 1024)], 0, **flow)
            (out / "warmup.json").write_text(json.dumps(warmup, indent=2), encoding="utf-8")
            for rnd, kind, mode, a_ids, b_ids in cases(prefix, tails, a.rounds, a.skip_fresh_full):
                engine.request([marker], 0)
                if mode == "continued":
                    engine.request(a_ids, 0, **flow)
                    ids, expected = a_ids + b_ids, len(a_ids)
                elif mode in ("fresh_full", "fresh_full_split"): ids, expected = a_ids + b_ids, 0
                else: ids, expected = b_ids, 0
                result = engine.request(ids, expected, mark=len(a_ids) if mode == "fresh_full_split" else None, **flow)
                result.update(round=rnd, content=kind, mode=mode)
                result["tail_pass"] = tail_pass(result, mode, len(a_ids), len(b_ids))
                records.write(json.dumps(result) + "\n")
                records.flush()
                print(f"round {rnd} {kind} {mode}: {result['prompt_ms']:.1f} ms, reused {result['reused']}", flush=True)
        finally:
            if engine is not None: engine.close()
    rows = [json.loads(x) for x in (out / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = {}
    for kind in tails:
        for mode in ("fresh_tail", "continued", "fresh_full", "fresh_full_split"):
            group = [r for r in rows if r["content"] == kind and r["mode"] == mode]
            vals = [r["prompt_ms"] for r in group]
            if vals:
                entry = {"prompt_ms": vals, "median_ms": statistics.median(vals)}
                for field in ("feed_wall_ms", "flow_pass_ms"):
                    times = [r["tail_pass"][field] for r in group if field in r["tail_pass"]]
                    if times:
                        entry[field] = {"values": times, "median": statistics.median(times), "valid_runs": len(times)}
                summary[f"{kind}/{mode}"] = entry
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Results: {out}\nFull A+B timing is not a tail-only measurement.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
