#!/usr/bin/env python3
"""DeepSeek V4.1 prefill diagnosis on one user-launched engine; never reads user chats.

Run only on a prepared machine, after stopping other model workloads yourself::

    python tools/ds4_prefill_diagnose.py --config strata-example.json --out NEW_DIR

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


class Engine:
    def __init__(self, cmd, cwd, env, stderr, timeout):
        self.timeout = timeout
        self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=stderr, text=True, encoding="utf-8", errors="replace", bufsize=1)
        self.lines = queue.Queue()
        def pump():
            try:
                for line in self.proc.stdout:
                    self.lines.put(line.rstrip("\r\n"))
            finally:
                self.lines.put(None)
        threading.Thread(target=pump, daemon=True).start()
        self.ready_lines = self._until("READY ")
        if "multi=" in self.ready_lines[-1] and not self.ready_lines[-1].endswith("multi=1"):
            raise RuntimeError("Parallel engine mode is not supported by this diagnostic")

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

    def request(self, ids, expected_reuse):
        start = time.monotonic()
        self.proc.stdin.write("GEN 1 spec=0 " + ",".join(map(str, ids)) + "\n")
        self.proc.stdin.flush()
        lines = self._until("DONE ")
        done = parse_done(lines[-1])
        done.update(wall_ms=round((time.monotonic() - start) * 1000, 3), expected_reuse=expected_reuse,
                    ids_sha256=ids_hash(ids), progress=[x for x in lines if x.startswith("PP ")])
        if done["prompt_tokens"] != len(ids) or done["reused"] != expected_reuse or done["generated"] != 1:
            raise RuntimeError(f"Invalid test state: {done}")
        return done

    def close(self):
        # This process is the one the user started through this script, never an existing server.
        if self.proc.poll() is None:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=60)
        if self.proc.stdin:
            self.proc.stdin.close()
        if self.proc.stdout:
            self.proc.stdout.close()


def cases(prefix, tails, rounds):
    pairs = [(kind, mode) for kind in tails for mode in ("fresh_tail", "continued", "fresh_full")]
    for rnd in range(rounds):
        order = pairs[:]
        random.Random(1907 + rnd).shuffle(order)
        for kind, mode in order:
            yield rnd + 1, kind, mode, prefix, tails[kind]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="existing engine config JSON")
    ap.add_argument("--out", type=Path, required=True, help="new results directory, must not exist")
    ap.add_argument("--prefix-tokens", type=int, default=16384)
    ap.add_argument("--tail-tokens", type=int, default=4096)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--chunk-log", action="store_true", help="enable DS4_CHUNK_LOG in this process")
    ap.add_argument("--yoco-off", action="store_true", help="diagnostic arm: set DS4_YOCO=0")
    ap.add_argument("--spec-prefetch-off", action="store_true", help="diagnostic arm: set DS4_SPEC_Q=2")
    ap.add_argument("--no-expert-cache", action="store_true", help="diagnostic arm: disable expert cache")
    ap.add_argument("--profile", action="store_true", help="enable DS4_PROF; timing may be distorted")
    ap.add_argument("--trace", action="store_true", help="record DS4_TRACE; timing may be distorted")
    a = ap.parse_args(argv)
    if min(a.prefix_tokens, a.tail_tokens, a.rounds, a.timeout) < 1:
        ap.error("token counts, rounds and timeout must be positive")
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
    args = list(cfg["args"])
    if "--parallel" in args and int(args[args.index("--parallel") + 1]) != 1:
        ap.error("this diagnostic requires a single engine conversation")
    if a.no_expert_cache and "--no-expert-cache" not in args:
        args.append("--no-expert-cache")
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
    if profile_source is not None:
        profile_copy = out / "expert-profile.bin"
        if profile_source.is_file():
            shutil.copyfile(profile_source, profile_copy)
        if profile_index is None:
            args.extend(["--expert-profile", str(profile_copy)])
        else:
            args[profile_index] = str(profile_copy)
    env = os.environ.copy()
    env.update({str(k): str(v) for k, v in cfg.get("env", {}).items()})
    lib_dirs = cfg.get("lib_dirs", [])
    if lib_dirs:
        env["PATH"] = os.pathsep.join(map(str, lib_dirs)) + os.pathsep + env.get("PATH", "")
    env["STRATA_DS4_SLOT_KEEP"] = "0"  # never read/write another conversation's disk slot
    env["STRATA_DS4_REUSE"] = "1"
    if a.chunk_log: env["DS4_CHUNK_LOG"] = "1"
    if a.yoco_off: env["DS4_YOCO"] = "0"
    if a.spec_prefetch_off: env["DS4_SPEC_Q"] = "2"
    if a.profile: env["DS4_PROF"] = "1"
    if a.trace: env["DS4_TRACE"] = str(out / "routes.bin")
    cmd = [cfg["exe"], "--serve", *args]
    with open(cfg["exe"], "rb") as binary:
        exe_sha256 = hashlib.file_digest(binary, "sha256").hexdigest()
    metadata = {"command": cmd, "cwd": cfg.get("cwd"), "prefix_tokens": len(prefix),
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
            for rnd, kind, mode, a_ids, b_ids in cases(prefix, tails, a.rounds):
                engine.request([marker], 0)
                if mode == "continued":
                    engine.request(a_ids, 0)
                    ids, expected = a_ids + b_ids, len(a_ids)
                elif mode == "fresh_full": ids, expected = a_ids + b_ids, 0
                else: ids, expected = b_ids, 0
                stderr.flush()
                stderr_start = (out / "engine.stderr").stat().st_size
                result = engine.request(ids, expected)
                stderr.flush()
                result.update(round=rnd, content=kind, mode=mode)
                result.update(stderr_start=stderr_start, stderr_end=(out / "engine.stderr").stat().st_size)
                records.write(json.dumps(result) + "\n")
                records.flush()
                print(f"round {rnd} {kind} {mode}: {result['prompt_ms']:.1f} ms, reused {result['reused']}", flush=True)
        finally:
            if engine is not None: engine.close()
    rows = [json.loads(x) for x in (out / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = {}
    for kind in tails:
        for mode in ("fresh_tail", "continued", "fresh_full"):
            vals = [r["prompt_ms"] for r in rows if r["content"] == kind and r["mode"] == mode]
            summary[f"{kind}/{mode}"] = {"prompt_ms": vals, "median_ms": statistics.median(vals)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Results: {out}\nFull A+B timing is not a tail-only measurement.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
