#!/usr/bin/env python3
"""Opt-in real-worker MiMo DFlash HTTP smoke test; requires GPU, local weights and disk space.

Examples (use a fresh directory on SSD; the script never edits the starting config):
    python tools/test_mimo_dflash_hardware.py --config strata-mimo.json --dflash D:/models/dflash.gguf --output D:/df-check --mode semantic
    python tools/test_mimo_dflash_hardware.py --config strata-mimo.json --dflash D:/models/dflash.gguf --output D:/df-check --mode prompt-end

Only one native worker is loaded at a time. To test 75K+, increase --padding-lines after checking the
actual prompt token count and leave enough --max-context in the launch config. For true target parity
with normalized expert placement, add --no-gpu-experts to a *separate* single-worker input config
and remove dependent exchange flags; otherwise even greedy ties can differ with different VRAM residency.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import shutil
from pathlib import Path
import sys
import tempfile
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import server as S  # noqa: E402
from serve.model_artifacts import arg  # noqa: E402


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def without(args, booleans, values):
    out = []
    i = 0
    while i < len(args):
        a = args[i]
        if a in values:
            require(i + 1 < len(args), f"missing value for {a}")
            i += 2
        else:
            if a not in booleans:
                out.append(a)
            i += 1
    return out


def isolated_config(cfg, directory, mode, dflash):
    c = dict(cfg)
    effective = S.learned_profile_args(cfg, list(cfg["args"]))
    profile = arg(effective, "--expert-profile")
    opts = without(effective, {"--no-draft"}, {
        "--draft-model", "--mimo-dflash", "--window", "--lookup", "--session-dir", "--session-max-mib",
        "--expert-profile", "--expert-profile-save", "--expert-profile-save-every", "--prompt-cache",
    })
    park = directory / ("park-dflash" if dflash else "park-plain")
    park.mkdir(exist_ok=True)
    opts += ["--lookup", "0", "--prompt-cache", "6", "--window", "8" if dflash else "1",
             "--session-dir", str(park), "--session-max-mib", "8192"]
    opts += ["--mimo-dflash", str(dflash)] if dflash else ["--no-draft"]
    # Keep production model/backend args, but do not write to the user's launcher, learned profiles or caches.
    c.pop("expert_profile_save", None)
    c.pop("expert_profile_save_every", None)
    if profile:
        c["_smoke_expert_profile"] = str((Path(cfg.get("cwd") or ".") / profile).resolve())
    c.update(args=opts, log=str(directory / ("dflash.log" if dflash else "plain.log")), checkpoint_mode=mode,
             warm_start=False, idle_unload_s=None, preserve_thinking=False, reasoning_effort="none", answer_room=False,
             reasoning_close_retry=False, reasoning_loop_recovery=False, drop_oldest=False, truncate_middle=False)
    return c


@contextlib.contextmanager
def running(cfg, directory, dflash, timeout):
    tokdir = Path(cfg["tokenizer"])
    tok = S.load_tokenizer(tokdir)
    require(tok is not None, f"missing tokenizer at {tokdir}")
    template = tokdir / "chat_template.jinja"
    run = dict(cfg)
    source_profile = run.pop("_smoke_expert_profile", None)
    if source_profile and Path(source_profile).is_file():
        with tempfile.NamedTemporaryFile(prefix="profile-", suffix=".bin", dir=directory, delete=False) as out:
            profile = Path(out.name)
        shutil.copyfile(source_profile, profile)
        run["args"] = [*run["args"], "--expert-profile", str(profile)]
    engine, vision, defaults, effort, _ = S.start_model(run, tok)
    http = None
    try:
        require(engine.info.get("speculation") == ("dflash" if dflash else None), "worker negotiates wrong speculation mode")
        require(not engine.batch, "test needs the solo worker")
        s = S.Service(engine, tok, S.ChatTemplate(template if template.exists() else ROOT / "serve/chat_template.jinja"),
                      model_name="mimo-dflash-check", vision=vision, sampling_defaults=defaults)
        s.effort_end = bool(effort)
        s.apply_settings(S.model_settings(cfg, {}))
        s.slot_save_path = str(directory)
        s.slot_save_auto = False  # isolate manual persistence/restore; opt-in automatic server tests cover the index
        g = engine.generate
        native_calls = []
        saved_marks = []
        session_file = engine.session_file

        def observe_session(action, *args, **kwargs):
            info = session_file(action, *args, **kwargs)
            if action == "save":
                saved_marks[:] = info.get("checkpoints") or []
            return info

        engine.session_file = observe_session

        def observe(ids, *args, **kwargs):
            # Observe the real T lines without changing the engine or parser.
            emitted = []
            native_calls.append((list(ids), emitted))
            for token in g(ids, *args, **kwargs):
                if token is not None:
                    emitted.append(token)
                yield token

        engine.generate = observe
        http = S.serve(s, port=0)
        base = f"http://127.0.0.1:{http.server_address[1]}"

        def post(path, body):
            req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return r.status, json.load(r)
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.load(e)

        def chat(h, n, checkpoint=True):
            native_calls.clear()
            code, r = post("/v1/chat/completions", {"model": s.model, "messages": h, "max_tokens": n,
                           "temperature": 0, "seed": 74208, "stream": False, "strata_checkpoint": checkpoint,
                           "chat_template_kwargs": {"enable_thinking": False}})
            require(code == 200 and len(native_calls) == 1, f"HTTP chat {code}, {len(native_calls)} native turns: {r}")
            prompt, tokens = native_calls[0]
            require(tokens and r["choices"][0]["finish_reason"] in ("stop", "length"), f"chat did not finish: {r}")
            metrics = {k: engine.last.get(k, 0) for k in ("drafts_offered", "drafts_accepted", "reused")}
            print(json.dumps({"mode": cfg["checkpoint_mode"], "dflash": bool(dflash), "tokens": len(prompt),
                              "output": len(tokens), **metrics}), flush=True)
            return prompt, tokens, metrics, r["choices"][0]["message"]

        def slot(action, name, incompatible=False):
            code, r = post(f"/slots/0?action={action}", {"filename": name})
            if incompatible:
                require(code == 409 and r["error"].get("kind") == "incompatible" and engine.alive(),
                        f"wrong mode restore was not safely rejected: {code} {r}")
            else:
                require(code == 200, f"HTTP {action} {code}: {r}")
                require(r.get("n_saved" if action == "save" else "n_restored", 0) > 0, f"empty checkpoint: {r}")
                return list(saved_marks) if action == "save" else r["n_restored"]

        yield chat, slot
    finally:
        try:
            if http is not None:
                http.shutdown()
                http.server_close()
        finally:
            engine.close()  # wait for the real worker and its resident memory to go away


def history(padding):
    h = [{"role": "system", "content": "You write technical explanations and complete code examples."}]
    h += [{"role": "user", "content": "Notes for this conversation:\n" + "\n".join(
        f"row {i}: verify then append one item into the working queue" for i in range(padding))},
          {"role": "assistant", "content": "The notes specify an ordered queue. I have read them."}]
    for i in range(6):
        h += [{"role": "user", "content": f"Confirm intermediate example {i}."},
              {"role": "assistant", "content": f"Example {i} handles exactly one item."}]
    h += [{"role": "user", "content": "Now write a Python iterable merge, explain termination, and show three unit tests."}]
    return h


def lcp(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--dflash", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path, help="existing directory with room for multiple checkpoints")
    p.add_argument("--mode", choices=("semantic", "prompt-end"), default="semantic")
    p.add_argument("--padding-lines", type=int, default=128)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--timeout", type=float, default=900)
    a = p.parse_args()
    require(a.padding_lines >= 0 and a.max_new >= 16 and a.timeout > 0, "invalid smoke-test bounds")
    base = S.run_config(a.config)
    directory = Path(tempfile.mkdtemp(prefix="mimo-dflash-", dir=a.output.resolve()))
    print(f"Test checkpoints and worker logs: {directory}", flush=True)
    old_cfg = isolated_config(base, directory, a.mode, None)
    new_cfg = isolated_config(base, directory, a.mode, a.dflash.resolve())
    require(not S.layer_split_of(new_cfg), "smoke test requires one GPU")
    h = history(a.padding_lines)
    # Prime P5 on a real HTTP turn before the first full history. The edit is at a later user turn,
    # so P5 is eligible rather than being cut by the edit. Preserve the authored reply as history.
    prime = h[:12]
    require(sum(x["role"] == "assistant" for x in prime) == 5 and prime[-1]["role"] == "user", "bad P5 fixture")
    with running(old_cfg, directory, False, a.timeout) as (chat, slot):
        primed = chat(prime, 24)
        msg = primed[3]
        h[len(prime)] = {k: msg[k] for k in ("role", "content", "reasoning_content") if k in msg and msg[k] is not None}
        baseline = chat(h, a.max_new)
        plain_marks = slot("save", "plain.bin")
        edit = [dict(x) for x in h]
        edit[-3]["content"] = "Replace this earlier user turn. Confirm the lock-free version of the queue."
        edited_baseline = chat(edit, a.max_new)
    with running(new_cfg, directory, True, a.timeout) as (chat, slot):
        prime_df = chat(prime, 24)
        draft = chat(h, a.max_new)
        require(draft[1] == baseline[1], "DFlash target greedy ids differ from target-only; see worker logs")
        require(0 < draft[2]["drafts_accepted"] < draft[2]["drafts_offered"],
                "workload did not exercise both acceptance and rejection; increase --max-new")
        marks = slot("save", "dflash.bin")
        if a.mode == "prompt-end":
            f1 = len(prime_df[0]) - 1
            require(prime_df[0][:f1] == draft[0][:f1] and f1 in marks,
                    f"expected frozen P5={f1} in native SAVE inventory {marks}")
        slot("restore", "plain.bin", incompatible=True)
        edited_live = chat(edit, a.max_new)
        common = lcp(draft[0], edited_live[0])
        expected = max((x for x in marks if x <= common), default=0)
        require(expected >= len(draft[0]) // 2, f"expected substantial pre-edit anchor, got {expected} in {marks}")
        require(edited_live[2]["reused"] == expected, f"edit reused {edited_live[2]['reused']}, expected {expected}")
        require(expected == max((x for x in plain_marks if x <= common), default=0) == edited_baseline[2]["reused"],
                "DFlash reused a different checkpoint from the same-policy plain worker")
        require(edited_live[1] == edited_baseline[1], "live edit deviates from target-only ids")
    with running(new_cfg, directory, True, a.timeout) as (chat, slot):
        slot("restore", "dflash.bin")
        edited_cold = chat(edit, a.max_new)
        require(edited_cold[1] == edited_live[1], "restart changed edited target greedy ids")
        require(edited_cold[2]["reused"] == expected, f"cold edit reused {edited_cold[2]['reused']}, expected {expected}")
        one_shot = chat(edit, a.max_new, checkpoint=False)
        require(one_shot[1] == edited_cold[1], "one-shot changed answer after restart")
    print("PASS: real MiMo greedy ids, observed draft acceptance and rejection, safe wrong-mode restore, live and cold edit and one-shot.")


if __name__ == "__main__":
    main()
