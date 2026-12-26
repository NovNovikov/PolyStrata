"""Real /v1/chat/completions, server renderer, and line-protocol transport.

A tiny synthetic backend models a 64-token SWA ring, draft state, and
process-independent snapshots. It tests routing, exact semantic boundaries
and user-facing counters; GPU byte layout/precision require the native gate.
"""
from __future__ import annotations

import base64
import contextlib
import copy
import http.server
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

TERMINAL = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TERMINAL), str(TERMINAL / "tools")]
from serve import muse_kind
from serve.server import ByteTokenizer, ChatTemplate, Service, StrataEngine, make_handler

TEMPLATE = (
    "{% for m in messages %}[{{ m.role }}]{{ m.content }}[/]"
    "{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}"
)

SYNTHETIC = r'''
import hashlib
import json
from pathlib import Path
import sys

log, directory, cap = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
directory.mkdir(exist_ok=True)
print("INFO arch=muse-glimmer batch_slots=1 prefix_cache=1 images=1 muse_checkpoints=" + cap, flush=True)
print("READY 16384 stop", flush=True)

window = 64
live = []
live_floor = 0

def step(h, v):
    return ((16777619 * h) ^ (v + 1)) & 0xFFFFFFFF

def prefix_state(ids):
    a, d = 7, 17
    for v in ids:
        a = step(a, v)
        d = step(d, 197 - v)
    return [a, d, ids[-window:]]

def key(ids):
    return hashlib.sha256(bytes(ids)).hexdigest()

for line in sys.stdin:
    f = line.split()
    if not f or f[0] == "QUIT":
        break
    if f[0] == "STOP":
        continue
    if f[0] != "GEN":
        print("ERR unexpected command", flush=True)
        continue
    n = int(f[1])
    ids = list(map(int, f[-1].split(",")))
    opts = dict(x.split("=", 1) for x in f[2:-1])
    cached, disk = 0, False
    if opts.get("cache_prompt") != "0":
        for x, y in zip(live, ids[:-1]):
            if x != y:
                break
            cached += 1
        if max(0, cached + 1 - window) < live_floor:
            cached = 0
    state = prefix_state(ids[:cached])
    marks = opts.get("mck")
    if marks:
        for path in sorted(directory.glob("*.json"), key=lambda p: int(p.name.split("-")[0]), reverse=True):
            depth = int(path.name.split("-")[0])
            if not cached < depth < len(ids) or path.stem.split("-")[1] != key(ids[:depth]):
                continue
            saved_ids, saved_state = json.loads(path.read_text())
            if saved_ids == ids[:depth]:
                cached, disk, state = depth, True, saved_state
                break
        if marks != "read":
            for depth in map(int, marks.split(",")):
                p = directory / (str(depth) + "-" + key(ids[:depth]) + ".json")
                if not p.exists() and (depth >= cached or max(0, depth + 1 - window) >= live_floor):
                    p.write_text(json.dumps((ids[:depth], prefix_state(ids[:depth]))))
    with log.open("a") as out:
        out.write(json.dumps({"ids": ids, "options": opts, "cached": cached, "disk": disk}) + "\n")
    if cached:
        print(f"RESUME {cached}")
    print("CKPTIO")
    print(f"PP {len(ids)} {len(ids)} 1 1")
    a, d, ring = state
    for v in ids[cached:]:
        a, d, ring = step(a, v), step(d, 197-v), (ring + [v])[-window:]
    generated = []
    for _ in range(n):
        v = 97 + ((a ^ (d >> 13) ^ sum(ring)) % 26)
        generated.append(v)
        print(f"T {v}")
        a, d, ring = step(a, v), step(d, 197-v), (ring + [v])[-window:]
    live = ids + generated[:-1]
    live_floor = max(0, len(live) - (window + 32))
    print(f"DONE {n} {len(ids)} 1 1 length 0 0 {cached}", flush=True)
'''


def message(role, content):
    return dict(role=role, content=content)


def rendered_prefix(messages):
    return "".join(f"[{m['role']}]{m['content']}[/]" for m in messages).encode()


class MuseLaunchTest(unittest.TestCase):
    def test_explicit_config_and_override(self):
        cfg = {"args": ["--model", "m.gguf", "--muse-checkpoint-mib", "12"],
               "muse_checkpoints": {"directory": "cache with spaces", "max_mib": 34, "max_files": 5}}
        self.assertEqual(muse_kind.engine_args(cfg), [
            "--muse-checkpoint-dir", "cache with spaces", "--muse-checkpoint-count", "5",
            "--model", "m.gguf", "--muse-checkpoint-mib", "12",
        ])
        for cache in [True, {}, {"directory": "x", "max_files": -1}, {"directory": "x", "max_mib": True}]:
            with self.subTest(cache=cache), self.assertRaises(ValueError):
                muse_kind.engine_args({"args": [], "muse_checkpoints": cache})


@unittest.skipIf(os.name == "nt", "synthetic line engine uses POSIX shebang")
class MuseCheckpointHTTP(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        template = self.root / "template.jinja"
        template.write_text(TEMPLATE)
        self.template = ChatTemplate(template)
        self.bin = self.root / "strata-glimmer"
        self.bin.write_text("#!" + sys.executable + "\n" + SYNTHETIC)
        self.bin.chmod(0o700)
        self.log = self.root / "wire"
        self.directory = self.root / "persist"
        self.history = [message("system", "you are a helpful simulator " * 12)]
        for i in range(11):
            self.history += [message("user", f"query {i} " * 30), message("assistant", f"response {i} " * 30)]
        self.seed = self.history + [message("user", "original " * 12)]
        self.edited = self.history + [message("user", "edited " * 12)]
        self.last = len(rendered_prefix(self.history))
        self.sys = len(rendered_prefix(self.history[:1]))

    @contextlib.contextmanager
    def server(self, capability="1"):
        engine = StrataEngine(str(self.bin), [str(self.log), str(self.directory), capability], cwd=str(self.root))
        svc = Service(engine, ByteTokenizer(), self.template, model_name="muse-glimmer")
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
        srv.daemon_threads = True
        thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": .025}, daemon=True)
        self.url = f"http://127.0.0.1:{srv.server_port}"
        thread.start()
        try:
            yield
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(3)
            engine.close()

    def post(self, path, body):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as result:
            return json.load(result)

    def chat(self, messages, n=5, **kwargs):
        result = self.post("/v1/chat/completions", {
            "model": "muse-glimmer", "messages": messages, "max_tokens": n,
            "temperature": 0.0, "conv_id": "", "chat_template_kwargs": {"enable_thinking": False}, **kwargs,
        })
        lines = [json.loads(line) for line in self.log.read_text().splitlines()]
        cached = result["usage"]["prompt_tokens_details"]["cached_tokens"]
        self.assertEqual(cached, lines[-1]["cached"])
        return result["choices"][0]["message"]["content"], cached, lines[-1]

    def depths(self):
        return sorted(int(p.name.split("-")[0]) for p in self.directory.glob("*.json"))

    def test_s_f1_f2_l_and_long_reply_last_user_edit_across_restart(self):
        with self.server():
            response, cached, call = self.chat(self.seed, 2120)  # exceeds a real Muse SWA window (2048)
            self.assertEqual(len(response), 2120)
            self.assertEqual(cached, 0)
            self.assertGreater(self.last, 5500)
            expected = [len(call["ids"]) - 1, self.last, self.sys,
                        len(rendered_prefix(self.history[:21])), len(rendered_prefix(self.history[:11]))]
            self.assertEqual(call["options"]["mck"], ",".join(map(str, expected)))
            self.assertEqual(self.depths(), sorted(expected))
            edited, n, call = self.chat(self.edited)
            self.assertTrue(call["disk"])
            self.assertEqual(n, self.last)
            self.assertEqual(len(call["ids"]) - n, len(rendered_prefix(self.edited[-1:])) + len("[assistant]"))
        with self.server():
            cold_tip, n, call = self.chat(self.seed)
            self.assertTrue(call["disk"])
            self.assertEqual(n, expected[0])
            self.assertEqual(cold_tip, response[:5])
        with self.server():
            cold, n, call = self.chat(self.edited, cache_prompt=False)
            self.assertEqual(n, 0)
            self.assertEqual(cold, edited)
            self.assertEqual(call["options"]["cache_prompt"], "0")
            self.assertNotIn("mck", call["options"])

    def test_branches_swipe_continuation_append_and_no_save(self):
        with self.server():
            initial, _, first = self.chat(self.seed)
            same, n, call = self.chat(self.seed)
            self.assertFalse(call["disk"])
            self.assertEqual(n, len(first["ids"]) - 1)
            self.assertEqual(same, initial)
            append = self.seed + [message("assistant", initial), message("user", "new turn " * 15)]
            _, n, call = self.chat(append)
            self.assertGreaterEqual(n, len(first["ids"]))
            self.assertFalse(call["disk"])
            old = self.depths()
            before = len(call["ids"])
            partial = append + [message("assistant", "a stopped reply")]
            _, n, call = self.chat(partial, continue_final_message=True, strata_checkpoint=False)
            self.assertEqual(call["options"]["mck"], "read")
            self.assertEqual(self.depths(), old)
            self.assertGreater(n, before - len("[assistant]") - 4)
        # Replacing an older milestone's reply falls back to the previous
        # exact milestone rather than reopening an incompatible longer file.
        branch = copy.deepcopy(self.seed)
        branch[20]["content"] = "very different assistant"
        with self.server():
            _, n, call = self.chat(branch)
            self.assertTrue(call["disk"])
            self.assertEqual(n, len(rendered_prefix(self.history[:11])))

    def test_vision_input_bypasses_semantic_wire(self):
        # A plain 1x1 24-bit BMP, encoded as input data, so no remote fetch.
        import struct
        bmp = (b"BM" + struct.pack("<IHHI", 58, 0, 0, 54)
               + struct.pack("<IiiHHIIiiII", 40, 1, 1, 1, 24, 0, 4, 0, 0, 0, 0)
               + b"\0\0\0\0")
        # Produce a supported inline PNG for the actual OpenAI request normalizer.
        import io
        from PIL import Image
        f = io.BytesIO()
        Image.open(io.BytesIO(bmp)).save(f, format="PNG")
        source = "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()
        with self.server():
            _, _, call = self.chat([message("user", [{"type": "text", "text": "image please"},
                                                     {"type": "image_url", "image_url": {"url": source}}])])
            self.assertIn("image", call["options"])
            self.assertNotIn("mck", call["options"])
            self.assertEqual(self.depths(), [])

    def test_legacy_and_manual_slot_bypass(self):
        with self.server("0"):
            _, _, call = self.chat(self.seed, _muse_checkpoint_plan=[500])
            self.assertNotIn("mck", call["options"])
            self.assertEqual(self.depths(), [])
            with self.assertRaises(urllib.error.HTTPError) as err:
                self.post("/slots/0?action=save", {"filename": "should-not-exist"})
            self.assertEqual(err.exception.code, 501)
            self.assertIn(b"automatic semantic checkpoints", err.exception.read())
            self.chat(self.seed)  # unsupported endpoint did not poison the engine


@unittest.skipUnless(os.environ.get("POLY_MUSE_CHECKPOINT_NATIVE_ARGV"),
                     "requires a dedicated CUDA device and Muse GGUF")
class MuseCheckpointNative(unittest.TestCase):
    def test_paired_kv_restore_and_greedy_token_parity(self):
        # Run separately with plain and DFlash GGUF args, not on a full GPU
        # alongside someone's loaded model; use absolute files, 8192+ context.
        argv = json.loads(os.environ["POLY_MUSE_CHECKPOINT_NATIVE_ARGV"])
        self.assertIsInstance(argv, list)
        self.assertTrue(argv and all(isinstance(a, str) and a for a in argv))
        self.assertTrue(Path(argv[0]).is_absolute())
        forbidden = {"--serve", "--parallel", "--batch", "--kv-spill-dir", "--muse-checkpoint-dir",
                     "--muse-checkpoint-mib", "--muse-checkpoint-count", "--mmproj"}
        self.assertFalse(forbidden & {a.partition("=")[0] for a in argv[1:]})
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache = root / "cache"
            log = root / "native.log"

            @contextlib.contextmanager
            def engine():
                eng = StrataEngine(argv[0], argv[1:] + ["--muse-checkpoint-dir", str(cache)],
                                   cwd=td, log=str(log))
                try:
                    self.assertTrue(muse_kind.semantic_capable(eng))
                    self.assertGreaterEqual(eng.max_context, 8192)
                    eng.silence_s = 180.0
                    yield eng
                finally:
                    eng.close()

            def request(eng, ids, depth=None, cache_prompt=True, count=4):
                cancel = threading.Event()
                cancel._muse_checkpoint_plan = None if depth is None else (ids, depth)
                result = [t for t in eng.generate(ids, count, {"temperature": 0.0, "seed": 11,
                                                                  "cache_prompt": cache_prompt}, cancel)
                          if t is not None]
                self.assertTrue(result)
                self.assertIn(eng.last.get("finish"), ("length", "stop"))
                return result, eng.reused

            # Exact message-boundary positions as in the wire contract:
            # L=4331, S=311, historical=1907, P=4599. L crosses the SWA size.
            original = [40 + i % 227 for i in range(4600)]
            altern = original[:4331] + [501 + i % 83 for i in range(269)]
            marks = (4599, 4331, 311, 1907)
            with engine() as eng:
                request(eng, original, marks)
                # A separate unrelated request overwrites the live SWA ring
                # even if the native model chooses EOS before a long answer.
                request(eng, [3001 + i % 71 for i in range(5100)], cache_prompt=False, count=1)
                restored, n = request(eng, altern, (), count=16)
                self.assertEqual(n, 4331)
                oracle, n = request(eng, altern, cache_prompt=False, count=16)
                self.assertEqual(n, 0)
                self.assertEqual(restored, oracle)
            with engine() as eng:
                self.assertEqual(request(eng, altern, (), count=16), (oracle, 4331))


if __name__ == "__main__":
    unittest.main()
