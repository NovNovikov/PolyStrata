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
    "{% for m in messages %}[{{ m.role }}]"
    "{% if m.content is string %}{{ m.content }}"
    "{% else %}{% for p in m.content %}"
    "{% if p.type == 'image' %}<|img_start|><|patch|><|img_end|>"
    "{% elif p.type == 'text' %}{{ p.text }}{% endif %}"
    "{% endfor %}{% endif %}[/]"
    "{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}"
)


class MuseTokenizer(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<|img_start|>", "<|patch|>", "<|img_end|>"]

    def encode_marked(self, text, parse_special=False, plain=()):
        ids, marks = super().encode_marked(text, parse_special, plain)
        mapping = {262: 200080, 263: 200092, 264: 200081}
        return [mapping.get(i, i) for i in ids], marks


def png_bytes(rgb):
    import io
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (16, 16), rgb).save(out, "PNG")
    return out.getvalue()


def picture(rgb):
    return {"type": "image_url", "image_url": {
        "url": "data:image/png;base64," + base64.b64encode(png_bytes(rgb)).decode()}}

def oversized_png16(path):
    # Valid 4096x3072 RGB16 PNG (<16 MP), uncompressed IDAT >64 MiB.
    # Stream its rows/chunks so test generation itself needs little RAM.
    import struct
    import zlib
    def chunk(out, kind, body):
        out.write(struct.pack(">I", len(body)))
        out.write(kind)
        out.write(body)
        out.write(struct.pack(">I", zlib.crc32(body, zlib.crc32(kind))))
    with path.open("wb") as out:
        out.write(b"\x89PNG\r\n\x1a\n")
        chunk(out, b"IHDR", struct.pack(">IIBBBBB", 4096, 3072, 16, 2, 0, 0, 0))
        c = zlib.compressobj(0)
        row = b"\0" * (4096 * 6 + 1)
        for _ in range(3072):
            data = c.compress(row)
            if data:
                chunk(out, b"IDAT", data)
        chunk(out, b"IDAT", c.flush())
        chunk(out, b"IEND", b"")


SYNTHETIC = r'''
import hashlib
import json
from pathlib import Path
import struct
import sys
import urllib.parse

log, directory, cap, vision_cap = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
directory.mkdir(exist_ok=True)
print("INFO arch=muse-glimmer batch_slots=1 prefix_cache=1 images=1 muse_checkpoints=" + cap
      + " muse_vision_checkpoints=" + vision_cap
      + " lora=" + str(sys.argv.count("--lora") + sys.argv.count("--lora-scaled")), flush=True)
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
    return hashlib.sha256(struct.pack("<" + "i" * len(ids), *ids)).hexdigest()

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
    wire_ids = list(map(int, f[-1].split(",")))
    pairs = [x.split("=", 1) for x in f[2:-1]]
    opts = dict(pairs)
    paths = [urllib.parse.unquote(v) for k, v in pairs if k == "image"]
    ids, depth_map, image_starts = [], [0], []
    for t in wire_ids:
        if t == 200092 and paths:
            src = Path(paths[len(image_starts)]).read_bytes()
            # Deterministic toy projected rows, carrying the picture's raw
            # identity. A substituted image keeps the wire ids and length.
            block = hashlib.sha256(src).digest()
            image_starts.append(len(ids))
            ids += [-(int.from_bytes(hashlib.sha256(block + bytes([i])).digest()[:3], "little") + 1)
                    for i in range(64)]
        else:
            ids.append(t)
        depth_map.append(len(ids))
    cached, disk = 0, False
    # Match the native bounded-source preparation and legacy fallback.
    oversized = any(Path(path).stat().st_size > (64 << 20) for path in paths)
    marks = None if oversized else opts.get("mck")
    if opts.get("cache_prompt") != "0" and (not paths or marks):
        for x, y in zip(live, ids[:-1]):
            if x != y:
                break
            cached += 1
        if max(0, cached + 1 - window) < live_floor:
            cached = 0
    for start in image_starts:
        if start < cached < start + 64:
            cached = start
    state = prefix_state(ids[:cached])
    expanded_marks = [] if marks in (None, "read") else [
        len(ids) - 1 if n == len(wire_ids) - 1 else depth_map[n] for n in map(int, marks.split(","))]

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
            for depth in expanded_marks:
                p = directory / (str(depth) + "-" + key(ids[:depth]) + ".json")
                if not p.exists() and (depth >= cached or max(0, depth + 1 - window) >= live_floor):
                    p.write_text(json.dumps((ids[:depth], prefix_state(ids[:depth]))))
    with log.open("a") as out:
        out.write(json.dumps({"ids": ids, "wire_ids": wire_ids, "options": opts, "cached": cached,
                              "disk": disk, "expanded_marks": expanded_marks,
                              "paths": paths, "image_starts": image_starts, "oversized": oversized}) + "\n")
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
    live = [] if paths and not marks else ids + generated[:-1]
    live_floor = max(0, len(live) - (window + 32))
    print(f"DONE {n} {len(ids)} 1 1 length 0 0 {cached}", flush=True)
'''


def message(role, content):
    return dict(role=role, content=content)


def rendered_prefix(messages):
    return "".join(f"[{m['role']}]{m['content']}[/]" for m in messages).encode()


class MuseLaunchTest(unittest.TestCase):
    def test_ordered_lora_stack_applies_config_and_manual_edits(self):
        stack=["--lora","A.gguf","--lora-scale","0.5",
               "--lora-scaled","B.gguf:-0.25","--lora","C.gguf"]
        base=["--model","m.gguf"]
        cfg={"args":base+stack,"args_written":base,"user_args":["--lora","old.gguf"]}
        self.assertEqual(muse_kind.engine_args(cfg),base+stack)
        cfg={"args":base,"user_args":stack}
        self.assertEqual(muse_kind.engine_args(cfg),base+stack)
        cfg={"args":base,"args_written":base+stack,"user_args":stack}
        self.assertEqual(muse_kind.engine_args(cfg),base)

    def test_settings_and_setup_keep_mixed_lora_sequence(self):
        from serve import runconfig, server
        from strata_control import user_args
        import setup
        stack=["--lora","A.gguf","--lora-scale","0.5",
               "--lora-scaled","B.gguf:-0.25","--lora","C.gguf"]
        base=["--model","m.gguf"]
        def only_lora(args):
            return user_args.flat([g for g in user_args.groups(args)
                                   if user_args.flag_of(g) in user_args.MUSE_LORA_FLAGS])
        for old in (
            {"arch":"muse-glimmer","args":base+stack},   # legacy
            {"arch":"muse-glimmer","args":base+stack,"args_written":base}, # hand edit
            {"arch":"muse-glimmer","args":base+stack,"args_written":base+stack,"user_args":stack},
        ):
            with self.subTest(old=old):
                cfg,_=runconfig.apply(old,{"vram_reserve_mib":1000})
                self.assertEqual(only_lora(cfg["user_args"]),stack)
                self.assertEqual(only_lora(server.engine_args(cfg)),stack)
                fresh={"arch":"muse-glimmer","args":base+["--max-context","4096"]}
                setup.carry_user_args(cfg,fresh,["--vram-reserve-mib","1200"])
                self.assertEqual(only_lora(fresh["user_args"]),stack)
                self.assertEqual(only_lora(fresh["args"]),stack)
                self.assertEqual(only_lora(server.engine_args(fresh)),stack)
                # Subsequent app/settings rewrite also preserves the entire stack.
                user_args.apply(fresh)
                self.assertEqual(only_lora(fresh["args"]),stack)
                # Removing the stack from the generated args is a real removal.
                fresh["args"]=base
                self.assertEqual(only_lora(server.engine_args(fresh)),[])
        old={"arch":"muse-glimmer","args":base+stack}
        fresh={"arch":"muse-glimmer","args":base}
        explicit=["--lora-scaled","E.gguf:0.1","--lora","F.gguf","--lora-scale","-0.8"]
        setup.carry_user_args(old,fresh,explicit)
        self.assertEqual(only_lora(server.engine_args(fresh)),explicit)

    def test_actual_repeated_launch_preserves_order_and_manual_clear(self):
        from serve import server
        from strata_control import arg_layers, tune_knobs, user_args
        from strata_cli.launch import runner, settings
        stack=["--lora","A.gguf","--lora-scale","0.5",
               "--lora-scaled","B.gguf:-0.25","--lora","C.gguf"]
        base={"arch":"muse-glimmer","exe":"component:strata-glimmer",
              "args":["--model","Muse-Glimmer.gguf","--ctx","4096"]+stack,
              "user_args":stack}
        user_args.stamp(base,stack)
        def st(cfg):
            arg_layers.stamp(cfg)
            user_args.stamp(cfg)
            return cfg
        def derive(prev=None,extra=None):
            return st(runner.derive_config(copy.deepcopy(base),
                      settings.LaunchSettings(family="glimmer", extra=extra or {}),
                      bool_flags=tune_knobs.BOOL_FLAGS, prev=prev))
        def actual(cfg):
            return arg_layers._lora_stack(server.engine_args(cfg))
        first=derive()
        self.assertEqual(actual(first),stack)
        second=derive(first)
        self.assertEqual(actual(second),stack)
        edited=copy.deepcopy(second)
        edited["args"]=arg_layers._without_lora(edited["args"])
        cleared=derive(edited)
        self.assertEqual(actual(cleared),[])
        self.assertEqual(actual(derive(cleared)),[])
        # A manually added new stack overrides a previous suppression.
        edited=copy.deepcopy(cleared)
        replacement=["--lora","NEW.gguf","--lora-scale","-0.8"]
        edited["args"]+=replacement
        self.assertEqual(actual(derive(edited)),replacement)
        # Explicit launches are temporary choices and replace ALL adapter
        # flags as a group rather than attaching a scale to an old adapter.
        temporary=derive(second,{"--lora":"N.gguf","--lora-scale":"0.4"})
        self.assertEqual(actual(temporary),["--lora","N.gguf","--lora-scale","0.4"])
        self.assertEqual(actual(derive(temporary)),stack)
        off=derive(second,{"--lora":"off"})
        self.assertEqual(actual(off),[])
        self.assertEqual(actual(derive(off)),stack)
        with self.assertRaises(ValueError):
            derive(second,{"--lora-scale":"0.3"})
        with self.assertRaises(ValueError):
            derive(second,{"--lora-scale":"0.3","--lora":"N.gguf"})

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
    def server(self, capability="1", vision_cap="1", extra=()):
        args = muse_kind.engine_args({"args":[str(self.log),str(self.directory),capability,vision_cap,*extra]})
        engine = StrataEngine(str(self.bin), args, cwd=str(self.root))
        svc = Service(engine, MuseTokenizer(), self.template, model_name="muse-glimmer")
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
        self.assertEqual(result["usage"]["prompt_tokens"], len(lines[-1]["ids"]))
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

    def image_chat(self):
        messages = copy.deepcopy(self.seed)
        for i, rgb in ((1, (233, 17, 69)), (13, (23, 202, 71))):
            messages[i]["content"] = [{"type": "text", "text": messages[i]["content"]}, picture(rgb)]
        return messages

    def test_vision_edit_swipe_append_and_restart(self):
        seed = self.image_chat()
        with self.server():
            response, n, first = self.chat(seed, 2120)
            self.assertEqual(n, 0)
            self.assertEqual(len(response), 2120)
            expected = [len(first["ids"]) - 1, self.last + 2 * 66, self.sys,
                        len(rendered_prefix(self.history[:21])) + 2 * 66,
                        len(rendered_prefix(self.history[:11])) + 66]
            self.assertEqual(first["expanded_marks"], expected)
            self.assertEqual(first["wire_ids"].count(200092), 2)
            self.assertEqual(self.depths(), sorted(expected))
            edited = copy.deepcopy(seed)
            edited[-1]["content"] = "edit last message after visual history"
            result, n, call = self.chat(edited)
            self.assertTrue(call["disk"])
            self.assertEqual(n, expected[1])
            self.assertNotEqual(first["paths"], call["paths"])
        with self.server():
            same, n, call = self.chat(seed)
            self.assertTrue(call["disk"])
            self.assertEqual(n, expected[0])
            self.assertEqual(same, response[:5])
            new_turn = seed + [message("assistant", response[:5]), message("user", "continue")]
            _, n, call = self.chat(new_turn)
            self.assertGreaterEqual(n, expected[0])
            self.assertFalse(call["disk"])
            old = self.depths()
            self.chat(new_turn + [message("assistant", "a stopped reply")],
                      continue_final_message=True, strata_checkpoint=False)
            self.assertEqual(self.depths(), old)
            same, n, call = self.chat(edited, cache_prompt=False)
            self.assertEqual(same, result)
            self.assertEqual(n, 0)
            self.assertNotIn("mck", call["options"])
            self.assertEqual(call["options"]["cache_prompt"], "0")

    def test_photo_replaced_removed_reordered_and_text(self):
        seed = self.image_chat()
        with self.server():
            _, _, first = self.chat(seed)
        old_depths = self.depths()
        changed = copy.deepcopy(seed)
        changed[13]["content"][1] = picture((42, 43, 44))
        removed = copy.deepcopy(seed)
        removed[13]["content"].pop()
        swapped = copy.deepcopy(seed)
        swapped[1]["content"][1], swapped[13]["content"][1] = swapped[13]["content"][1], swapped[1]["content"][1]
        inserted = copy.deepcopy(seed)
        inserted[13]["content"].insert(1, picture((42, 43, 44)))
        expected = [first["expanded_marks"][-1], first["expanded_marks"][-1], self.sys,
                    first["expanded_marks"][-1], self.sys]
        for messages, safe_depth in zip((changed, removed, swapped, inserted, self.seed), expected):
            with self.subTest(depth=safe_depth, images=messages != self.seed), self.server():
                answer, n, call = self.chat(messages, strata_checkpoint=False)
                self.assertEqual(call["options"]["mck"], "read")
                self.assertTrue(call["disk"])
                self.assertEqual(n, safe_depth)
                self.assertEqual(self.depths(), old_depths)
                cold, n, _ = self.chat(messages, cache_prompt=False)
                self.assertEqual(n, 0)
                self.assertEqual(answer, cold)

    def test_oversized_valid_local_png_preserves_legacy_inference(self):
        path = self.root / "large.png"
        oversized_png16(path)
        self.assertGreater(path.stat().st_size, 64 << 20)
        normal = self.image_chat()
        huge = copy.deepcopy(normal)
        huge[13]["content"][1] = {"type": "image_url", "image_url": {"url": str(path)}}
        with self.server():
            self.chat(normal)
            saved = self.depths()
            response, n, call = self.chat(huge)
            self.assertTrue(call["oversized"])
            self.assertIn("mck", call["options"])  # real server offered checkpoint; engine bypassed
            self.assertEqual(call["expanded_marks"], [])
            self.assertEqual(n, 0)
            self.assertFalse(call["disk"])
            self.assertEqual(self.depths(), saved)
            cold, n, _ = self.chat(huge, cache_prompt=False)
            self.assertEqual(cold, response)
            self.assertEqual(n, 0)
            _, n, call = self.chat(normal, strata_checkpoint=False)
            self.assertTrue(call["disk"])
            self.assertGreater(n, 0)
            self.assertEqual(self.depths(), saved)

    def test_old_vision_capability_does_not_send_marks(self):
        with self.server(vision_cap="0"):
            _, _, call = self.chat(self.image_chat())
            self.assertIn("image", call["options"])
            self.assertNotIn("mck", call["options"])
            self.assertEqual(self.depths(), [])

    def test_lora_startup_http_rejects_runtime_off(self):
        with self.server(extra=("--lora","test.gguf","--lora-scale","0.5",
                                "--lora-scaled","other.gguf:-0.2")):
            self.chat(self.seed)
            with self.assertRaises(urllib.error.HTTPError) as err:
                self.chat(self.seed,lora=False)
            self.assertEqual(err.exception.code,400)
            self.assertIn(b"fixed at startup",err.exception.read())
            self.chat(self.seed,lora=True)
        with self.server():
            self.chat(self.seed,lora=False)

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


@unittest.skipUnless(os.environ.get("POLY_MUSE_VISION_CHECKPOINT_NATIVE_ARGV"),
                     "requires a dedicated CUDA device, Muse GGUF and compatible mmproj")
class MuseVisionCheckpointNative(unittest.TestCase):
    def test_exact_image_and_paired_kv_restore(self):
        # Exercise the actual native GEN image path and compare model output,
        # not only the cached counter. Run plain and with the real DFlash GGUF.
        argv = json.loads(os.environ["POLY_MUSE_VISION_CHECKPOINT_NATIVE_ARGV"])
        self.assertIsInstance(argv, list)
        self.assertTrue(argv and all(isinstance(a, str) and a for a in argv))
        self.assertTrue(Path(argv[0]).is_absolute())
        keys = {a.partition("=")[0] for a in argv[1:]}
        self.assertIn("--mmproj", keys)
        self.assertFalse(keys & {"--serve", "--parallel", "--batch", "--kv-spill-dir",
                                "--muse-checkpoint-dir", "--muse-checkpoint-mib", "--muse-checkpoint-count",
                                "--image-cache-dir", "--image-cache-mib", "--image-cache-disk-mib"})
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache = root / "cache"
            log = root / "native.log"
            photo, copy_photo, other = (root / n for n in ("one.png", "same bytes.png", "different.png"))
            photo.write_bytes(png_bytes((109, 47, 11)))
            copy_photo.write_bytes(photo.read_bytes())
            other.write_bytes(png_bytes((17, 211, 109)))

            @contextlib.contextmanager
            def engine():
                eng = StrataEngine(argv[0], argv[1:] + ["--muse-checkpoint-dir", str(cache),
                                    "--image-cache-mib", "0", "--image-cache-disk-mib", "0"],
                                   cwd=td, log=str(log))
                try:
                    self.assertTrue(muse_kind.semantic_vision_capable(eng))
                    self.assertGreaterEqual(eng.max_context, 8192)
                    eng.silence_s = 180.0
                    yield eng
                finally:
                    eng.close()

            def request(eng, ids, path=None, marks=None, reuse=True, count=8):
                pictures = (str(path),) if path is not None else ()
                sampling = {"temperature": 0.0, "seed": 11,
                            "cache_prompt": reuse, "strata_hy4_images": list(pictures)}
                cancel = threading.Event()
                if marks is not None:
                    cancel._muse_checkpoint_plan = (ids, marks, pictures)
                tokens = [t for t in eng.generate(ids, count, sampling, cancel) if t is not None]
                self.assertTrue(tokens)
                self.assertIn(eng.last.get("finish"), ("length", "stop"))
                return tokens, eng.reused, eng.last["prompt_tokens"]

            # One picture near the prompt root, then an L mark after SWA
            # length. Keeping image size identical does not imply a hit.
            start, patch, end = 200080, 200092, 200081
            orig = [40 + i % 227 for i in range(4600)]
            orig[320:323] = [start, patch, end]
            edited = orig[:4331] + [501 + i % 83 for i in range(269)]
            prompt_before_picture = 311
            marks = (4599, 4331, prompt_before_picture)
            unrelated = [3001 + i % 71 for i in range(5100)]
            with engine() as eng:
                _, n, total = request(eng, orig, photo, marks)
                self.assertEqual(n, 0)
                extra = total - len(orig)
                self.assertGreater(extra, 0)
                request(eng, unrelated, count=1, reuse=False)
                restored, n, _ = request(eng, edited, copy_photo, ())
                self.assertEqual(n, 4331 + extra)
                oracle, n, _ = request(eng, edited, photo, reuse=False)
                self.assertEqual(n, 0)
                self.assertEqual(restored, oracle)
                request(eng, unrelated, count=1, reuse=False)
                changed, n, _ = request(eng, edited, other, ())
                self.assertEqual(n, prompt_before_picture)
                self.assertEqual(changed, request(eng, edited, other, reuse=False)[0])
            with engine() as eng:
                self.assertEqual(request(eng, edited, copy_photo, ()),
                                 (oracle, 4331 + extra, total))
                large = root / "large.png"
                oversized_png16(large)
                short_ids = [40, start, patch, end, 41, 42, 43]
                saved = sorted(p.name for p in (cache / "strata-muse-v1").iterdir()
                               if p.suffix == ".mkv")
                self.assertTrue(saved)
                fallback, n, _ = request(eng, short_ids, large, (len(short_ids) - 1,))
                self.assertEqual(n, 0)
                self.assertEqual(fallback, request(eng, short_ids, large, reuse=False)[0])
                self.assertEqual(saved, sorted(p.name for p in (cache / "strata-muse-v1").iterdir()
                                               if p.suffix == ".mkv"))



if __name__ == "__main__":
    unittest.main()
