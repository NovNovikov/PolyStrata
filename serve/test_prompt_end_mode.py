"""Prompt-end mode regressions through Service with synthetic tokens."""
import contextlib
import json
import os
import re
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from serve import slot_save_auto as auto
from serve.frontend import ChatTemplate
from serve.prompt_end import PromptEnds
from serve.server import ByteTokenizer, Service, StrataEngine, model_settings, serve
from serve.test_late_system import NATIVE
from serve.test_milestone_checkpoints import Recorder
from serve.test_slot_save_auto import FakeEngine, FakeProc, make_ids


class EndRecorder(Recorder):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        output = list(super().generate(ids, max_new, sampling, cancel, embeddings))
        p = len(ids) - 1 if not getattr(self, "omit_p", False) else 0
        self.last = {"prompt_end": p, "saved_end": len(ids) + len(output),
                     "generated": len(output), "reused": 0,
                     "kept_marks": sorted(set([*sampling.get("strata_checkpoints", []),
                                                *sampling.get("_poly_retain", []),
                                                *([p] if p else []), len(ids) + len(output)]))}
        yield from output


class PromptEndMode(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        template = self.root / "template.jinja"
        template.write_text(NATIVE, encoding="utf8")
        self.tok = ByteTokenizer()
        self.engine = EndRecorder(self.tok, "ok", max_context=8192)
        self.engine.poly_milestone_cap = 5
        self.engine.poly_prompt_end_v1 = True
        self.service = Service(self.engine, self.tok, ChatTemplate(template))
        self.service.checkpoint_mode = "prompt-end"

    def run_turn(self, m, edit=None, cancel=False):
        h = [dict(role="system", content="S")]
        for t in range(1, m + 2):
            h.append(dict(role="user", content=f"u{t}"))
            if t <= m:
                h.append(dict(role="assistant", content=f"a{t}"))
        if edit is not None:
            h[edit]["content"] = "changed"
        ids, _, n = self.service.prepare(h, None, {}, max_new=2)
        event = threading.Event()
        if cancel:
            event.set()
        list(self.service.run(ids, False, None, n, {}, event))
        return ids

    def test_checkpoint_mode_config_override_validation(self):
        self.assertEqual(model_settings({})["checkpoint_mode"], "semantic")
        self.assertEqual(model_settings({"checkpoint_mode": "prompt-end"},
                                        {"checkpoint_mode": "semantic"})["checkpoint_mode"], "semantic")
        with self.assertRaisesRegex(ValueError, "checkpoint_mode"):
            model_settings({"checkpoint_mode": True})

    def test_legacy_request_cannot_supply_internal_end_mode(self):
        self.service.checkpoint_mode = "semantic"
        h = [dict(role="user", content="hello")]
        ids, _, n = self.service.prepare(h, None, {}, max_new=2)
        list(self.service.run(ids, False, None, n, {"_poly_end_mode": True, "_poly_retain": [2]}, threading.Event()))
        self.assertNotIn("_poly_end_mode", self.engine.sent)
        self.assertNotIn("_poly_retain", self.engine.sent)

    def test_exact_observed_prompt_ends_rotate_without_l(self):
        fs = {}
        for m in range(5, 14):
            ids = self.run_turn(m)
            sent = self.engine.sent
            self.assertTrue(sent.get("_poly_end_mode"))
            root = len(self.tok.encode("<|im_start|>system\nS<|im_end|>", parse_special=True))
            self.assertEqual(sent["strata_checkpoints"], [root], m)
            expected = ([fs[5]] if 6 <= m <= 12 else []) + ([fs[10]] if 11 <= m <= 13 else [])
            self.assertEqual(sorted(sent.get("_poly_retain", [])), sorted(expected), m)
            if m in (5, 10):
                fs[m] = len(ids) - 1
        self.assertEqual(StrataEngine.checkpoint_key(ids, sent),
                         f" checkpoints={root}")

    def test_same_cadence_compatible_extension_cannot_shift_f(self):
        # Synthetic pretokenized request with a stable header: changing the suffix
        # while remaining at A5 may extend a previously observed P5 exactly.
        def send(ids, count):
            self.service.checkpoints.end_plan = (ids, count, 3)
            list(self.service.run(ids, False, None, 2, {}, threading.Event()))
            return self.engine.sent
        short = list(range(20, 40))
        long = short + [61, 62, 63]
        send(short, 5)
        self.assertIn(19, send(long, 5)["_poly_retain"])
        self.assertEqual(send(long + [65], 6)["_poly_retain"], [19])
        # A changed prefix at A5 is a different branch with a real, independent F5.
        branch = [70] + long[1:]
        self.assertEqual(send(branch, 5)["_poly_retain"], [])
        self.assertEqual(send(branch + [65], 6)["_poly_retain"], [22])
        self.assertEqual(send(long + [66], 6)["_poly_retain"], [19])

    def test_skip_edit_and_swipe_never_fabricate_f(self):
        self.run_turn(6)  # No A5 request (its exact native state does not exist).
        self.assertFalse(self.engine.sent.get("_poly_retain"))
        p5 = len(self.run_turn(5)) - 1
        self.run_turn(6, edit=1)  # Same ordinal but incompatible actual token prefix.
        self.assertFalse(self.engine.sent.get("_poly_retain"))
        self.run_turn(6)
        self.assertEqual(self.engine.sent.get("_poly_retain"), [p5])

    def test_cancelled_a5_does_not_create_f(self):
        self.run_turn(5, cancel=True)
        self.run_turn(6)
        self.assertFalse(self.engine.sent.get("_poly_retain"))

    def test_emitted_tokens_without_native_p_do_not_create_f(self):
        self.engine.omit_p = True
        self.run_turn(5)
        self.engine.omit_p = False
        self.run_turn(6)
        self.assertFalse(self.engine.sent.get("_poly_retain"))

    def test_default_does_not_send_end_mode_to_new_binary(self):
        self.service.checkpoint_mode = "semantic"
        ids = self.run_turn(6)
        self.assertFalse(self.engine.sent.get("_poly_end_mode"))
        marks = self.engine.sent["strata_checkpoints"]
        self.assertEqual(len(marks), 3)  # S, historical F, and L.
        self.assertNotIn("retain=", StrataEngine.checkpoint_key(ids, self.engine.sent, gen=True))

    def test_cap_zero_and_unnegotiated_engine(self):
        self.engine.poly_milestone_cap = 0
        self.run_turn(5)
        self.assertFalse(self.engine.sent.get("strata_milestone"))
        self.assertFalse(self.engine.sent.get("_poly_retain"))
        self.engine.poly_milestone_cap = 5
        self.engine.poly_prompt_end_v1 = False
        with self.assertRaisesRegex(ValueError, "prompt-end"):
            self.run_turn(6)


class SaveEndMode(unittest.TestCase):
    def test_full_save_larger_than_entire_store_does_not_evict_existing_pairs(self):
        with tempfile.TemporaryDirectory() as root:
            engine = FakeEngine()
            engine.poly_milestone_cap = 4
            engine.poly_prompt_end_v1 = engine.poly_auto_v1 = True
            s = Service(engine, ByteTokenizer(), ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
            s.checkpoint_mode, s.slot_save_auto, s.slot_save_path = "prompt-end", True, root
            s.slot_save_min_tokens = 1
            def save(ids, marks):
                engine.saved, engine.saved_marks = len(ids) + 1, marks
                s.auto_save_session(ids, [111, 111], dict(strata_milestone=True, _poly_end_mode=True,
                    _poly_native_prompt_end=len(ids)-1, _poly_native_saved_end=len(ids)+1,
                    _poly_native_marks=marks))
            save([10,11,12,13], [3,5])
            directory = auto.auto_dir(root)
            [(original, _)] = auto.list_entries(directory)
            s.slot_save_max_bytes = (directory / original).stat().st_size + (directory / auto.meta_name(original)).stat().st_size
            save([20,21,22,23], [1,2,3,5])  # same payload, but the additional indexed marks cannot fit
            self.assertEqual([name for name, _ in auto.list_entries(directory)], [original])

    def test_full_native_save_after_reply_is_indexed_and_reusable(self):
        with tempfile.TemporaryDirectory() as root:
            engine = FakeEngine()
            engine.poly_milestone_cap = 5
            engine.poly_prompt_end_v1 = True
            engine.poly_auto_v1 = True
            tok = ByteTokenizer()
            template = ChatTemplate(Path(__file__).with_name("chat_template.jinja"))

            def make_service():
                s = Service(engine, tok, template)
                s.checkpoint_mode = "prompt-end"
                s.slot_save_path = root
                s.slot_save_auto = True
                return s

            service = make_service()
            ids = make_ids(2000)
            gen = [9301, 9302, 9303]
            actual = len(ids) + 2  # Last emitted token isn't committed.
            engine.saved = actual
            engine.saved_marks = [100, len(ids)-1, actual]
            sampling = dict(strata_milestone=True, strata_checkpoints=[100],
                            _poly_end_mode=True, _poly_native_prompt_end=len(ids)-1,
                            _poly_native_saved_end=actual)
            service.auto_save_session(ids, gen, sampling)
            self.assertTrue(engine.proc.sent[-1].startswith("SAVE "))
            (_, meta), = auto.list_entries(auto.auto_dir(root))
            self.assertEqual(meta["saved_tokens"], actual)
            self.assertEqual(meta["ntokens"], actual)
            self.assertEqual(auto.entry_pairs(meta)[0],
                             (actual, auto.prefix_sha(ids + gen[:2], actual)))
            restart = make_service()
            engine.auto_reply = f"RESTORED {actual} 1234 1.0"
            self.assertEqual(restart.auto_restore_session(ids + gen + [9999], sampling), actual)
            self.assertTrue(engine.proc.sent[-1].startswith("AUTORESTORE "))


class ProtocolProc(FakeProc):
    """Simulate native replies underneath the production StrataEngine parser."""

    def write(self, s):
        super().write(s)
        if not s.startswith("GEN "):
            return
        engine = self.engine
        n = len(s.split()[-1].split(","))
        engine.saved = n + 1  # second generated token wasn't committed
        m = re.search(r" checkpoints=([0-9,]+)", s)
        marks = list(map(int, m[1].split(","))) if m else []
        retain = re.search(r" retain=([0-9,]+)", s)
        if retain:
            marks.extend(map(int, retain[1].split(",")))
        end = n - 1
        engine.saved_marks = sorted(set([*marks, end, engine.saved]))
        engine.lines.put("T 111")
        engine.lines.put("T 107")
        engine.lines.put(f"DONE 2 {n} 3 4 length 0 0 0 0 0 0 0 0 {n} 0 "
                         f"prompt_end={end} saved_end={engine.saved} kept_marks="
                         + ",".join(map(str, engine.saved_marks)))


class ProtocolMode(unittest.TestCase):
    def test_image_comparison_never_blind_mounts_and_uses_utf8_length(self):
        class Images(FakeProc):
            def write(self, s):
                if s.startswith("AUTORESTOREI "):
                    self.sent.append(s)
                    self.engine.lines.put("AUTOSKIP 14 3")
                else:
                    super().write(s)
        engine = FakeEngine()
        engine.poly_auto_v1 = engine.poly_prompt_end_v1 = True
        engine.poly_milestone_cap = 4
        engine.proc = Images(engine)
        with tempfile.TemporaryDirectory() as root:
            svc = Service(engine, ByteTokenizer(), ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
            svc.checkpoint_mode = "prompt-end"
            svc.slot_save_path = root
            svc.slot_save_auto = True
            svc.slot_save_min_tokens = 1
            q = list(range(20, 33))
            state = dict(_poly_end_mode=True, strata_milestone=True, strata_checkpoints=[3],
                         image_pad=25, strata_img_keys=["ab"], strata_img_spans=[[5,6,"ab"]])
            engine.saved = 14
            engine.saved_marks = [3,12,14]
            svc.auto_save_session(q, [90, 91], dict(state, _poly_native_prompt_end=12, _poly_native_saved_end=14))
            engine.proc.sent.clear()
            pic = Path(root) / "ф ото.sve"
            self.assertEqual(svc.auto_restore_session(q+[90,91], state, picture=pic), 0)
            self.assertEqual(engine.proc.sent, [])  # no image-comparison READY feature
            engine.poly_auto_images_v1 = True
            self.assertEqual(svc.auto_restore_session(q+[90,91], state, picture=pic), 0)
            self.assertFalse(engine.ended)  # the valid comparison did not kill the engine
            self.assertTrue(engine.proc.sent[-1].startswith(f"AUTORESTOREI 25 {len(str(pic).encode())} {pic} 15 "))

    def test_prepare_gen_autosave_through_production_wire_parser(self):
        with tempfile.TemporaryDirectory() as root:
            engine = FakeEngine()
            engine.poly_milestone_cap = 5
            engine.poly_prompt_end_v1 = True
            engine.poly_auto_v1 = True
            engine.proc = ProtocolProc(engine)
            path = Path(root) / "native.jinja"
            path.write_text(NATIVE, encoding="utf8")
            service = Service(engine, ByteTokenizer(), ChatTemplate(path))
            service.checkpoint_mode = "prompt-end"
            service.slot_save_path = root
            service.slot_save_auto = True
            service.slot_save_min_tokens = 1
            h = [dict(role="system", content="S")]
            for m in range(7):
                h.append(dict(role="user", content=f"u{m}"))
                if m >= 5:
                    ids, _, n = service.prepare(h, None, {}, max_new=2)
                    if m == 5:
                        p5 = len(ids) - 1
                    else:
                        engine.auto_reply = f"AUTOSKIP {p5 + 2} {p5 + 2}"
                    list(service.run(ids, False, None, n, {}, threading.Event()))
                h.append(dict(role="assistant", content="ok"))
            gens = [s for s in engine.proc.sent if s.startswith("GEN ")]
            self.assertEqual(len(gens), 2)
            self.assertTrue(all(" end_mode=1 " in s and " turn_at=" not in s for s in gens))
            self.assertIn(f" retain={p5} ", gens[1])
            self.assertNotIn(" retain=", gens[0])
            self.assertEqual(sum(s.startswith("SAVE ") for s in engine.proc.sent), 2)
            self.assertTrue(any(s.startswith("AUTORESTORE ") for s in engine.proc.sent))


class ProvenanceMode(unittest.TestCase):
    def test_loaded_weight_identity_includes_all_shards_and_stays_with_process(self):
        # A resident process keeps its old weights after an atomic model update.
        # Neither the old process nor a replacement may relabel the other's KV.
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as root:
            template = SimpleNamespace(source="template")
            first = Path(root) / "weight-00001-of-00002.gguf"
            other = Path(root) / "weight-00002-of-00002.gguf"
            first.write_bytes(b"first")
            other.write_bytes(b"old")
            def engine(flags=()):
                args = ["--model", first.name, *flags]
                return SimpleNamespace(model_path=first.name, spawn=("strata-poly", args, root, None, {}))
            def capture(e):
                e.poly_load_stamp = PromptEnds.model_stamp(e)
                return e
            def scope(e):
                return PromptEnds.scope("same", template, e, "keys")
            live = capture(engine())
            old = scope(live)
            self.assertEqual(scope(capture(engine())), old)
            other.write_bytes(b"new-weights")
            self.assertNotEqual(scope(capture(engine())), old)
            first.write_bytes(b"new-metadata")
            self.assertEqual(scope(live), old)
            self.assertNotEqual(scope(capture(engine())), scope(capture(engine(("--tail-skip", "2")))))
            self.assertEqual(scope(capture(engine())), scope(capture(engine(("--prompt-cache", "4")))))

    def test_effective_draft_shards_affect_legacy_load_stamp(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "target.gguf"
            first = Path(root) / "draft-00001-of-00002.gguf"
            second = Path(root) / "draft-00002-of-00002.gguf"
            for f in (target, first, second):
                f.write_bytes(b"identical size")
            args = ["--model", target.name, "--draft-model", first.name]
            def stamp(extra=()):
                spawn = ("strata-poly", [*args, *extra], root, None, {})
                return PromptEnds.model_stamp(SimpleNamespace(spawn=spawn, model_path=target.name))
            active, disabled = stamp(), stamp(("--window", "1"))
            self.assertEqual(stamp(), active)
            other = Path(root) / "replacement"
            other.write_bytes(b"diff data size")
            stat = second.stat()
            os.utime(other, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            other.replace(second)
            self.assertNotEqual(stamp(), active)
            self.assertEqual(stamp(("--window", "1")), disabled)

    def test_dflash_separate_shard_and_mode_identity(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "target.gguf"
            first = Path(root) / "dflash-00001-of-00002.gguf"
            second = Path(root) / "dflash-00002-of-00002.gguf"
            for f in (target, first, second):
                f.write_bytes(b"stub weights")

            def stamp(flag=None):
                args = ["--model", target.name]
                if flag:
                    args += [flag, first.name]
                spawn = ("strata-poly", args, root, None, {})
                return PromptEnds.model_stamp(SimpleNamespace(spawn=spawn, model_path=target.name))

            base, mtp, dflash = stamp(), stamp("--draft-model"), stamp("--mimo-dflash")
            self.assertEqual(len({base, mtp, dflash}), 3)
            self.assertEqual(stamp("--mimo-dflash"), dflash)
            new = Path(root) / "replacement"
            new.write_bytes(b"new  weights")
            st = second.stat()
            os.utime(new, ns=(st.st_atime_ns, st.st_mtime_ns))
            new.replace(second)
            self.assertNotEqual(stamp("--mimo-dflash"), dflash)
            self.assertEqual(stamp(), base)

    def test_native_scope_shared_by_semantic_and_prompt_end(self):
        with tempfile.TemporaryDirectory() as root:
            def service(stamp):
                engine = FakeEngine()
                engine.poly_load_stamp = "mimo-state-v1:" + stamp
                engine.poly_checkpoint_stamp = stamp
                svc = Service(engine, ByteTokenizer(), ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
                svc.slot_save_auto, svc.slot_save_path = True, root
                return svc
            for extra in ({}, {"_poly_end_mode": True}):
                key = service("a" * 32).auto_session_keys([5,6], extra)
                self.assertEqual(key, service("a" * 32).auto_session_keys([5,6], extra))
                self.assertNotEqual(key, service("b" * 32).auto_session_keys([5,6], extra))
            self.assertFalse(service("unavailable").auto_cache_on())

    def test_damaged_journal_and_index_are_optional(self):
        with tempfile.TemporaryDirectory() as root:
            a = "a" * 64
            ids = make_ids(20)
            old = PromptEnds()
            old.select_store(root)
            old.remember(a, 5, ids, 19, [])
            for data in (b"{", b"[]" * 70000, b'[{},["bad"],[]]', b"\xff"):
                old.path.write_bytes(data)
                fresh = PromptEnds()
                fresh.select_store(root)
                self.assertEqual(fresh.match(a, 6, ids + [99], [], 2), [])
            good = [19, auto.prefix_sha(ids, 19)]
            self.assertEqual(auto.entry_pairs({"prefixes": [{}, None, [float("inf"), a], good]}),
                             [(19, good[1])])

    def test_journal_requires_exact_tokens_images_and_scope_after_restart(self):
        with tempfile.TemporaryDirectory() as root:
            a = "a" * 64
            b = "b" * 64
            ids = make_ids(20)
            old = PromptEnds()
            old.select_store(root)
            old.remember(a, 5, ids, 19, [[4, 8, "one"]])
            fresh = PromptEnds()
            fresh.select_store(root)
            self.assertEqual(fresh.match(a, 6, ids + [99], [[4, 8, "one"]], 2), [19])
            self.assertEqual(fresh.match(b, 6, ids + [99], [[4, 8, "one"]], 2), [])
            self.assertEqual(fresh.match(a, 6, ids + [99], [[4, 8, "two"]], 2), [])
            self.assertEqual(fresh.match(a, 6, [99] + ids, [[4, 8, "one"]], 2), [])
            self.assertEqual(fresh.match(a, 6, ids + [99], [[4, 8, "one"]], 0), [])


class DiskProtocolProc(ProtocolProc):
    """Calculated native state for HTTP testing; not a model or C++ backend."""

    def write(self, s):
        cmd, _, arg = s.strip().partition(" ")
        if cmd == "AUTORESTORE":
            _, token_list, required, path = arg.split(" ", 3)
            seq, marks = json.loads(Path(path).read_text(encoding="ascii"))
            ids = list(map(int, token_list.split(",")))
            same = next((i for i, (a, b) in enumerate(zip(seq, ids)) if a != b),
                        min(len(seq), len(ids)))
            self.reuse = max(p for p in marks if p <= same and p < len(ids))
            self.engine.auto_reply = f"RESTORED {self.reuse} 1234 1.0"
        super().write(s)
        if cmd == "GEN":
            n = len(s.split()[-1].split(","))
            self.seq = list(map(int, s.split()[-1].split(","))) + [111]
            assert len(self.seq) == n + 1
            q = self.engine.lines
            lines = [q.get_nowait() for _ in range(3)]
            fields = lines[2].split()
            fields[8] = str(getattr(self, "reuse", 0))
            fields[14] = str(n - int(fields[8]))
            for line in (lines[0], lines[1], " ".join(fields)):
                q.put(line)
        if cmd == "SAVE":
            Path(arg).write_text(json.dumps([self.seq, self.engine.saved_marks]), encoding="ascii")


class HttpPromptEndMode(unittest.TestCase):
    def test_http_restart_reuses_exact_saved_end(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "native.jinja"
            path.write_text(NATIVE.replace("{% if enable_thinking is false %}<think></think>{% endif %}", ""), encoding="utf8")

            @contextlib.contextmanager
            def listen(stamp="a" * 32):
                engine = FakeEngine()
                engine.poly_load_stamp = "mimo-state-v1:" + stamp
                engine.poly_checkpoint_stamp = stamp
                engine.poly_milestone_cap = 5
                engine.poly_prompt_end_v1 = True
                engine.poly_auto_v1 = True
                engine.spawn = ("strata-poly", *engine.spawn[1:])  # upstream name alone cannot prove SAVE support
                engine.proc = DiskProtocolProc(engine)
                svc = Service(engine, ByteTokenizer(), ChatTemplate(path))
                svc.checkpoint_mode = model_settings({"checkpoint_mode": "prompt-end"})["checkpoint_mode"]
                svc.slot_save_path = root
                svc.slot_save_auto = True
                svc.slot_save_min_tokens = 1
                httpd = serve(svc, port=0)
                url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions"
                try:
                    yield engine, url
                finally:
                    httpd.shutdown()
                    httpd.server_close()

            def request(url, h):
                req = urllib.request.Request(url, data=json.dumps(dict(model="x", messages=h, max_tokens=2,
                                                               chat_template_kwargs={"enable_thinking": False})).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=10) as r:
                    return json.loads(r.read())

            h = [dict(role="system", content="S")]
            for m in range(5):
                h.extend([dict(role="user", content=f"u{m}"), dict(role="assistant", content="ok")])
            h.append(dict(role="user", content="u5"))
            with listen() as (engine, url):
                answer = request(url, h)["choices"][0]["message"]
                e1 = engine.saved
                p1 = e1 - 2
                self.assertEqual(len(engine.saved_marks), 3)  # S, P, E
                manual = urllib.request.Request(url.replace("/v1/chat/completions", "/slots/0?action=save"),
                                                data=b'{"filename":"user.bin"}',
                                                headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(manual, timeout=10) as r:
                    self.assertEqual(json.load(r)["n_saved"], e1)
                self.assertTrue((Path(root) / "user.bin").is_file())
            h.extend([dict(role="assistant", content=answer["content"]), dict(role="user", content="u6")])
            with listen() as (engine, url):
                request(url, h)
                self.assertEqual(engine.last["reused"], e1)
                self.assertEqual(engine.saved_marks[-3:], [p1, engine.saved - 2, engine.saved])
                self.assertTrue(any(x.startswith("AUTORESTORE ") for x in engine.proc.sent))

            with listen("b" * 32) as (engine, url):
                request(url, h)
                self.assertEqual(engine.last["reused"], 0)
                self.assertFalse(any(x.startswith("AUTORESTORE ") for x in engine.proc.sent))
