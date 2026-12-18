"""serve/test_slot_save_auto.py - automatic disk sessions (no GPU, no model).

    python -m unittest serve.test_slot_save_auto -v
"""
from __future__ import annotations

import json
import os
import queue
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, serve  # noqa: E402
from serve import slot_save_auto as auto  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KEYS = "model\n temperature=0.7"
MODEL = "qwen3.8-flash-next"


def make_ids(n, start=1):
    return list(range(start, start + n))


class Store(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.store = auto.auto_dir(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def put(self, ids, keys=KEYS, model=MODEL):
        n = len(ids)
        session = auto.entry_name(auto.prefix_sha(ids, n), n)
        (self.store / session).write_bytes(b"x" * 100)
        auto.write_meta(self.store, session, {"model": model, "keys": keys, "ntokens": n,
                                              "sha256": auto.prefix_sha(ids, n), "bytes": 100})
        return session

    def test_strict_names_keep_manual_saves_away(self):
        self.assertTrue(auto.strict_auto_name("abcdef0123456789-123.bin"))
        for bad in ("a.bin", "../x.bin", "abcdef0123456789-123.json", "ABCDEF0123456789-1.bin",
                    "abcdef0123456789-0.bin", "abcdef0123456789-12.bin.foo", ".bin"):
            self.assertFalse(auto.strict_auto_name(bad), bad)

    def test_meta_roundtrip_and_torn_meta_ignored(self):
        session = self.put(make_ids(10))
        self.assertEqual(auto.read_meta(self.store, session)["ntokens"], 10)
        (self.store / auto.meta_name(session)).write_text("{broken", encoding="utf-8")
        self.assertEqual(auto.list_entries(self.store), [])

    def test_find_best_takes_longest_matching_prefix(self):
        short, long = make_ids(1500), make_ids(2500)
        self.put(short)
        self.put(long)
        ids = make_ids(3000)
        found = auto.find_best(self.store, ids, KEYS, MODEL, 1024)
        self.assertIsNotNone(found)
        self.assertEqual(found[1]["ntokens"], 2500)

    def test_find_best_compares_images_at_each_checkpoint(self):
        ids = make_ids(2000)
        sha = auto.prefix_hashes(ids, [200, 1500, 1600])
        keys_a = [[300, 310, "a"]]
        keys_b = [[300, 310, "b"]]
        entries = [
            ("a.bin", {"model": MODEL, "keys": KEYS, "ntokens": 1500, "image_spans": keys_a,
                       "prefixes": [[1500, sha[1500]], [200, sha[200]]]}),
            ("b.bin", {"model": MODEL, "keys": KEYS, "ntokens": 1600, "image_spans": keys_b,
                       "prefixes": [[1600, sha[1600]], [200, sha[200]]]}),
        ]
        self.assertEqual(auto.find_best(self.store, ids, KEYS, MODEL, 1, entries,
                                      image_spans=keys_a)[0], "a.bin")
        # A later image does not affect a checkpoint before that image.
        self.assertEqual(auto.find_best(self.store, ids, KEYS, MODEL, 1, entries,
                                      image_spans=keys_a + [[1800, 1810, "c"]])[0], "a.bin")
        # When both earlier images differ, the common checkpoint before them still works.
        self.assertEqual(auto.find_best(self.store, ids, KEYS, MODEL, 1, entries,
                                      image_spans=[[300, 310, "c"]])[1]["prefixes"][-1][0], 200)
        self.assertTrue(auto.images_match_prefix(None, keys_a, 200))
        self.assertFalse(auto.images_match_prefix(None, keys_a, 1500))

    def put_pairs(self, ids, lengths):
        """A file with indexed turn-boundary prefixes, like the engine's stage-2 metas."""
        session = auto.entry_name(auto.prefix_sha(ids, len(ids)), len(ids))
        (self.store / session).write_bytes(b"x" * 100)
        auto.write_meta(self.store, session, {"model": MODEL, "keys": KEYS, "ntokens": len(ids),
                                              "sha256": auto.prefix_sha(ids, lengths[0]),
                                              "prefixes": [[n, auto.prefix_sha(ids, n)] for n in lengths],
                                              "bytes": 100})
        return session

    def test_find_prefers_the_state_that_mounts_whole_at_the_same_match(self):
        # both files share this prompt's first 1500 tokens; one is longer than the prompt
        shared = make_ids(1500)
        longer = self.put_pairs(shared + make_ids(1000, start=90000), [1500, 2500])
        shorter = self.put_pairs(shared, [1500])
        prompt = shared + [777, 778]
        found = auto.find_best(self.store, prompt, KEYS, MODEL, 1)
        self.assertIsNotNone(found)
        self.assertEqual(found[0], shorter, "same match: the file that mounts whole (nothing re-read) wins")
        self.assertEqual(found[1]["ntokens"], 1500)
        # nothing shorter: the longer files still serve, the smaller overshoot first
        (self.store / shorter).unlink()
        (self.store / auto.meta_name(shorter)).unlink()
        second = self.put_pairs(shared + make_ids(2000, start=180000), [1500, 3500])
        found = auto.find_best(self.store, prompt, KEYS, MODEL, 1)
        self.assertIsNotNone(found)
        self.assertEqual(found[0], longer, "same match: less overshoot past the match is a cheaper restore")
        # a longer match always beats a smaller overshoot
        deeper = self.put_pairs(make_ids(1600), [1600])
        found = auto.find_best(self.store, make_ids(1600) + [881, 882], KEYS, MODEL, 1)
        self.assertIsNotNone(found)
        self.assertEqual(found[0], deeper, "the longest match wins over any overshoot tie-break")
    def test_find_best_rejects_keys_model_floor_and_divergence(self):
        ids = make_ids(2000)
        self.put(ids)
        other = make_ids(2000, start=5000)
        self.assertIsNone(auto.find_best(self.store, other, KEYS, MODEL, 1024))
        self.assertIsNone(auto.find_best(self.store, ids, "other keys", MODEL, 1024))
        self.assertIsNone(auto.find_best(self.store, ids, KEYS, "other-model", 1024))
        self.assertIsNone(auto.find_best(self.store, ids, KEYS, MODEL, 5000))

    def test_covered_dedups_exact_prefix(self):
        ids = make_ids(1500)
        self.assertFalse(auto.covered(self.store, MODEL, KEYS, auto.prefix_sha(ids, 1500)))
        self.put(ids)
        self.assertTrue(auto.covered(self.store, MODEL, KEYS, auto.prefix_sha(ids, 1500)))

    def test_covered_is_model_and_keys_scoped(self):
        ids = make_ids(1500)
        self.put(ids)
        sha = auto.prefix_sha(ids, 1500)
        self.assertFalse(auto.covered(self.store, "other-model", KEYS, sha))
        self.assertFalse(auto.covered(self.store, MODEL, "other keys", sha))

    def test_evict_caps_count_and_bytes_but_never_manual(self):
        manual = Path(self.dir.name) / "manual.bin"
        manual.write_bytes(b"m" * 10000)
        for start in (1, 100000, 200000):
            self.put(make_ids(1500, start))
            os.utime(self.store / auto.entry_name(auto.prefix_sha(make_ids(1500, start), 1500), 1500),
                     (start, start))
        auto.evict(self.store, 2, 0)
        self.assertEqual(len(auto.list_entries(self.store)), 2)
        self.assertTrue(manual.exists())
        auto.evict(self.store, 0, 700)
        self.assertEqual(len(auto.list_entries(self.store)), 2)
        self.assertTrue(manual.exists())

    def test_remove_pair_refuses_foreign_names(self):
        evil = Path(self.dir.name) / "manual.bin"
        evil.write_bytes(b"m")
        auto.remove_pair(self.store, "../manual.bin")
        auto.remove_pair(self.store, "manual.bin")
        self.assertTrue(evil.exists())

    def test_turn_starts_and_rolling_hashes(self):
        ids = [5, 7, 9, 7, 11, 7, 13]
        self.assertEqual(auto.turn_starts(ids, {7}), [1, 3, 5])
        self.assertEqual(auto.turn_starts(ids, set()), [])
        hashes = auto.prefix_hashes(ids, [1, 3, 5, 7])
        for pos in (1, 3, 5, 7):
            self.assertEqual(hashes[pos], auto.prefix_sha(ids, pos))
        self.assertEqual(auto.prefix_hashes(ids, [0, -4, 99]), {})
        pairs = auto.boundary_pairs(ids, {7}, 1)
        self.assertEqual([length for length, _ in pairs], [7, 5, 3, 1])
        self.assertEqual(auto.boundary_pairs(ids, {7}, 6), [(7, auto.prefix_sha(ids, 7))])

    def test_find_best_matches_a_turn_boundary_then_diverges(self):
        base = [5, 7, 9, 7, 11]
        full = base + [13, 15]
        session = auto.entry_name(auto.prefix_sha(full, len(full)), len(full))
        pairs = auto.boundary_pairs(full, {7}, 1)
        (self.store / session).write_bytes(b"x" * 100)
        auto.write_meta(self.store, session, {"model": MODEL, "keys": KEYS, "ntokens": len(full),
                                              "sha256": pairs[0][1],
                                              "prefixes": [[length, sha] for length, sha in pairs],
                                              "bytes": 100})
        # same turn boundary (position 3), different tail: the boundary matches
        again = base[:4] + [99, 100, 101]
        found = auto.find_best(self.store, again, KEYS, MODEL, 1)
        self.assertIsNotNone(found)
        self.assertEqual(found[0], session)

    def test_stage1_meta_without_prefixes_reads_as_one_pair(self):
        # put() writes no "prefixes" (the stage-1 shape): it must match as one pair
        ids = make_ids(1500)
        session = self.put(ids)
        self.assertNotIn("prefixes", auto.read_meta(self.store, session))
        found = auto.find_best(self.store, make_ids(1600), KEYS, MODEL, 1024)
        self.assertIsNotNone(found)
        self.assertEqual(found[0], session)

    def test_corrupt_meta_never_breaks_lookup(self):
        import json as _json

        session = self.put(make_ids(1500))
        (self.store / auto.meta_name(session)).write_text(
            _json.dumps({"v": 1, "ntokens": "abc", "model": MODEL, "keys": KEYS}),
            encoding="utf-8")
        self.assertEqual(auto.list_entries(self.store), [(session, auto.read_meta(self.store, session))])
        self.assertIsNone(auto.find_best(self.store, make_ids(1600), KEYS, MODEL, 1024))

    def test_evict_sweeps_orphans_and_wrong_versions(self):
        orphan = self.store / "abcdef0123456789-10.bin"
        orphan.write_bytes(b"o" * 10)
        old = self.store / "abcdef0123456788-10.bin"
        old.write_bytes(b"o" * 10)
        (self.store / auto.meta_name(old.name)).write_text('{"v": 0}', encoding="utf-8")
        auto.evict(self.store, 0, 0)
        self.assertFalse(orphan.exists())
        self.assertFalse(old.exists())


class FakeProc:
    def __init__(self, engine):
        self.engine = engine
        self.stdin = self
        self.sent: list[str] = []

    def write(self, s):
        self.sent.append(s)
        cmd, _, path = s.strip().partition(" ")
        if cmd in ("SAVE", "AUTOSAVE"):
            if self.engine.fail:
                self.engine.lines.put("SERR invalid 0 no complete session to save\n")
            else:
                Path(path).write_bytes(b"x" * 1234)
                marks = self.engine.saved_marks
                if marks is not None:
                    self.engine.lines.put("INFO session_checkpoints=" + ",".join(map(str, marks)) + "\n")
                self.engine.lines.put(f"SAVED {self.engine.saved or 62993} 1234 401.5\n")
        elif cmd == "AUTORESTORE":
            self.engine.lines.put(self.engine.auto_reply + "\n")
        elif cmd == "RESTORE":
            if self.engine.fail_dead:
                self.engine.lines.put(None)
            elif self.engine.fail_ram == "io":
                self.engine.lines.put("SERR io 0 I/O failure reading the session file\n")
            elif self.engine.fail_ram == "typed":
                self.engine.lines.put("SERR memory 0 physical peak exceeds available bytes\n")
            elif self.engine.fail_ram:
                self.engine.lines.put(
                    "SERR memory 0 session file: not enough RAM to read it (1291 MiB plus a floor of "
                    "512 MiB needed, 1340 MiB available, source meminfo)\n")
            elif not Path(path).exists() or self.engine.fail:
                self.engine.lines.put("SERR invalid 0 session file: saved with another model\n")
            else:
                self.engine.lines.put(f"RESTORED 62993 1234 {self.engine.ms}\n")

    def flush(self):
        pass

    def poll(self):
        return -9 if self.killed else None

    killed = False

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return -9


class FakeEngine(StrataEngine):
    def __init__(self):
        super().__init__("strata", ["--max-context", "65536"], lazy=True)
        self.max_context = 65536
        self.unloaded, self.ended = False, False
        self.lines = queue.Queue()
        self.fail = False
        self.fail_dead = False
        self.fail_ram = False
        self.saved = None            # what SAVE answers as the token count (None: the default 62993)
        self.saved_marks = None      # None simulates an older engine without checkpoint positions
        self.ms = "560.2"            # what RESTORED answers as the engine's own milliseconds
        self.silence_s = 300.0
        self.proc = FakeProc(self)

    def turn_key(self, ids):
        # production-like: the last turn starts a fixed tail before the end,
        # so longer prompts get different keys (this is what broke follow-ups)
        return f" turn_at={len(ids) - 7}" if len(ids) > 7 else ""


class Hooks(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.engine = FakeEngine()
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.slot_save_path = self.dir.name
        self.ids = make_ids(2000)

    def tearDown(self):
        self.dir.cleanup()

    def sampling(self):
        return {"temperature": 0.7}

    def test_off_by_default_sends_no_save_lines(self):
        self.assertFalse(self.svc.slot_save_auto)
        self.svc.auto_save_session(self.ids, [1, 2], self.sampling())
        self.assertEqual(self.engine.proc.sent, [])

    def test_poly_text_arbitration_is_negotiated_and_explicit(self):
        self.svc.slot_save_auto = True
        self.svc.auto_save_session(self.ids, [], self.sampling())
        logs = []
        self.svc.auto_log = logs.append
        sampling = {**self.sampling(), "strata_checkpoints": [1200, 20, 1200]}
        prompt = self.ids + [5, 6]
        self.engine.poly_auto_v1 = True
        self.engine.auto_reply = "AUTOSKIP 2001 1200"
        self.assertEqual(self.svc.auto_restore_session(prompt, sampling), 0)
        self.assertTrue(self.engine.proc.sent[-1].startswith(
            "AUTORESTORE 2002 " + ",".join(map(str, prompt)) + " 20,1200 "))
        self.assertIn("live prefix 2001", logs[-1])
        self.assertEqual(len(auto.list_entries(auto.auto_dir(self.dir.name))), 1)
        self.engine.auto_reply = "AUTOSKIP unsupported"
        self.assertEqual(self.svc.auto_restore_session(prompt, sampling), 0)
        self.assertEqual(len(auto.list_entries(auto.auto_dir(self.dir.name))), 1)
        self.engine.auto_reply = "SERR memory 0 physical peak"
        self.assertEqual(self.svc.auto_restore_session(prompt, sampling), 0)
        self.assertEqual(len(auto.list_entries(auto.auto_dir(self.dir.name))), 1)
        self.engine.auto_reply = "RESTORED 2000 1000 0.1"
        self.assertEqual(self.svc.auto_restore_session(prompt, sampling), 2000)
        self.assertIn("auto slot restored", logs[-1])
        for extra in ({"image_pad": 0}, {"strata_img_keys": ["aaaa"]}):
            self.svc.auto_restore_session(prompt, {**sampling, **extra})
            self.assertTrue(self.engine.proc.sent[-1].startswith("RESTORE "))
        self.engine.poly_auto_v1 = False
        self.svc.auto_restore_session(prompt, sampling)
        self.assertTrue(self.engine.proc.sent[-1].startswith("RESTORE "))

    def test_poly_bad_arbitration_reply_is_out_of_protocol(self):
        from serve.server import EngineDied
        self.engine.poly_auto_v1 = True
        self.engine.auto_reply = "AUTOSKIP 20 100"
        with self.assertRaises(EngineDied):
            self.engine.session_file("restore", "path with spaces", auto_request=(self.ids, {}))
        self.assertTrue(self.engine.proc.killed)

    def test_auto_uses_ready_limits_and_skips_canceled_poly_turns(self):
        from unittest.mock import patch
        self.svc.slot_save_auto = True
        self.engine.saved = len(self.ids)
        self.svc.auto_save_session(self.ids, [], self.sampling())
        self.engine.auto_reply = "AUTOSKIP 2000 2000"
        prompt = self.ids + [5, 6]
        for case, expected in (("ready", ["AUTORESTORE"]), ("shrunk", []),
                               ("legacy", ["RESTORE"]), ("cancel", []), ("lookup", [])):
            with self.subTest(case=case):
                cancel = threading.Event()
                self.engine.proc.sent.clear()
                self.engine.poly_auto_v1 = case == "legacy"  # stale, before READY
                self.engine.max_context = 65536
                self.svc._auto_last = pending = (self.ids, [], {})
                def ready():
                    self.engine.poly_auto_v1 = case != "legacy"
                    self.engine.max_context = len(prompt) + (1 if case in ("shrunk", "legacy") else 2)
                    if case == "cancel":
                        cancel.set()
                self.svc.ensure_loaded = ready
                find = auto.find_best
                def lookup(*a, **k):
                    result = find(*a, **k)
                    if case == "lookup":
                        cancel.set()
                    return result
                def generate(*a, **k):
                    self.assertFalse(cancel.is_set())
                    return (t for t in ())
                self.engine.generate = generate
                with patch.object(auto, "find_best", lookup):
                    list(self.svc.run(prompt, False, [], 2, self.sampling(), cancel))
                self.assertEqual([s.split()[0] for s in self.engine.proc.sent], expected)
                if case in ("cancel", "lookup"):
                    self.assertTrue(cancel.is_set())
                    self.assertIs(self.svc._auto_last, pending)

    def test_save_then_restore_roundtrip(self):
        self.svc.slot_save_auto = True
        gen = make_ids(50, 9000)
        self.svc.auto_save_session(self.ids, gen, self.sampling())
        self.assertTrue(any(s.startswith("SAVE ") for s in self.engine.proc.sent))
        again = self.ids + gen + make_ids(30, 9500)
        n = self.svc.auto_restore_session(again, self.sampling())
        self.assertEqual(n, 2050)
        self.assertTrue(any(s.startswith("RESTORE ") for s in self.engine.proc.sent))

    def test_milestone_autosave_indexes_native_prompt_end_only(self):
        self.svc.slot_save_auto = True
        self.engine.poly_milestone_cap = 5
        self.engine.saved = len(self.ids) + 2
        self.engine.saved_marks = [100, 1100, self.engine.saved]
        sampling = dict(self.sampling(), strata_milestone=True,
                        strata_checkpoints=[100, 1100], _poly_native_prompt_end=self.engine.saved)
        self.svc.auto_save_session(self.ids, [9301, 9302, 9303, 9304], sampling)
        (session, meta), = auto.list_entries(auto.auto_dir(self.dir.name))
        self.assertTrue(self.engine.proc.sent[-1].startswith("AUTOSAVE "))
        self.assertEqual(meta["saved_tokens"], self.engine.saved)
        self.assertEqual(auto.entry_pairs(meta)[0],
                         (self.engine.saved, auto.prefix_sha(self.ids + [9301, 9302], self.engine.saved)))
        self.assertTrue(session.endswith(f"-{self.engine.saved}.bin"))
        before = len(self.engine.proc.sent)
        self.svc.auto_save_session(self.ids, [9301, 9302, 9303, 9900], sampling)
        self.assertEqual(len(self.engine.proc.sent), before)

    def test_milestone_lookup_ranks_usable_states_not_largest_token_hash(self):
        # Same history. A longer one-shot save has only prompt end; the shorter
        # normal file actually holds the required root and previous milestone.
        self.svc.slot_save_auto = True
        self.engine.poly_milestone_cap = 5
        self.engine.poly_auto_v1 = True
        files = []
        for n, marks in ((2000, []), (1950, [100, 550])):
            self.engine.saved = n - 1
            self.engine.saved_marks = marks + [n-1]
            sampling = dict(strata_milestone=True, strata_checkpoints=marks, _poly_native_prompt_end=n-1)
            self.svc.auto_save_session(self.ids[:n], [9001], sampling)
            files.append(Path(self.engine.proc.sent[-1].strip().partition(" ")[2]).name)
        request = dict(strata_milestone=True, strata_checkpoints=[100, 550])
        self.engine.auto_reply = "RESTORED 1949 1234 1.0"
        self.assertEqual(self.svc.auto_restore_session(self.ids, request), 1949)
        self.assertTrue(self.engine.proc.sent[-1].rstrip().endswith(files[1]))
        # Without the earlier obligations the longer prompt-end wins.
        self.engine.auto_reply = "RESTORED 1999 1234 1.0"
        self.assertEqual(self.svc.auto_restore_session(self.ids, dict(request, strata_checkpoints=[])), 1999)
        self.assertTrue(self.engine.proc.sent[-1].rstrip().endswith(files[0]))
        # An absent middle obligation still permits every indexed predecessor,
        # not just the previously requested root. Missing marks beyond a file
        # end never penalize that file.
        for points, depth in (([100, 600], 550), ([100, 550, 1960], 1949)):
            self.assertEqual(self.svc.auto_restore_session(self.ids, dict(request, strata_checkpoints=points)), depth)
            self.assertTrue(self.engine.proc.sent[-1].rstrip().endswith(files[1]))

    def test_milestone_files_are_distinct_across_models_and_state_keys(self):
        self.svc.slot_save_auto = True
        self.engine.poly_milestone_cap = 5
        self.engine.saved = len(self.ids)-1
        self.engine.saved_marks = [100, self.engine.saved]
        scope = dict(strata_milestone=True, strata_checkpoints=[100], _poly_native_prompt_end=self.engine.saved)
        store = auto.auto_dir(self.dir.name)
        for model, tune in [('first', .3), ('second', .3), ('second', .4)]:
            self.svc.model = model
            sampling = dict(scope, strata_tune={'pcie_frac': tune})
            self.svc.auto_save_session(self.ids, [9100], sampling)
        entries = auto.list_entries(store)
        self.assertEqual(len(entries), 3)
        for model, tune in [('first', .3), ('second', .3), ('second', .4)]:
            self.svc.model = model
            keys = self.svc.auto_session_keys(self.ids, dict(scope, strata_tune={'pcie_frac': tune}))
            self.assertIsNotNone(auto.find_best(store, self.ids, keys, model, 1, entries))

    def test_index_uses_saved_checkpoint_positions_even_below_floor(self):
        self.svc.slot_save_auto = True
        self.engine.saved = len(self.ids) + 2
        self.engine.saved_marks = [100, 1100, 1800, len(self.ids) + 2]
        self.svc.auto_save_session(self.ids, [9001, 9002], self.sampling())
        (session, meta), = auto.list_entries(auto.auto_dir(self.dir.name))
        self.assertEqual([p for p, _ in auto.entry_pairs(meta)], [2002, 1800, 1100, 100])
        fork = self.ids[:1100] + [90000] * 500
        found = auto.find_best(auto.auto_dir(self.dir.name), fork,
                               self.svc.auto_session_keys(fork, self.sampling()), self.svc.model, 1)
        self.assertIsNotNone(found)
        self.assertEqual(found[0], session)
        self.assertEqual(self.svc.auto_restore_session(fork, self.sampling()), 1100)
        short_fork = self.ids[:100] + [90000] * 1500
        self.assertIsNotNone(auto.find_best(auto.auto_dir(self.dir.name), short_fork,
                                            self.svc.auto_session_keys(short_fork, self.sampling()),
                                            self.svc.model, 1))
        self.assertEqual(self.svc.auto_restore_session(short_fork, self.sampling()), 100)
        self.assertIsNone(auto.find_best(auto.auto_dir(self.dir.name), short_fork,
                                        self.svc.auto_session_keys(short_fork, self.sampling()),
                                        self.svc.model, 1, max_saved_tokens=2000))

    def test_out_of_range_checkpoint_does_not_create_index(self):
        self.svc.slot_save_auto = True
        self.engine.saved = len(self.ids) + 2
        self.engine.saved_marks = [100, self.engine.saved + 1]
        self.svc.auto_save_session(self.ids, [9001, 9002], self.sampling())
        self.assertEqual(auto.list_entries(auto.auto_dir(self.dir.name)), [])
        self.assertTrue(self.engine.proc.killed)

    def test_the_log_names_a_held_conversation_held_not_restored(self):
        """The console line the user reads must tell the RAM answer from a disk mount.

        The engine times its own answer: session_file_held (engine 57d503b3) reads the
        file's head and answers in milliseconds, a real mount moves the whole file and
        takes seconds.  One word "restored" for both made the short-circuit invisible -
        the user watched "auto slot restored" after EVERY turn and concluded nothing had
        changed, while the engine log of the same seconds said "already holds it,
        nothing read" (11-11)."""
        self.svc.slot_save_auto = True
        gen = make_ids(50, 9000)
        self.svc.auto_save_session(self.ids, gen, self.sampling())
        again = self.ids + gen + make_ids(30, 9500)
        logs: list[str] = []
        self.svc.auto_log = logs.append
        self.engine.ms = "560.2"                  # a real mount: seconds of engine time
        self.assertEqual(self.svc.auto_restore_session(again, self.sampling()), 2050)
        self.assertTrue(any("auto slot restored" in s and "560 ms" in s for s in logs), logs)
        logs.clear()
        self.engine.ms = "12.0"                   # already held: the head read only
        self.assertEqual(self.svc.auto_restore_session(again, self.sampling()), 2050)
        self.assertTrue(any("held by the engine" in s and "nothing read" in s for s in logs), logs)

    def test_pasted_picture_keeps_the_stored_checkpoint(self):
        """A NEW picture in the request must not invalidate stored sessions.

        The deep prefix never holds a picture the request appended later, and the
        engine re-checks a restored state's images per prefix itself (#2228:
        generate.cpp starts_with / imgs_below).  Keying the STORE on the picture list
        too refused EVERY checkpoint after a pasted screenshot: every restart re-read
        the whole conversation at prompt speed.  Sampling changes must still refuse."""
        self.svc.slot_save_auto = True
        one_pic = {**self.sampling(), "strata_img_keys": ["aaaaaaaaaaaaaaaa"]}
        new_pic = {**self.sampling(), "strata_img_keys": ["aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb"]}
        gen = make_ids(50, 9000)
        self.svc.auto_save_session(self.ids, gen, one_pic)
        again = self.ids + gen + make_ids(30, 9500)          # + a turn, + the pasted screenshot
        self.assertEqual(self.svc.auto_restore_session(again, new_pic), 2050)
        other = {**new_pic, "temperature": 0.3}              # only a knob differs: the state still mounts
        self.assertEqual(self.svc.auto_restore_session(again, other), 2050)

    def test_same_placeholder_tokens_with_changed_picture_save_separate_files(self):
        self.svc.slot_save_auto = True
        self.engine.saved = len(self.ids)
        self.engine.saved_marks = [100, 1500, len(self.ids)]
        first = {**self.sampling(), "strata_img_keys": ["aaaaaaaaaaaaaaaa"]}
        changed = {**self.sampling(), "strata_img_keys": ["bbbbbbbbbbbbbbbb"]}
        self.svc.auto_save_session(self.ids, [], first)
        self.svc.auto_save_session(self.ids, [], changed)
        entries = auto.list_entries(auto.auto_dir(self.dir.name))
        self.assertEqual(len(entries), 2)
        self.assertNotEqual(entries[0][0], entries[1][0])
        for _, meta in entries:
            self.assertEqual([p for p, _ in auto.entry_pairs(meta)], [len(self.ids), 1500, 100])
        store = auto.auto_dir(self.dir.name)
        keys = self.svc.auto_session_keys(self.ids, changed)
        found = auto.find_best(store, self.ids, keys, self.svc.model, 1, entries,
                               image_keys=changed["strata_img_keys"])
        self.assertEqual(found[1]["image_keys"], changed["strata_img_keys"])
        self.svc.auto_save_session(self.ids, [], changed)
        self.assertEqual(len(auto.list_entries(auto.auto_dir(self.dir.name))), 2)

    def test_old_image_metadata_does_not_suppress_new_coordinates(self):
        self.svc.slot_save_auto = True
        self.engine.saved = len(self.ids)
        self.engine.saved_marks = [100, 1500, len(self.ids)]
        old = {**self.sampling(), "strata_img_keys": ["aaaaaaaaaaaaaaaa"]}
        new = {**old, "strata_img_spans": [[500, 510, "aaaaaaaaaaaaaaaa"]]}
        self.svc.auto_save_session(self.ids, [], old)
        self.svc.auto_save_session(self.ids, [], new)
        entries = auto.list_entries(auto.auto_dir(self.dir.name))
        self.assertEqual(len(entries), 2)
        found = auto.find_best(auto.auto_dir(self.dir.name), self.ids,
                               self.svc.auto_session_keys(self.ids, new), self.svc.model, 1, entries,
                               image_spans=new["strata_img_spans"])
        self.assertEqual(found[1]["image_spans"], new["strata_img_spans"])

    def test_save_below_floor_skipped(self):
        self.svc.slot_save_auto = True
        self.svc.auto_save_session(make_ids(100), [1], self.sampling())
        self.assertEqual(self.engine.proc.sent, [])

    def test_engine_refusal_never_fails_and_drops_pair(self):
        self.svc.slot_save_auto = True
        self.svc.auto_save_session(self.ids, [1, 2], self.sampling())
        self.engine.fail = True
        n = self.svc.auto_restore_session(self.ids + [1, 2, 3], self.sampling())
        self.assertEqual(n, 0)
        self.assertEqual(auto.list_entries(auto.auto_dir(self.dir.name)), [])

    def test_sampling_knobs_leave_the_fingerprint_but_state_fields_stay(self):
        """11-11: turning a knob mid-chat used to invalidate every stored pair (a 140k re-read here
        costs minutes); what a state HOLDS depends on the tokens only.  A field that is not a known
        knob (strata_tune: engine settings for the request) still separates: nothing leaves the
        fingerprint by default.  And a re-save under another temperature must not store a twin."""
        self.svc.slot_save_auto = True
        gen = make_ids(50, 9000)
        self.svc.auto_save_session(self.ids, gen, {"temperature": 0.7})
        again = self.ids + gen + make_ids(30, 9500)
        self.assertEqual(self.svc.auto_restore_session(again, {"temperature": 0.2}), 2050)
        self.assertEqual(self.svc.auto_restore_session(again, {"seed": 7, "top_k": 40}), 2050)
        # 2026-11-22: the rest of #2228. The first screenshot in a text conversation must not bust
        # every stored pair - image_pad only exists on image requests and the engine skips the key.
        self.assertEqual(self.svc.auto_restore_session(again, {"image_pad": 151655}), 2050)
        self.assertEqual(self.svc.auto_restore_session(again, {"temperature": 0.7, "image_pad": 151655}), 2050)
        tuned = {"temperature": 0.7, "strata_tune": {"pcie_frac": 0.5}}
        self.assertEqual(self.svc.auto_restore_session(again, tuned), 0)          # not a knob: refused
        self.svc.auto_save_session(self.ids, gen, {"temperature": 0.2, "image_pad": 151655})   # twin dedup too
        self.assertEqual(len(auto.list_entries(auto.auto_dir(self.dir.name))), 1)

    def test_one_short_of_full_indexes_the_state_not_the_promise(self):
        """An answer that ended on a stop token the engine never commits: the file holds ONE token
        less than ids+gen.  The meta must index the depth the engine can actually mount, or every
        restore silently re-reads the token the index had promised (measured 11-11: every restore of
        this very chat re-read one token because of it)."""
        self.svc.slot_save_auto = True
        gen = make_ids(50, 9000)
        self.engine.saved = len(self.ids) + len(gen) - 1     # the trailing stop token stayed uncommitted
        self.svc.auto_save_session(self.ids, gen, self.sampling())
        entries = auto.list_entries(auto.auto_dir(self.dir.name))
        self.assertEqual(len(entries), 1)
        _session, meta = entries[0]
        self.assertEqual(meta["ntokens"], self.engine.saved)
        self.assertEqual(max(length for length, _sha in auto.entry_pairs(meta)), self.engine.saved)
        again = self.ids + gen + make_ids(30, 9500)          # the next turn: the state's depth is found
        self.assertEqual(self.svc.auto_restore_session(again, self.sampling()), self.engine.saved)

    def test_engine_ram_refusal_keeps_the_pair(self):
        """A memory SERR is about the box, not the file: keep it for a later attempt."""
        self.svc.slot_save_auto = True
        self.svc.auto_save_session(self.ids, [1, 2], self.sampling())
        (session, _), = auto.list_entries(auto.auto_dir(self.dir.name))
        for refusal in (True, "typed", "io"):
            self.engine.fail_ram = refusal
            n = self.svc.auto_restore_session(self.ids + [1, 2, 3], self.sampling())
            self.assertEqual(n, 0)
            self.assertEqual([s for s, _ in auto.list_entries(auto.auto_dir(self.dir.name))], [session])
        self.engine.fail_ram = False
        n = self.svc.auto_restore_session(self.ids + [1, 2, 3], self.sampling())
        self.assertEqual(n, 2002)

    def test_batch_engine_disables_hooks(self):
        self.svc.slot_save_auto = True
        self.engine.batch = 2
        self.svc.auto_save_session(self.ids, [1, 2], self.sampling())
        self.assertEqual(self.engine.proc.sent, [])

    def test_server_side_evicts_to_max_count(self):
        self.svc.slot_save_max_count = 1
        self.svc.slot_save_auto = True
        self.svc.auto_save_session(make_ids(2000), [1], self.sampling())
        self.svc.auto_save_session(make_ids(2000, 50000), [2], self.sampling())
        self.assertEqual(len(auto.list_entries(auto.auto_dir(self.dir.name))), 1)

    def test_dead_engine_keeps_the_pair(self):
        self.svc.slot_save_auto = True
        self.svc.auto_save_session(self.ids, [1, 2], self.sampling())
        (session, _), = auto.list_entries(auto.auto_dir(self.dir.name))
        self.engine.fail_dead = True
        n = self.svc.auto_restore_session(self.ids + [1, 2, 3], self.sampling())
        self.assertEqual(n, 0)
        self.assertEqual([s for s, _ in auto.list_entries(auto.auto_dir(self.dir.name))], [session])


class StoreIndexTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.store = auto.auto_dir(self.dir.name)
        self.index = auto.StoreIndex()

    def tearDown(self):
        self.dir.cleanup()

    def put(self, ids):
        n = len(ids)
        session = auto.entry_name(auto.prefix_sha(ids, n), n)
        (self.store / session).write_bytes(b"x" * 10)
        auto.write_meta(self.store, session, {"model": MODEL, "keys": KEYS, "ntokens": n,
                                              "sha256": auto.prefix_sha(ids, n), "bytes": 10})
        return session

    def test_cached_identity_until_change(self):
        self.put(make_ids(1500))
        first = self.index.entries(self.store)
        again = self.index.entries(self.store)
        self.assertEqual(first, again)
        self.assertIsNot(first, again)
        self.put(make_ids(1500, 9000))
        second = self.index.entries(self.store)
        self.assertEqual(len(second), 2)

    def test_external_removal_refreshes(self):
        session = self.put(make_ids(1500))
        self.assertEqual(len(self.index.entries(self.store)), 1)
        (self.store / session).unlink()
        (self.store / auto.meta_name(session)).unlink()
        self.assertEqual(self.index.entries(self.store), [])


class IdleShutdown(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.engine = FakeEngine()
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.slot_save_path = self.dir.name
        self.svc.slot_save_auto = True
        self.svc.slot_save_min_tokens = 5
        self.ids = make_ids(100)

    def tearDown(self):
        self.dir.cleanup()

    def retain(self):
        self.svc._auto_last = (list(self.ids), [1, 2], self.sampling())

    def sampling(self):
        return {"temperature": 0.7}

    def auto_files(self):
        return [p for p in auto.auto_dir(self.dir.name).iterdir() if p.suffix == ".bin"]

    def deferred_turn(self):
        # A real solo Service.run, with only the token-producing part stubbed.
        # The HTTP request disables the immediate write, not the idle checkpoint.
        self.engine.generate = lambda *a, **k: (t for t in (65,))
        list(self.svc.run(self.ids, False, [], 1, {"strata_checkpoint": False}, threading.Event()))
        self.assertIsNotNone(self.svc._auto_last)
        self.assertEqual(self.auto_files(), [])
        self.svc.slot_save_idle_seconds = 0

    def test_negotiated_deferred_save_omits_generated_suffix(self):
        self.engine.poly_milestone_cap = 5
        self.svc.checkpoints.milestones = [20]
        self.engine.saved = len(self.ids) - 1
        self.engine.saved_marks = [self.engine.saved]
        self.deferred_turn()
        self.svc.auto_idle_save()
        commands = [s for s in self.engine.proc.stdin.sent if 'SAVE ' in s]
        self.assertEqual(len(commands), 1)
        self.assertTrue(commands[0].startswith('AUTOSAVE '), commands)
        files = self.auto_files()
        self.assertEqual(len(files), 1)
        meta = auto.read_meta(files[0].parent, files[0].name)
        self.assertEqual(meta['prefixes'], [[self.engine.saved, auto.prefix_sha(self.ids, self.engine.saved)]])

    def test_cap_zero_never_falls_back_to_full_automatic_save(self):
        # Even with physical marks available (e.g. explicit RESTORE of an old file).
        self.engine.poly_milestone_cap = 0
        self.engine.saved = len(self.ids)
        self.engine.saved_marks = [self.engine.saved]
        self.svc.checkpoints.milestones = []
        self.deferred_turn()
        self.svc.auto_idle_save()
        self.assertEqual(self.auto_files(), [])

    def test_idle_cannot_index_a_manual_restore_under_the_previous_turn(self):
        self.deferred_turn()
        path = Path(self.dir.name) / "other session.bin"
        path.write_bytes(b"manual")
        self.assertEqual(self.svc.slot_action("0", "restore", path.name)[0], 200)
        self.svc.auto_idle_save()
        self.assertEqual(self.auto_files(), [])
        self.assertEqual(path.read_bytes(), b"manual")

    def test_manual_refusal_preserves_the_deferred_turn(self):
        self.deferred_turn()
        path = Path(self.dir.name) / "other.bin"
        path.write_bytes(b"manual")
        self.engine.fail_ram = "typed"
        self.assertNotEqual(self.svc.slot_action("0", "restore", path.name)[0], 200)
        self.svc.auto_idle_save()
        self.assertEqual(len(self.auto_files()), 1)

    def test_no_tokens_after_ownership_change_cannot_flush_stale_ids(self):
        self.deferred_turn()
        self.engine.generate = lambda *a, **k: (t for t in ())
        list(self.svc.run(make_ids(101, 600), False, [], 1, {}, threading.Event()))
        self.svc.auto_save_at_shutdown()
        self.assertEqual(self.auto_files(), [])

    def test_shutdown_claims_the_turn_only_under_fifo(self):
        self.deferred_turn()
        svc = self.svc
        class Handoff:
            def acquire(self, **kw):
                # An in-flight manual RESTORE finishes while shutdown waits.
                svc._auto_last = None
                return True
            def release(self):
                pass
        svc.fifo = Handoff()
        svc.auto_save_at_shutdown()
        self.assertEqual(self.auto_files(), [])

    def test_cancelled_turn_can_still_flush_if_it_owns_the_slot(self):
        cancel = threading.Event()
        def gen(*a, **kw):
            yield 65
            cancel.set()
        self.engine.generate = gen
        list(self.svc.run(self.ids, False, [], 2, {}, cancel))
        self.assertEqual(self.auto_files(), [])
        self.svc.auto_save_at_shutdown()
        self.assertEqual(len(self.auto_files()), 1)

    def test_final_stop_drain_invalidates_a_nonfinite_turn(self):
        def gen(*a, **k):
            try:
                yield 65
                yield next(iter(self.svc.stop_ids))
            finally:
                self.engine.last = {"finish": "nonfinite"}
        self.engine.generate = gen
        list(self.svc.run(self.ids, False, [], 2, {}, threading.Event()))
        self.svc.auto_save_at_shutdown()
        self.assertEqual(self.auto_files(), [])

    def test_stop_drain_indexes_the_actual_native_tail(self):
        # A burst is already in the pipe when the server stops at its repeat
        # limit. Poly shows four tokens, commits only the first three. Do not
        # invent a shorter two-token digest or reveal the drained suffix.
        self.svc.repeat_stop_tokens = 2
        self.engine.can_stop = True
        emitted = [65, 65, 66, 67]
        for t in emitted:
            self.engine.lines.put(f"T {t}\n")
        self.engine.lines.put(f"DONE 4 {len(self.ids)} 3.0 4.0 cancel\n")
        full = self.ids + emitted
        self.engine.saved = len(full) - 1
        self.engine.saved_marks = [len(self.ids) - 1, len(full) - 1]
        events = list(self.svc.run(self.ids, False, [], 10, {}, threading.Event()))
        self.assertEqual(events[-1][1]["completion_tokens"], 2)
        self.assertEqual("".join(e.text or "" for kind, e in events if kind == "event"), "A")
        (name, meta), = auto.list_entries(auto.auto_dir(self.dir.name))
        self.assertEqual(name, auto.entry_name(auto.prefix_sha(full, len(full)), len(full)))
        self.assertEqual(auto.entry_pairs(meta)[0],
                         (len(full) - 1, auto.prefix_sha(full, len(full) - 1)))
        self.assertEqual(self.svc._auto_last[1], emitted)

    def test_unconfirmed_stop_does_not_save_or_arm(self):
        self.svc.repeat_stop_tokens = 2
        for line in ("ERR stopped after an engine error\n", None, "DONE 9 100 1 1 cancel\n",
                     "DONE 2 103 1 1 cancel\n", "T bad\n"):
            with self.subTest(line=line):
                self.engine.can_stop = True
                self.engine.lines.put("T 65\n")
                self.engine.lines.put("T 65\n")
                self.engine.lines.put(line)
                if line == "T bad\n":
                    self.engine.lines.put("DONE 3 100 1 1 cancel\n")
                list(self.svc.run(self.ids, False, [], 10, {}, threading.Event()))
                self.assertIsNone(self.svc._auto_last)
                self.svc.auto_save_at_shutdown()
                self.assertEqual(self.auto_files(), [])

    def test_cancel_drain_indexes_tokens_already_in_the_pipe(self):
        self.engine.can_stop = True
        cancel = threading.Event()
        full = self.ids + [65, 66, 67]
        for t in full[-3:]:
            self.engine.lines.put(f"T {t}\n")
        self.engine.lines.put(f"DONE 3 {len(self.ids)} 1 1 cancel\n")
        self.engine.saved = len(full) - 1
        self.engine.saved_marks = [len(full) - 1]
        events = self.svc.run(self.ids, False, [], 10, {}, cancel)
        self.assertEqual(next(events)[0], "event")
        cancel.set()
        self.assertEqual(list(events)[-1][1]["completion_tokens"], 1)
        self.assertEqual(self.auto_files(), [])
        self.svc.auto_save_at_shutdown()
        (name, meta), = auto.list_entries(auto.auto_dir(self.dir.name))
        self.assertEqual(name, auto.entry_name(auto.prefix_sha(full, len(full)), len(full)))
        self.assertEqual(auto.entry_pairs(meta), [(len(full) - 1, auto.prefix_sha(full, len(full) - 1))])

    def test_idle_uses_native_ids_after_reasoning_retry(self):
        # The server discards the first pass's EOS when closing </think> and
        # can rewrite an effort instruction. The engine saves the LAST GEN,
        # not the original prompt concatenated with the HTTP-visible tokens.
        from serve.server import HIGH_EFFORT
        from serve.test_reasoning_loop_recovery import RecordingEngine, Tokenizer
        for loop in (False, True):
            with self.subTest(loop=loop), tempfile.TemporaryDirectory() as folder:
                tok = Tokenizer()
                ids = tok.encode("<|im_start|>system\n" + HIGH_EFFORT + "<|im_end|>\n"
                                 "<|im_start|>user\nSolve this task<|im_end|>\n"
                                 "<|im_start|>assistant\n<think>\n", parse_special=True)
                first = "Need maybe Agent support agent seven b. " * 700 if loop else "Opening"
                engine = RecordingEngine(tok, [first, "Done.\n</think>\nAnswer."])
                service = Service(engine, tok, None)
                service.answer_room = False
                service.reasoning_loop_recovery = "recover"
                service.reasoning_close_retry = True
                service.slot_save_auto = True
                service.slot_save_path = folder
                service.slot_save_min_tokens = 5
                def save(action, path):
                    self.assertEqual(action, "save")
                    Path(path).write_bytes(b"fixture")
                    n = len(engine.last_prompt) + len(engine.script) - 1  # stop token not committed
                    return {"tokens": n, "checkpoints": [n], "bytes": 7, "ms": 1.0}
                engine.session_file = save
                list(service.run(ids, True, [], 4096, {"strata_checkpoint": loop}, threading.Event()))
                self.assertEqual(len(engine.calls), 2)
                if not loop:
                    self.assertEqual(auto.list_entries(auto.auto_dir(folder)), [])
                service.auto_save_at_shutdown()
                (name, meta), = auto.list_entries(auto.auto_dir(folder))
                native = engine.last_prompt + engine.script
                self.assertEqual(name, auto.entry_name(auto.prefix_sha(native, len(native)), len(native)))
                self.assertEqual(auto.entry_pairs(meta),
                                 [(len(native) - 1, auto.prefix_sha(native, len(native) - 1))])

    def test_failed_or_empty_continuation_does_not_arm_first_pass(self):
        from serve.server import EngineDied, EngineNonFinite
        for problem in (None, ValueError("refused"), EngineDied("failed"), EngineNonFinite("bad")):
            with self.subTest(problem=problem):
                calls = []
                def gen(prompt, *args, **kwargs):
                    calls.append(prompt)
                    if len(calls) == 1:
                        yield 65
                        yield next(iter(self.svc.stop_ids))
                    elif problem:
                        raise problem
                self.svc.reasoning_close_retry = True
                self.engine.generate = gen
                try:
                    list(self.svc.run(self.ids, True, [], 128, {}, threading.Event()))
                except (ValueError, EngineDied) as e:
                    self.assertIs(e, problem)
                self.assertEqual(len(calls), 2)
                self.assertIsNone(self.svc._auto_last)
                self.svc.auto_save_at_shutdown()
                self.assertEqual(self.auto_files(), [])

    def test_reload_before_auto_restore_and_recover_if_restore_is_fatal(self):
        self.engine.saved = len(self.ids)
        self.svc.auto_save_session(self.ids, [], {})
        self.engine.proc = None                          # unloaded since the HTTP layer called load()
        self.engine.unloaded = True
        restarts = []
        def restart():
            restarts.append(1)
            self.engine.proc = FakeProc(self.engine)
            if len(restarts) == 1:
                self.engine.proc.write = lambda cmd: self.engine.lines.put("FATAL device write failed\n")
            self.engine.unloaded = self.engine.ended = False
        self.engine.restart = restart
        def generate(*args, **kwargs):
            self.assertEqual(len(restarts), 2)
            yield 65
        self.engine.generate = generate
        list(self.svc.run(self.ids + [44], False, [], 1, {"strata_checkpoint": False}, threading.Event()))
        self.assertEqual(self.svc.status["queued"], 0)
        self.assertFalse(self.svc.status["busy"])
        self.assertEqual(len(self.auto_files()), 1)

    def test_idle_flush_after_timeout(self):
        self.retain()
        self.svc.last_request_at = time.time() - 3600
        self.svc.slot_save_idle_seconds = 60
        self.svc.auto_idle_save()
        self.assertEqual(len(self.auto_files()), 1)

    def test_idle_skips_recent_activity_and_repeats(self):
        self.retain()
        self.svc.last_request_at = time.time()
        self.svc.slot_save_idle_seconds = 60
        self.svc.auto_idle_save()
        self.assertEqual(self.auto_files(), [])
        self.svc.last_request_at = time.time() - 3600
        self.svc.auto_idle_save()
        self.assertEqual(len(self.auto_files()), 1)
        self.svc.auto_idle_save()
        self.assertEqual(len(self.auto_files()), 1)

    def test_idle_disabled(self):
        self.retain()
        self.svc.last_request_at = time.time() - 3600
        self.svc.slot_save_idle_seconds = -1
        self.svc.auto_idle_save()
        self.assertEqual(self.auto_files(), [])

    def test_idle_busy_keeps_armed(self):
        self.retain()
        self.svc.last_request_at = time.time() - 3600
        self.svc.slot_save_idle_seconds = 60
        self.assertTrue(self.svc.fifo.acquire(blocking=False))
        try:
            self.svc.auto_idle_save()
        finally:
            self.svc.fifo.release()
        self.assertEqual(self.auto_files(), [])
        self.assertIsNotNone(self.svc._auto_last)
        self.svc.auto_idle_save()
        self.assertEqual(len(self.auto_files()), 1)
        self.assertIsNone(self.svc._auto_last)

    def test_shutdown_saves_once(self):
        self.retain()
        self.svc.auto_save_at_shutdown()
        self.assertEqual(len(self.auto_files()), 1)
        self.svc.auto_save_at_shutdown()
        self.assertEqual(len(self.auto_files()), 1)
        self.assertIsNone(self.svc._auto_last)

    def test_start_auto_idle_only_when_wanted(self):
        started = []
        real = threading.Thread

        class Probe(real):
            def start(self):
                started.append(self.name)

        threading.Thread = Probe
        try:
            self.svc.start_auto_idle()
            self.svc.slot_save_auto = False
            self.svc.start_auto_idle()
        finally:
            threading.Thread = real
        self.assertEqual(started, ["auto-slot-idle"])


class SessionMockEngine(MockEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.saved: list[str] = []
        self.restored: list[str] = []

    def turn_key(self, ids):
        return f" turn_at={len(ids) - 7}" if len(ids) > 7 else ""

    def session_file(self, action, path):
        if action == "save":
            Path(path).write_bytes(b"x" * 64)
            self.saved.append(Path(path).name)
            return {"tokens": 100, "bytes": 64, "ms": 1.0}
        Path(path).read_bytes()
        self.restored.append(Path(path).name)
        return {"tokens": 100, "bytes": 64, "ms": 1.0}


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        cls.engine = SessionMockEngine(tok, "Hello!", max_context=32768)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.slot_save_path = cls.dir.name
        cls.svc.slot_save_auto = True
        cls.svc.slot_save_min_tokens = 5
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.dir.cleanup()

    def chat(self, messages):
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps({"model": "x", "max_tokens": 16, "messages": messages}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())

    def test_repeat_reuses_and_followup_extends(self):
        first = [{"role": "user", "content": "hello world, this is a test"}]
        s, b = self.chat(first)
        self.assertEqual(s, 200, b)
        self.assertEqual(len(self.engine.saved), 1)
        s, b = self.chat(first)
        self.assertEqual(s, 200, b)
        self.assertEqual(len(self.engine.restored), 1)
        self.assertEqual(len(self.engine.saved), 1)
        follow = first + [{"role": "assistant", "content": b["choices"][0]["message"]["content"]},
                          {"role": "user", "content": "and again, please"}]
        s, b = self.chat(follow)
        self.assertEqual(s, 200, b)
        self.assertEqual(len(self.engine.saved), 2)
        self.assertEqual(len(self.engine.restored), 2)


if __name__ == "__main__":
    unittest.main()
