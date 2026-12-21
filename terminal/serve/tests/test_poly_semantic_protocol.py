"""Cross-check the current Poly server against the Qwen engine wire contract.

Run with Python 3, Jinja2 and regex:
    POLY_SERVER_ROOT=/path/to/PolyStrata-main python -B test_poly_semantic_protocol.py

Uses the actual server with a synthetic stdin/stdout engine. This checks negotiation,
command emission and save indexing, not execution of the native binary or GPU state.

To also run the opt-in GPU smoke test, set POLY_QWEN_ENGINE_ARGV to a JSON
array: absolute executable followed by the isolated launcher options (including
the model/LoRA and enough --prompt-cache slots for four marks and the prompt
boundary). Omit --serve (the server supplies it). No original session/cache
directories or chat input are needed. Run twice with streaming SAVE/RESTORE on
and off to exercise both paths. The current server applies its startup timeout;
the smoke test sets a 180-second protocol silence timeout after startup.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock

if not (server_root := os.environ.get("POLY_SERVER_ROOT")):
    raise unittest.SkipTest("requires POLY_SERVER_ROOT pointing to the separate Poly server checkout")
sys.path.insert(0, str(Path(server_root).resolve()))

from serve import slot_save_auto
from serve.server import ByteTokenizer, ChatTemplate, Service, StrataEngine
from serve.test_late_system import NATIVE


WIRE_ENGINE = r'''
import json
from pathlib import Path
import sys

log, cap, fault = sys.argv[2:5]
print("READY 8192 stop hold holdb" + (" poly_milestones=" + cap if cap != "-" else ""), flush=True)
ids, marks = [], []
for line in sys.stdin:
    parts = line.strip().split()
    if not parts or parts[0] == "QUIT":
        break
    command = parts[0]
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps(line.rstrip("\n")) + "\n")
    if command == "GEN":
        keys = dict(k.split("=", 1) for k in parts[2:-1])
        ids = parts[-1].split(",")
        marks = list(map(int, filter(None, keys.get("checkpoints", "").split(","))))
        print(f"T 90\nDONE 1 {len(ids)} 1 1 stop", flush=True)
    elif command in ("AUTOSAVE", "SAVE", "RESTORE"):
        path = Path(line.strip().partition(" ")[2])
        if command == "RESTORE":
            print(f"RESTORED {int(path.read_text())} 4 0.1", flush=True)
            continue
        length = len(ids) - 1 if command == "AUTOSAVE" else len(ids) + 1
        path.write_text(str(length))
        if command == "AUTOSAVE":
            saved = sorted(set([*(marks[1:] if fault == "drop" else marks), length]))
            if fault == "omit-tail":
                saved = saved[:-1]
            print("INFO session_checkpoints=" + ",".join(map(str, saved)), flush=True)
        print(f"SAVED {length} {path.stat().st_size} 0.1", flush=True)
    else:
        print("ERR unexpected command", flush=True)
'''


@unittest.skipIf(os.name == "nt", "the synthetic executable uses a POSIX shebang")
class SemanticProtocol(unittest.TestCase):
    def make_service(self, cap="5", fault="no"):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        template = root / "template.jinja"
        template.write_text(NATIVE, encoding="utf-8")
        stub = root / "wire_engine.py"
        stub.write_text("#!" + sys.executable + "\n" + WIRE_ENGINE, encoding="utf-8")
        stub.chmod(0o700)
        self.log = root / "wire.log"
        engine = StrataEngine(str(stub), [str(self.log), cap, fault])
        self.addCleanup(engine.close)
        self.service = Service(engine, ByteTokenizer(), ChatTemplate(template))
        self.service.slot_save_path = str(root / "slots with spaces")
        self.service.slot_save_auto = True
        self.service.slot_save_min_tokens = 1
        return engine

    def turn(self, turns=11, sampling=None):
        history = [{"role": "system", "content": "system"}]
        for i in range(turns):
            history += [{"role": "user", "content": f"user {i}"},
                        {"role": "assistant", "content": f"assistant {i}"}]
        history.append({"role": "user", "content": "next question"})
        ids, _, n = self.service.prepare(history, None, {}, max_new=2)
        list(self.service.run(ids, False, None, n, sampling or {}, threading.Event()))
        gen = next(x for x in self.commands() if x.startswith("GEN "))
        fields = gen.split()
        self.assertEqual(list(map(int, fields[-1].split(","))), ids)
        return ids, dict(k.split("=", 1) for k in fields[2:-1])

    def commands(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def store_entries(self):
        return slot_save_auto.list_entries(self.service._auto_store())

    def save_if_pending(self):
        if not any(cmd.startswith(("SAVE ", "AUTOSAVE ")) for cmd in self.commands()):
            self.assertIsNotNone(self.service._auto_last)
            self.service.auto_save_session(*self.service._auto_last)

    def test_negotiation_four_marks_prompt_only_save_and_restore(self):
        engine = self.make_service()
        self.assertEqual(engine.poly_milestone_cap, 5)
        self.assertFalse(engine.poly_prompt_end_v1 or engine.poly_auto_v1)
        ids, gen = self.turn()
        self.assertEqual(gen["milestone"], "1")
        marks = list(map(int, gen["checkpoints"].split(",")))
        self.assertEqual(len(marks), 4)
        boundary = len(ids) - 1
        self.assertTrue(all(0 < p < boundary for p in marks))
        self.save_if_pending()
        self.assertEqual(len(self.store_entries()), 1)
        slot, meta = self.store_entries()[0]
        self.assertEqual(meta["saved_tokens"], boundary)
        path = str(self.service._auto_store() / slot)
        self.assertIn(f"AUTOSAVE {path}", self.commands())
        self.assertEqual(engine.session_file("restore", path)["tokens"], boundary)

    def test_sidecar_indexes_reported_positions_not_requested_ones(self):
        self.make_service(fault="drop")
        ids, gen = self.turn()
        requested = list(map(int, gen["checkpoints"].split(",")))
        self.save_if_pending()
        _, meta = self.store_entries()[0]
        expected = set(requested[1:] + [len(ids) - 1])
        self.assertEqual({length for length, _ in slot_save_auto.entry_pairs(meta)}, expected)

    def test_wrong_reported_prompt_boundary_refuses_sidecar(self):
        self.make_service(fault="omit-tail")
        self.turn()
        self.save_if_pending()
        self.assertTrue(any(x.startswith("AUTOSAVE ") for x in self.commands()))
        self.assertEqual(self.store_entries(), [])

    def test_legacy_and_prompt_end_fallback(self):
        engine = self.make_service("-")
        self.assertIsNone(engine.poly_milestone_cap)
        ids, gen = self.turn()
        self.assertNotIn("milestone", gen)
        self.assertNotIn("end_mode", gen)
        self.assertLessEqual(len(gen.get("checkpoints", "").split(",")), 3)
        self.save_if_pending()
        self.assertTrue(any(x.startswith("SAVE ") for x in self.commands()))
        with self.assertRaisesRegex(ValueError, "did not advertise"):
            engine.session_file("save", "unused", prompt_only=True)
        with self.assertRaisesRegex(ValueError, "needs an updated solo"):
            self.service._select_prompt_end(ids, {}, engine.poly_milestone_cap)

    def test_advertised_zero_disables_automatic_save_but_not_manual(self):
        engine = self.make_service("0")
        self.assertEqual(engine.poly_milestone_cap, 0)
        ids, gen = self.turn()
        self.assertNotIn("milestone", gen)
        self.assertNotIn("checkpoints", gen)
        self.service.auto_save_session(ids, [90], {})
        self.assertFalse(any(x.startswith(("SAVE ", "AUTOSAVE ")) for x in self.commands()))
        path = self.log.with_name("manual file.bin")
        self.assertGreater(engine.session_file("save", str(path))["tokens"], len(ids))
        self.assertIn(f"SAVE {path}", self.commands())

    def test_one_shot_uses_only_retain_and_does_not_save(self):
        self.make_service()
        _, gen = self.turn(sampling={"strata_checkpoint": False})
        self.assertEqual(gen["milestone"], "1")
        self.assertEqual(gen["ckpt"], "0")
        self.assertNotIn("checkpoints", gen)
        self.assertEqual(len(gen["retain"].split(",")), 4)
        self.assertFalse(any(x.startswith(("SAVE ", "AUTOSAVE ")) for x in self.commands()))


@unittest.skipUnless(os.environ.get("POLY_QWEN_ENGINE_ARGV"), "no opt-in native Qwen executable")
class NativeSemanticProtocol(unittest.TestCase):
    def test_native_semantic_save_restore_and_diverge(self):
        # This process is deliberately separate from a running user server. Use
        # absolute paths for the executable, model, LoRA, and any dependencies.
        # StrataEngine adds --serve itself. Never pass user session/cache paths.
        argv = json.loads(os.environ["POLY_QWEN_ENGINE_ARGV"])
        if (not isinstance(argv, list) or not argv or not all(isinstance(a, str) and a for a in argv)
                or not Path(argv[0]).is_absolute()):
            self.fail("POLY_QWEN_ENGINE_ARGV must be a JSON string array with an absolute executable")
        if any(a.partition("=")[0] in ("--serve", "--session-dir") for a in argv[1:]):
            self.fail("Do not supply --serve or --session-dir to this isolated test")
        with tempfile.TemporaryDirectory() as root:
            engine = StrataEngine(argv[0], argv[1:], cwd=root)
            try:
                engine.silence_s = 180.0
                self.assertEqual(engine.batch, 0)
                self.assertGreaterEqual(engine.poly_milestone_cap or 0, 5)
                self.assertFalse(engine.poly_prompt_end_v1)
                ids = list(range(100, 164))   # synthetic, in-vocabulary Qwen tokens
                marks = [12, 24, 36, 48]
                sampling = {"strata_milestone": True, "strata_checkpoints": marks}

                def generate(tokens):
                    reply = [t for t in engine.generate(tokens, 1, sampling, threading.Event())
                             if t is not None]
                    self.assertEqual(len(reply), 1)
                    self.assertNotEqual(engine.last["finish"], "nonfinite")

                generate(ids)
                path = str(Path(root) / "prompt snapshot.bin")
                saved = engine.session_file("save", path, prompt_only=True)
                self.assertEqual(saved["tokens"], len(ids) - 1)
                self.assertEqual(saved["checkpoints"], marks + [len(ids) - 1])
                self.assertGreater(saved["bytes"], 0)
                restored = engine.session_file("restore", path)
                self.assertEqual(restored["tokens"], len(ids) - 1)
                generate(ids[:48] + list(range(200, 216)))
                self.assertEqual(engine.reused, 48, "divergent suffix must resume at the fourth mark")
            finally:
                engine.close()


@unittest.skipUnless(os.environ.get("POLY_QWEN_DF2_BASELINE_ARGV") and os.environ.get("POLY_QWEN_DF2_PACK"),
                     "no opt-in native Qwen/LoRA and DFlash2 paths")
class NativeDraftParity(unittest.TestCase):
    def test_native_dflash2_greedy_parity_and_proposals_with_lora_off_and_on(self):
        argv = json.loads(os.environ["POLY_QWEN_DF2_BASELINE_ARGV"])
        if (not isinstance(argv, list) or not argv or not all(isinstance(a, str) and a for a in argv)
                or not Path(argv[0]).is_absolute()):
            self.fail("POLY_QWEN_DF2_BASELINE_ARGV must be a JSON string array with an absolute executable")
        pack = Path(os.environ["POLY_QWEN_DF2_PACK"])
        self.assertTrue(pack.is_absolute(), "use an absolute DFlash2 pack path")
        names = {a.partition("=")[0] for a in argv[1:]}
        self.assertEqual(argv[1:].count("--lora"), 1, "supply one output-head-only --lora fixture")
        self.assertFalse(names & {"--serve", "--spec", "--mtp", "--mtp-draft-vocab", "--draft",
                                  "--draft-model", "--draft-fallback", "--draft-tap", "--pipeline-windows",
                                  "--session-dir", "--batch", "--slots", "--lookup", "--lookup-chain",
                                  "--suffix-draft", "--lookup-max-t", "--lora-scaled"},
                         "pass isolated common arguments only, without drafting, slot and cache paths")
        adapter_index = argv.index("--lora") + 1
        self.assertLess(adapter_index, len(argv), "missing --lora fixture path")
        adapter = Path(argv[adapter_index])
        self.assertTrue(adapter.is_absolute(), "use an absolute output-head-only adapter path")
        with mock.patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "tools"), *sys.path]):
            from gguf_reader import GGUFFile
        self.assertEqual({t.name for t in GGUFFile(adapter).tensors},
                         {"output.weight.lora_a", "output.weight.lora_b"},
                         "this gate needs an output-head-only GGUF; other adapted layers could hide a dropped head")
        common = argv[1:] + ["--pipeline-windows", "0", "--suffix-draft", "0", "--lookup-max-t", "0"]
        prompt = json.loads(os.environ["POLY_QWEN_DF2_TEST_IDS"]) if "POLY_QWEN_DF2_TEST_IDS" in os.environ else [
            100 + i % 64 for i in range(256)]
        self.assertTrue(isinstance(prompt, list) and prompt and
                        all(type(t) is int and 0 <= t < 248320 for t in prompt), "expected Qwen4 token IDs")
        native_projection_key = StrataEngine.projection_key

        def projection_key(sampling):
            # External Poly server versions may predate this branch's per-turn
            # LoRA key. Supply only that key if the actual encoder omits it.
            key = native_projection_key(sampling)
            return key if " lora=" in key else key + f" lora={int(sampling['lora'])}"

        def run(args, expect_drafts):
            results = {}
            with tempfile.TemporaryDirectory() as root:
                log = Path(root) / "engine.log"
                engine = StrataEngine(argv[0], args, cwd=root, log=str(log),
                                      env={**os.environ, "STRATA_DF2_HEAD": "native", "STRATA_DRAFT_LOG": "1"})
                try:
                    engine.silence_s = 180.0
                    self.assertEqual(engine.batch, 0)
                    for enabled in (False, True):
                        with self.subTest(dflash2=expect_drafts, lora=enabled):
                            sampling = {"temperature": 0.0, "seed": 1, "lora": enabled, "strata_checkpoint": False}
                            with mock.patch.object(StrataEngine, "projection_key", staticmethod(projection_key)):
                                tokens = [t for t in engine.generate(prompt, 64, sampling, threading.Event())
                                          if t is not None]
                            self.assertTrue(tokens)
                            self.assertNotEqual(engine.last["finish"], "nonfinite")
                            offered = engine.last.get("drafts_offered")
                            self.assertIsNotNone(offered, "native DONE must report draft statistics")
                            if expect_drafts:
                                self.assertGreater(offered, 0, "an engine that never proposed a draft does not pass")
                            else:
                                self.assertEqual(offered, 0, "baseline is not draft-free")
                            results[enabled] = tokens
                finally:
                    engine.close()
                diagnostics = log.read_text(encoding="utf-8", errors="replace")
                if expect_drafts:
                    self.assertIn("DFlash2 drafter on (", diagnostics)
                    self.assertIn("no MTP layer is loaded (--draft-fallback none)", diagnostics)
                    self.assertEqual(diagnostics.count(" drafter=dflash2 "), 2)
                    self.assertNotIn(" drafter=mtp ", diagnostics)
                else:
                    self.assertNotIn("DFlash2 drafter on (", diagnostics)
            return results

        baseline = run(common + ["--draft", "mtp", "--spec", "1"], False)  # MTP not loaded (no --mtp)
        self.assertNotEqual(baseline[False], baseline[True],
                            "head-only fixture did not change greedy tokens; use test IDs that show its effect")
        dflash = run(common + ["--draft", "dflash2", "--draft-model", str(pack),
                               "--draft-tap", "block-input", "--draft-fallback", "none", "--spec", "6"], True)
        self.assertEqual(dflash, baseline, "DFlash2 must preserve the target's greedy token IDs for each LoRA state")


if __name__ == "__main__":
    unittest.main()
