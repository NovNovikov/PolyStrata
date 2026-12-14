"""Model-free protocol checks for the DeepSeek prefill diagnostic."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import ds4_prefill_diagnose as d


FAKE = r'''
import sys
state = []
print("READY 65536 stop", flush=True)
for line in sys.stdin:
    if line.strip() == "QUIT": break
    ids = list(map(int, line.strip().split()[-1].split(",")))
    reused = len(state) if state and len(state) < len(ids) and ids[:len(state)] == state else 0
    state = ids
    print("PP %d %d 2 300 0" % (len(ids),len(ids)), flush=True)
    print("T 42", flush=True)
    print("DONE 1 %d 10.0 1.0 length 0 0 %d 0 0" % (len(ids),reused), flush=True)
'''


class DiagnosticTest(unittest.TestCase):
    def test_parser(self):
        d0 = d.parse_done("DONE 1 32 12.5 0.1 length 0 0 24 0 0")
        self.assertEqual((d0["prompt_tokens"], d0["reused"], d0["prompt_ms"]), (32, 24, 12.5))
        with self.assertRaises(ValueError):
            d.parse_done("DONE 1")

    def test_engine_fresh_then_reuse_and_reject_wrong_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "fake.py"
            script.write_text(FAKE, encoding="utf-8")
            with open(os.devnull, "w") as err:
                e = d.Engine([sys.executable, "-u", str(script)], None, os.environ.copy(), err, 10)
                try:
                    a = [1, 2, 3]
                    b = [4, 5]
                    self.assertEqual(e.request(a, 0)["reused"], 0)
                    r = e.request(a + b, len(a))
                    self.assertEqual(r["progress"], ["PP 5 5 2 300 0"])
                    self.assertEqual(r["ids_sha256"], d.ids_hash(a + b))
                    with self.assertRaisesRegex(RuntimeError, "Invalid test state"):
                        e.request([9], 1)
                finally:
                    e.close()

    def test_interleaved_cases_are_identical_and_balanced(self):
        a = [1, 2]
        tails = {"words": [3, 4], "technical": [5, 6]}
        rows = list(d.cases(a, tails, 3))
        self.assertEqual(len(rows), 18)
        for rnd in range(1, 4):
            group = [r for r in rows if r[0] == rnd]
            self.assertEqual(len({(r[1], r[2]) for r in group}), 6)
            for _, kind, _, prefix, tail in group:
                self.assertEqual(prefix + tail, a + tails[kind])

    def test_complete_plan_copies_profile_and_writes_all_results(self):
        class FakeTokenizer:
            tokens = ["a", "b", "c", "d", "e", "f", "g"]

        class FakeEngine:
            def __init__(self, cmd, cwd, env, stderr, timeout):
                self.ready_lines = ["READY 100 stop"]
                self.requests = []

            def request(self, ids, expected_reuse):
                self.requests.append((ids[:], expected_reuse))
                return {"prompt_ms": 10.0, "reused": expected_reuse, "generated": 1,
                        "prompt_tokens": len(ids), "ids_sha256": d.ids_hash(ids), "progress": []}

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pack = root / "pack"
            pack.mkdir()
            original = pack / "expert-profile.bin"
            original.write_bytes(b"profile")
            cfg = root / "config.json"
            cfg.write_text(json.dumps({"exe": sys.executable, "args": ["--pack", str(pack)],
                                       "tokenizer": str(root)}), encoding="utf-8")
            output = root / "results"
            with mock.patch.object(d.Tokenizer, "from_dir", return_value=FakeTokenizer()), \
                 mock.patch.object(d, "build_inputs", return_value=([1, 2], {"words": [3, 4], "technical": [5, 6]})), \
                 mock.patch.object(d, "Engine", FakeEngine):
                self.assertEqual(d.main(["--config", str(cfg), "--out", str(output), "--rounds", "1"]), 0)
            self.assertEqual(original.read_bytes(), b"profile")
            self.assertEqual((output / "expert-profile.bin").read_bytes(), b"profile")
            rows = [json.loads(x) for x in (output / "requests.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 6)
            self.assertEqual(len(json.loads((output / "summary.json").read_text())), 6)
            self.assertEqual(json.loads((output / "input-ids.json").read_text())["prefix"], [1, 2])
            with self.assertRaises(FileExistsError):
                output.mkdir(exist_ok=False)


if __name__ == "__main__":
    unittest.main()
