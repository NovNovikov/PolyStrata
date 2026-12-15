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
import sys, time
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
    time.sleep(0.03)
    print("forward_chunks n %d nc 1 per %d yoco -1 keep 0 skip_rows 0 (after 0, first point at row -1)" % (len(ids), len(ids)), file=sys.stderr, flush=True)
    print("maya ds4 serve: prompt %d tokens = %d reused + %d read in 10 ms (100.0 tok/s), 1 generated in 1 ms (1 tok/s); CPU lane 1%% of the experts" % (len(ids), reused, len(ids)-reused), file=sys.stderr, flush=True)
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
                    self.assertEqual(r["diagnostics"]["forward_chunks"][0]["tokens"], 5)
                    self.assertTrue(r["stderr"][-1].startswith("maya ds4 serve: prompt 5"))
                    with self.assertRaisesRegex(RuntimeError, "Invalid test state"):
                        e.request([9], 1)
                finally:
                    e.close()

    def test_interleaved_cases_are_identical_and_balanced(self):
        a = [1, 2]
        tails = {"words": [3, 4], "technical": [5, 6]}
        rows = list(d.cases(a, tails, 3))
        self.assertEqual(len(rows), 24)
        for rnd in range(1, 4):
            group = [r for r in rows if r[0] == rnd]
            self.assertEqual(len({(r[1], r[2]) for r in group}), 8)
            for _, kind, _, prefix, tail in group:
                self.assertEqual(prefix + tail, a + tails[kind])
        self.assertEqual(len(list(d.cases(a, tails, 3, skip_full=True))), 12)

    def test_mismatched_stderr_summary_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "bad_fake.py"
            script.write_text(FAKE.replace("len(ids)-reused)", "len(ids)-reused+1)"), encoding="utf-8")
            with open(os.devnull, "w") as err:
                e = d.Engine([sys.executable, "-u", str(script)], None, os.environ.copy(), err, 10)
                try:
                    with self.assertRaisesRegex(RuntimeError, "stderr summary does not match DONE"):
                        e.request([1, 2, 3], 0)
                finally:
                    e.close()

    def test_stream_and_chunk_diagnostics(self):
        lines = ["forward_chunks n 4096 nc 4 per 1024 yoco 20 keep 2668 skip_rows 1428 (after 0, first point at row -1)",
                 "ds4 prompt stream, CUDA0: 4096 tokens in 1234 ms; 72 experts streamed: 40 from the files (1.2 GB, 0.97 GB/s: 0.4 GB from the disk unbuffered, 0.8 GB through the page cache), 22 from RAM (0.7 GB), 10 again from the layer cache (layer-major, 4 chunks, 2.0 GB of RAM); 9 likely ones queued early, 2 of them unpicked; the compute waited 42 ms for reads",
                 "ds4 prof  sparse attention                        12.3 ms   5.1%"]
        got = d.parse_diagnostics(lines)
        self.assertEqual(got["forward_chunks"][0]["skip_rows"], 1428)
        self.assertEqual(got["prompt_stream"][0]["streamed_blocks"], 72)
        self.assertEqual(got["prompt_stream"][0]["layer_cache_blocks"], 10)
        self.assertEqual(got["prompt_stream"][0]["unused_early_blocks"], 2)
        self.assertEqual(got["gpu_profile_stages"][0]["gpu_ms"], 12.3)
        self.assertIsNone(got["actual_pcie_bytes"])

    def test_tail_timing_requires_verified_boundaries_and_flow(self):
        stream = {"tokens": 4, "elapsed_ms": 19.0}
        result = {"diagnostics": {"forward_chunks": [{"tokens": 16}, {"tokens": 4}], "prompt_stream": [stream]}}
        self.assertEqual(d.tail_pass(result, "fresh_full_split", 16, 4)["flow_pass_ms"], 19.0)
        self.assertFalse(d.tail_pass(result, "fresh_full", 16, 4)["available"])
        self.assertFalse(d.tail_pass(result, "continued", 16, 4)["available"])
        result["diagnostics"]["forward_chunks"] = [{"tokens": 4}]
        self.assertTrue(d.tail_pass(result, "continued", 16, 4)["available"])
        result["diagnostics"]["prompt_stream"].append(stream)
        self.assertFalse(d.tail_pass(result, "continued", 16, 4)["available"])

    def test_instrumented_feed_and_dma_are_attributed(self):
        lines = ["ds4 prefill dma CUDA0 chunk=2 blocks=5 calls=15 bytes=12345 unique=3 repeats=2 read_wait_ms=8.125",
                 "ds4 prefill dma total CUDA0 blocks=5 unique=3 repeats=2 scope=flow-h2d-enqueued",
                 "ds4 prefill chunk GPU0 chunk=2 between_ms=1.500 attn_rest_ms=4.200 shared_ms=2.000 moe_wait_ms=9.000 engram_ms=1.000 attn_mhc_ms=2.000 attn_proj_ms=3.000 compressor_ms=4.000 q_rope_ms=5.000 sparse_ms=6.000 router_ms=7.000 scope=gpu-stream-events",
                 "ds4 prefill feed pos=0 tokens=16 took=16 final=0 marks=0 ms=31.000 ok=1",
                 "ds4 prefill feed pos=16 tokens=4 took=4 final=1 marks=0 ms=12.500 ok=1"]
        diag = d.parse_diagnostics(lines)
        self.assertEqual(diag["flow_h2d_by_chunk"][0]["h2d_bytes"], 12345)
        self.assertEqual(diag["flow_h2d_by_chunk"][0]["read_wait_ms"], 8.125)
        self.assertEqual(diag["flow_h2d_totals"][0]["repeated_pairs"], 2)
        self.assertEqual(diag["gpu_chunks"][0]["moe_wait_ms"], 9.0)
        self.assertEqual(diag["passes"][0]["flow_h2d_by_chunk"][0]["chunk"], 2)
        self.assertEqual(diag["passes"][1]["flow_h2d_by_chunk"], [])
        self.assertEqual(d.tail_pass({"diagnostics": diag}, "fresh_full_split", 16, 4)["feed_wall_ms"], 12.5)
        diag["feeds"][-1]["took"] = 3
        self.assertFalse(d.tail_pass({"diagnostics": diag}, "fresh_full_split", 16, 4)["available"])

    def test_complete_plan_copies_profile_and_writes_all_results(self):
        class FakeTokenizer:
            tokens = ["a", "b", "c", "d", "e", "f", "g"]

        class FakeEngine:
            def __init__(self, cmd, cwd, env, stderr, timeout):
                self.ready_lines = ["READY 100 stop"]
                self.requests = []

            def request(self, ids, expected_reuse, mark=None):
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
            snapshot = root / "snapshot.bin"
            snapshot.write_bytes(b"fixed snapshot")
            cfg = root / "config.json"
            cfg.write_text(json.dumps({"exe": sys.executable, "args": ["--pack", str(pack)],
                                       "tokenizer": str(root)}), encoding="utf-8")
            output = root / "results"
            with mock.patch.object(d.Tokenizer, "from_dir", return_value=FakeTokenizer()), \
                 mock.patch.object(d, "build_inputs", return_value=([1, 2], {"words": [3, 4], "technical": [5, 6]})), \
                 mock.patch.object(d, "Engine", FakeEngine):
                self.assertEqual(d.main(["--config", str(cfg), "--out", str(output), "--rounds", "1", "--initial-profile", str(snapshot)]), 0)
            self.assertEqual(original.read_bytes(), b"profile")
            self.assertEqual(snapshot.read_bytes(), b"fixed snapshot")
            self.assertEqual((output / "expert-profile.bin").read_bytes(), b"fixed snapshot")
            rows = [json.loads(x) for x in (output / "requests.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 8)
            self.assertEqual(len(json.loads((output / "summary.json").read_text())), 8)
            self.assertEqual(json.loads((output / "input-ids.json").read_text())["prefix"], [1, 2])
            with self.assertRaises(FileExistsError):
                output.mkdir(exist_ok=False)

    def test_skip_full_end_to_end(self):
        class FakeTokenizer:
            tokens = ["a", "b", "c", "d", "e", "f", "g"]

        class FakeEngine:
            ready_lines = ["READY 100 stop"]
            def __init__(self, *args):
                pass
            def request(self, ids, expected_reuse, mark=None):
                if mark is not None:
                    raise AssertionError("skip-full must never request a split")
                return {"prompt_ms": 1.0, "reused": expected_reuse, "generated": 1,
                        "prompt_tokens": len(ids), "ids_sha256": d.ids_hash(ids), "progress": []}
            def close(self):
                pass

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pack = root / "pack"
            pack.mkdir()
            cfg = root / "config.json"
            cfg.write_text(json.dumps({"exe": sys.executable, "args": ["--pack", str(pack)],
                                       "tokenizer": str(root)}), encoding="utf-8")
            output = root / "results"
            with mock.patch.object(d.Tokenizer, "from_dir", return_value=FakeTokenizer()), \
                 mock.patch.object(d, "build_inputs", return_value=([1, 2], {"words": [3, 4], "technical": [5, 6]})), \
                 mock.patch.object(d, "Engine", FakeEngine):
                self.assertEqual(d.main(["--config", str(cfg), "--out", str(output), "--rounds", "1", "--skip-fresh-full"]), 0)
            rows = [json.loads(x) for x in (output / "requests.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 4)
            self.assertEqual({r["mode"] for r in rows}, {"continued", "fresh_tail"})
            self.assertTrue((output / "warmup.json").exists())



if __name__ == "__main__":
    unittest.main()
