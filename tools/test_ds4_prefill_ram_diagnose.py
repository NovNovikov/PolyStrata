"""Synthetic checks for the RAM-only prefill diagnostic."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import ds4_prefill_ram_diagnose as d
from test_ds4_prefill_diagnose import FAKE


class RamValidationTest(unittest.TestCase):
    def test_normalizes_effective_launcher_options_without_mutating_config(self):
        opts = ["--dspark", "on", "--mmap-experts", "auto", "--pack", "pack",
                "--dspark=auto", "--mmap-experts", "on"]
        env = {"DS4_COPY_GB": "200", "ds4_borrow": "1", "DS4_PROF": "1"}
        self.assertEqual(d.ram_engine_options(opts, env),
                         (["--pack", "pack", "--mmap-experts", "off", "--dspark", "none", "--no-expert-cache"],
                          {"DS4_PROF": "1", "DS4_BORROW": "0"}))
        self.assertIn("on", opts)
        self.assertIn("DS4_COPY_GB", env)
        with self.assertRaisesRegex(ValueError, "missing its value"):
            d.ram_engine_options(["--dspark", "--verbose"], {})

    def test_requires_full_copy(self):
        self.assertEqual(d.require_full_ram_copy(["ds4: 100 of the CPU lane's 100 experts copied into RAM (10 GB) in 4 s"]), (100, 100))
        with self.assertRaises(RuntimeError):
            d.require_full_ram_copy(["ds4: 99 of the CPU lane's 100 experts copied into RAM (10 GB) in 4 s; the others read in place"])
        with self.assertRaises(RuntimeError):
            d.require_full_ram_copy(["ds4: CPU lane's experts stay in the model's files"])

    def test_recognizes_disk_stream(self):
        line = "ds4 prompt stream, CUDA0: 4096 tokens in 45675 ms; 7645 experts streamed: 3064 from the files (22.6 GB, 0.49 GB/s: 22.6 GB from the disk unbuffered, 0.0 GB through the page cache), 0 from RAM (0.0 GB), 4581 again from the layer cache (layer-major, 4 chunks, 3.1 GB of RAM); 480 likely ones queued early, 391 of them unpicked; the compute waited 38208 ms for reads"
        self.assertEqual(d.parse_diagnostics([line])["prompt_stream"][0]["file_blocks"], 3064)

    def test_long_request_requires_flow_and_correct_feed_boundaries(self):
        chunk = "forward_chunks n 4096 nc 4 per 1024 yoco -1 keep 0 skip_rows 0 (after 0, first point at row -1)"
        ram = ("ds4 prompt stream, CUDA0: 4096 tokens in 100 ms; 72 experts streamed: "
               "0 from the files (0.0 GB, 0.00 GB/s: 0.0 GB from the disk unbuffered, 0.0 GB through the page cache), "
               "72 from RAM (0.7 GB); 0 likely ones queued early, 0 of them unpicked; the compute waited 10 ms for reads")
        feed = "ds4 prefill feed pos=16384 tokens=4096 took=4096 final=1 marks=0 ms=101.13 ok=1"
        dma = [f"ds4 prefill dma CUDA0 chunk={i} blocks=18 calls=54 bytes=1800 unique=18 repeats=0 read_wait_ms=2.5"
               for i in range(4)]
        totals = "ds4 prefill dma total CUDA0 blocks=72 unique=48 repeats=24 scope=flow-h2d-enqueued"
        def verify(lines, mark=None):
            d.require_ram_flow(d.parse_diagnostics(lines), 16384, 20480, mark,
                               require_feed=True, require_no_yoco_skip=True)
        verify([chunk, ram, *dma, totals, feed])
        for lines, reason in (([chunk], "chunk/stream"), ([chunk, ram], "feeds"),
                              ([chunk, ram, feed.replace("pos=16384", "pos=0")], "boundaries"),
                              ([chunk, ram, feed.replace("final=1", "final=0")], "boundaries"),
                              ([chunk, ram, *dma[:-1], totals, feed], "H2D counters"),
                              ([chunk, ram, *dma, totals.replace("blocks=72", "blocks=71"), feed], "H2D counters"),
                              ([chunk.replace("skip_rows 0", "skip_rows 1"), ram, feed], "YOCO"),
                              ([chunk, ram.replace("72 from RAM", "0 from RAM"), feed], "from RAM")):
            with self.subTest(reason=reason), self.assertRaisesRegex(RuntimeError, reason):
                verify(lines)
        with self.assertRaisesRegex(RuntimeError, "chunk/stream"):
            verify([chunk, ram, feed], mark=18432)

    def test_fake_engine_accepts_ram_and_rejects_file_reads(self):
        placement = ("print(\"ds4: 100 of the CPU lane's 100 experts copied into RAM (10 GB) in 4 s\", file=sys.stderr, flush=True)\n"
                     "print(\"ds4: 100 routed experts on the CPU lane (10 GB): 100 copied into RAM\", file=sys.stderr, flush=True)\n")
        disk = ("print('ds4 prompt stream, CUDA0: 3 tokens in 10 ms; 1 experts streamed: 1 from the files "
                "(0.1 GB, 1.00 GB/s: 0.1 GB from the disk unbuffered, 0.0 GB through the page cache), 0 from RAM "
                "(0.0 GB); 0 likely ones queued early, 0 of them unpicked; the compute waited 1 ms for reads', file=sys.stderr, flush=True)\n    ")
        for file_read in (False, True):
            script_text = FAKE.replace('print("READY 65536 stop", flush=True)', placement + 'print("READY 65536 stop", flush=True)')
            if file_read:
                script_text = script_text.replace('print("maya ds4 serve:', disk + 'print("maya ds4 serve:')
            with tempfile.TemporaryDirectory() as td:
                script = Path(td) / "fake.py"
                script.write_text(script_text, encoding="utf-8")
                with open(os.devnull, "w") as err:
                    engine = d.Engine([sys.executable, "-u", str(script)], None, os.environ.copy(), err, 10)
                    try:
                        engine.require_ram()
                        if file_read:
                            with self.assertRaisesRegex(RuntimeError, "Expert reads from files"):
                                engine.request([1, 2, 3], 0)
                        else:
                            self.assertEqual(engine.request([1, 2, 3], 0)["reused"], 0)
                            with self.assertRaisesRegex(RuntimeError, "chunk/stream"):
                                engine.request([4, 5, 6], 0, require_flow=True)
                    finally:
                        engine.close()

    def test_main_enforces_ram_and_instrumentation_on_measured_passes(self):
        requests = []
        engine_settings = []

        class FakeEngine:
            ready_lines = ["READY 65536 stop"]

            def __init__(self, cmd, cwd, env, stderr, timeout):
                engine_settings.append((cmd, env))

            def require_ram(self):
                pass

            def request(self, ids, expected_reuse, mark=None, **options):
                requests.append((ids, expected_reuse, mark, options))
                start = expected_reuse
                cuts = [start, len(ids)] if mark is None else [start, mark, len(ids)]
                feeds = [{"pos": a, "tokens": b-a, "took": b-a, "ok": True, "wall_ms": 10}
                         for a, b in zip(cuts, cuts[1:])]
                return {"prompt_ms": 10, "reused": expected_reuse, "diagnostics": {"feeds": feeds}}

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "config.json"
            original = {"exe": sys.executable, "tokenizer": td,
                        "args": ["--expert-profile", "none", "--dspark", "on"],
                        "env": {"DS4_COPY_GB": "200", "DS4_BORROW": "1"}}
            cfg.write_text(json.dumps(original), encoding="utf-8")
            output = root / "results"
            with mock.patch.object(d.Tokenizer, "from_dir", return_value=mock.Mock(tokens=list(range(512)))), \
                 mock.patch.object(d, "build_inputs", return_value=(list(range(1, 97)), {"technical": list(range(97, 193))})), \
                 mock.patch.object(d, "Engine", FakeEngine):
                self.assertEqual(d.main(["--config", str(cfg), "--out", str(output), "--rounds", "1",
                                         "--engine-diag", "--yoco-off"]), 0)
            self.assertEqual(json.loads(cfg.read_text()), original)
            self.assertEqual(len(json.loads((output / "summary.json").read_text())), 4)
        cmd, env = engine_settings[0]
        self.assertEqual(cmd[cmd.index("--dspark")+1], "none")
        self.assertEqual(cmd[cmd.index("--mmap-experts")+1], "off")
        self.assertEqual(env["DS4_BORROW"], "0")
        self.assertNotIn("DS4_COPY_GB", env)
        self.assertEqual(env["DS4_PREFILL_DIAG"], "1")
        for ids, _, _, options in requests:
            self.assertEqual(options, {} if len(ids) == 1 else {
                "require_flow": True, "require_feed": True, "require_no_yoco_skip": True})


if __name__ == "__main__":
    unittest.main()
