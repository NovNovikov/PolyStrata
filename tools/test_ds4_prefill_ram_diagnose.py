"""Synthetic checks for the RAM-only prefill diagnostic."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

import ds4_prefill_ram_diagnose as d
from test_ds4_prefill_diagnose import FAKE


class RamValidationTest(unittest.TestCase):
    def test_requires_full_copy(self):
        self.assertEqual(d.require_full_ram_copy(["ds4: 100 of the CPU lane's 100 experts copied into RAM (10 GB) in 4 s"]), (100, 100))
        with self.assertRaises(RuntimeError):
            d.require_full_ram_copy(["ds4: 99 of the CPU lane's 100 experts copied into RAM (10 GB) in 4 s; the others read in place"])
        with self.assertRaises(RuntimeError):
            d.require_full_ram_copy(["ds4: CPU lane's experts stay in the model's files"])

    def test_recognizes_disk_stream(self):
        line = "ds4 prompt stream, CUDA0: 4096 tokens in 45675 ms; 7645 experts streamed: 3064 from the files (22.6 GB, 0.49 GB/s: 22.6 GB from the disk unbuffered, 0.0 GB through the page cache), 0 from RAM (0.0 GB), 4581 again from the layer cache (layer-major, 4 chunks, 3.1 GB of RAM); 480 likely ones queued early, 391 of them unpicked; the compute waited 38208 ms for reads"
        self.assertEqual(d.parse_diagnostics([line])["prompt_stream"][0]["file_blocks"], 3064)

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
                    finally:
                        engine.close()


if __name__ == "__main__":
    unittest.main()
