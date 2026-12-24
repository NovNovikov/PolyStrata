"""Small DFly2.1 GGUF writer/metadata tests: no model files and no CUDA required."""
from pathlib import Path
import contextlib
import io
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_dfly21_to_gguf as conv
from gguf_reader import GGUFFile


class ConverterTests(unittest.TestCase):
    def test_schema2_and_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "draft.gguf"
            tokens = ["x"] * 120832
            kvs = conv.draft_metadata(tokens, 120009, 1e6, 1e-6, 2048, 8192)
            v = np.tile(np.array([1.0, -1.0], dtype=np.float32), 16)
            q8 = conv.quantize_q8_0(v)
            conf = np.zeros(3200, dtype="<f4")
            with contextlib.redirect_stdout(io.StringIO()):
                conv.write_gguf(path, [
                    ("dfly_fusion_eh.weight", [32, 1], 8, q8),
                    ("dfly_confidence.weight", [3200], 0, conf.tobytes()),
                ], kvs)
            g = GGUFFile(path)
            a = "hy_v4_next_dfly."
            self.assertEqual(g.metadata["general.architecture"], "hy_v4_next_dfly")
            self.assertEqual(g.metadata[a+"schema_version"], 2)
            self.assertEqual(g.metadata[a+"block_size"], 8)
            self.assertEqual(g.metadata[a+"logit_correction_num_slots"], 7)
            self.assertEqual(g.metadata[a+"mtp_fusion"], "fuse012")
            self.assertTrue(g.metadata[a+"confidence_head_with_lc"])
            self.assertEqual(g.metadata["tokenizer.ggml.mask_token_id"], 120009)
            self.assertEqual(len(g.metadata["tokenizer.ggml.tokens"]), 120832)
            first, second = g.tensors
            self.assertEqual(first.expected_bytes(), 34)
            self.assertEqual(second.shape, [3200])
            self.assertEqual(second.offset % 32, 0)
            with path.open("rb") as f:
                f.seek(g.data_start+first.offset)
                self.assertEqual(f.read(34), q8)
            self.assertEqual(np.frombuffer(q8[2:], dtype=np.int8).tolist(), [127,-127]*16)
            self.assertEqual(conv.quantize_q8_0(np.zeros(32, dtype=np.float32)), bytes(34))

    def test_cli_will_not_overwrite_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.safetensors"
            path.write_bytes(b"keep")
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                conv.main(["--safetensors", str(path), "--target-gguf", str(path), "--out", str(path)])
            self.assertEqual(exc.exception.code, 2)
            self.assertEqual(path.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
