"""Small synthetic DF2P writer regressions; no GPU or downloaded weights needed."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

import dflash2_pack as converter


Q4_TAPS = [19, 23, 27, 31, 35]


class DraftPack(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def inputs(self, hidden, taps, width=None):
        cfg = {
            "hidden_size": hidden, "num_hidden_layers": 0, "num_attention_heads": 16,
            "num_key_value_heads": 2, "head_dim": 128, "intermediate_size": 5504,
            "sliding_window": 2048, "rope_parameters": {"rope_theta": 1_000_000},
            "rms_norm_eps": 1e-6, "vocab_size": 248320,
            "dflash_config": {
                "target_layer_ids": taps, "block_size": 8, "conv_group_size": 8,
                "conv_kernel_size": 3, "mask_token_id": 1, "selector_rank": 256, "selector_top_k": 32,
            },
        }
        cfg_path = self.root / "config.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        fc_shape = (hidden, hidden * len(taps) if width is None else width)
        shapes = {
            "fc.weight": fc_shape, "hidden_norm.weight": (32,), "norm.weight": (32,),
            "candidate_selector.hidden_projection.weight": (32, 32),
            "candidate_selector.predecessor_codebook": (2, 32),
            "candidate_selector.successor_codebook": (2, 32),
        }
        header, offset = {}, 0
        for name, shape in shapes.items():
            size = int(np.prod(shape)) * 2
            header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + size]}
            offset += size
        st_path = self.root / "model.safetensors"
        raw = json.dumps(header).encode()
        with st_path.open("wb") as file:
            file.write(struct.pack("<Q", len(raw)) + raw)
            # Zero-filled synthetic data; truncate makes the fixture sparse when supported.
            file.truncate(file.tell() + offset)
        return st_path, cfg_path

    def index(self, out):
        with out.open("rb") as file:
            magic, version, length = struct.unpack("<4sII", file.read(12))
            self.assertEqual((magic, version), (b"DF2P", 1))
            self.assertEqual((12 + length) % 4096, 0)
            return file.read(length).decode().splitlines()

    def test_q4_projection_and_source(self):
        st, cfg = self.inputs(2048, Q4_TAPS)
        out = self.root / "draft.pack"
        converter.pack(st, cfg, out, q4=True, say=lambda _: None)
        index = self.index(out)
        self.assertIn("cfg source RadixArk/Qwen4-35B-A3B-Dflash2", index)
        self.assertIn("cfg taps 19,23,27,31,35", index)
        fc = next(line for line in index if line.startswith("t fc.weight "))
        self.assertEqual(fc.split()[2:5], ["q4_0", "2048", "10240"])
        self.assertEqual(int(fc.split()[-1]), 2048 * 10240 // 32 * 18)

    def test_legacy_label_unchanged(self):
        st, cfg = self.inputs(32, [1, 2, 3])
        out = self.root / "draft.pack"
        converter.pack(st, cfg, out, say=lambda _: None)
        self.assertIn("cfg source incoai/Qwen3.8-Flash-Next-DFlash2_a22a1744", self.index(out))

    def test_mismatched_projection_fails_before_output(self):
        st, cfg = self.inputs(32, Q4_TAPS, width=128)
        out = self.root / "draft.pack"
        with self.assertRaisesRegex(ValueError, r"fc.weight: expected .*target_layer_ids"):
            converter.pack(st, cfg, out, q4=True)
        self.assertFalse(out.exists())

    def test_duplicate_taps_fail_before_output(self):
        st, cfg = self.inputs(32, [1, 1, 2])
        out = self.root / "draft.pack"
        with self.assertRaisesRegex(ValueError, "target_layer_ids"):
            converter.pack(st, cfg, out, q4=True)
        self.assertFalse(out.exists())

    def test_unsorted_qwen4_taps_fail_before_output(self):
        st, cfg = self.inputs(2048, [23, 19, 27])
        out = self.root / "draft.pack"
        with self.assertRaisesRegex(ValueError, "target_layer_ids"):
            converter.pack(st, cfg, out, q4=True)
        self.assertFalse(out.exists())

    def test_legacy_unsorted_taps_preserve_single_card_channel_order(self):
        st, cfg = self.inputs(32, [3, 1, 2])
        out = self.root / "draft.pack"
        converter.pack(st, cfg, out, say=lambda _: None)
        self.assertIn("cfg taps 3,1,2", self.index(out))
