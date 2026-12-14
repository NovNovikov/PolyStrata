"""Model-free checks for DeepSeek's built-in vision protocol."""
import io
import queue
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image

from serve.ds_pictures import DsPictures
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine

ROOT = Path(__file__).resolve().parents[1]


def png(color):
    out = io.BytesIO()
    Image.new('RGB', (84, 84), color).save(out, format='PNG')
    return out.getvalue()


class DeepSeekPictures(unittest.TestCase):
    def test_two_images_map_checkpoints_and_make_dsi(self):
        tok = ByteTokenizer()
        with tempfile.TemporaryDirectory() as d:
            vision = DsPictures(300, tmp_dir=d)
            svc = Service(MockEngine(tok, 'ok', max_context=4096), tok,
                          ChatTemplate(ROOT / 'serve/chat_template.jinja'), vision=vision)
            ids = [1, 300, 2, 3, 300, 4, 5, 6]
            msgs = [{'role': 'user', 'content': [{'type': 'image', 'source': 'a'},
                                                 {'type': 'image', 'source': 'b'}]}]
            with mock.patch.object(svc, 'encode_prompt', return_value=ids), \
                 mock.patch.object(svc, 'assistant_checkpoint_positions', return_value=[1, 2, 5]), \
                 mock.patch('serve.server.Vision.load', side_effect=[png('red'), png('blue')]):
                result, _, _ = svc.prepare(msgs, None, {}, 8)
            self.assertEqual(svc.checkpoints.positions, [1, 9, 19])
            self.assertEqual([(a, b) for a, b, _ in svc.embeddings.spans], [(1, 9), (11, 19)])
            self.assertNotEqual(*svc.embeddings.keys)
            self.assertEqual(result[1:9], [300] * 8)
            path = Path(svc.embeddings.path)
            raw = path.read_bytes()
            self.assertEqual(raw[:4], b'DSI1')
            self.assertEqual(struct.unpack_from('<i', raw, 4)[0], 2)
            self.assertEqual(struct.unpack_from('<qii', raw, 8), (1, 84, 84))
            second = 24 + 84 * 84 * 3
            self.assertEqual(struct.unpack_from('<qii', raw, second), (11, 84, 84))
            engine = StrataEngine.__new__(StrataEngine)
            engine.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None)
            engine.lines, engine.can_stop, engine.max_context = queue.Queue(), False, 4096
            engine.lines.put('DONE 0 1 0 0 stop 0 0 0')
            engine.turn_ids = set()
            svc.engine = engine
            svc.model_arch = 'deepseek41'
            list(svc._run(result, False, None, 8, {}, threading.Event()))
            sent = engine.proc.stdin.getvalue()
            self.assertTrue(sent.startswith('GENI '))
            self.assertIn(' marks=1,9,19 ', sent)
            self.assertFalse(path.exists())

    def test_refused_context_removes_dsi(self):
        tok = ByteTokenizer()
        with tempfile.TemporaryDirectory() as d:
            svc = Service(MockEngine(tok, 'ok', max_context=12), tok,
                          ChatTemplate(ROOT / 'serve/chat_template.jinja'), vision=DsPictures(300, tmp_dir=d))
            msgs = [{'role': 'user', 'content': [{'type': 'image', 'source': 'a'}]}]
            with mock.patch.object(svc, 'encode_prompt', return_value=[1, 300, 2]), \
                 mock.patch.object(svc, 'assistant_checkpoint_positions', return_value=[]), \
                 mock.patch('serve.server.Vision.load', return_value=png('red')):
                with self.assertRaises(ValueError):
                    svc.prepare(msgs, None, {}, 8)
            self.assertEqual(list(Path(d).glob('*.dsi')), [])
