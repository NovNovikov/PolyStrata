"""Model-free checks for semantic checkpoint coordinates in image prompts."""
import io
import queue
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine
from serve.frontend import ChatTemplate

ROOT = Path(__file__).resolve().parents[1]


class Vision:
    def __init__(self, directory):
        self.dir = Path(directory)
        self.calls = []

    def encode(self, source):
        self.calls.append(source)
        path = self.dir / (source + '.sve')
        path.write_bytes(b'fake rows')
        return path, {'a': 3, 'b': 5}[source]


class MultimodalCheckpoints(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tok = ByteTokenizer()
        self.vision = Vision(self.tmp.name)
        self.svc = Service(MockEngine(self.tok, 'ok', max_context=4096), self.tok,
                           ChatTemplate(ROOT / 'serve/chat_template.jinja'), vision=self.vision)

    def prepare_tokens(self, tokens, points, sources=('a',), around=None):
        self.svc.image_marks = ('<|image_pad|>', '<|vision_start|>', around)
        messages = [{'role': 'user', 'content': [{'type': 'image', 'source': s} for s in sources]}]
        with mock.patch.object(self.svc, 'encode_prompt', return_value=tokens), \
             mock.patch.object(self.svc, 'assistant_checkpoint_positions', return_value=points):
            ids, _, _ = self.svc.prepare(messages, None, {})
        if self.svc.embeddings.path:
            self.svc.embeddings.path.unlink(missing_ok=True)
        return ids, self.svc.checkpoints.positions

    def test_expansion_maps_each_prefix_boundary(self):
        pad = self.tok.encode('<|image_pad|>', parse_special=True)[0]
        start = self.tok.encode('<|vision_start|>', parse_special=True)[0]
        ids = [1, 2, start, pad, 3, 4, start, pad, 5, 6, 7]
        # Before first image, immediately after it, and after the second one.
        out, points = self.prepare_tokens(ids, [3, 4, 8], ('a', 'b'))
        self.assertEqual(points, [3, 6, 14])
        self.assertEqual(out[3:6], [pad] * 3)
        self.assertEqual(out[9:14], [pad] * 5)
        self.assertEqual(self.svc.embeddings.spans, [[3, 6, 'a'], [9, 14, 'b']])
        self.assertEqual(self.vision.calls, ['a', 'b'])

    def test_before_after_and_wrapping_tokens(self):
        pad = self.tok.encode('<|image_pad|>', parse_special=True)[0]
        start = self.tok.encode('<|vision_start|>', parse_special=True)[0]
        out, points = self.prepare_tokens([1, 2, start, pad, 3, 4, 5], [1, 3, 4],
                                          around=('<|vision_start|>', '<|vision_end|>'))
        self.assertEqual(points, [1, 3, 8])
        self.assertEqual(out[4:7], [pad] * 3)
        self.assertEqual(self.svc.embeddings.spans, [[4, 7, 'a']])

    def test_picture_before_or_after_all_checkpoints(self):
        pad = self.tok.encode('<|image_pad|>', parse_special=True)[0]
        start = self.tok.encode('<|vision_start|>', parse_special=True)[0]
        _, before = self.prepare_tokens([1, 2, 3, 4, 5, start, pad, 6, 7], [1, 2, 3])
        self.assertEqual(before, [1, 2, 3])
        _, after = self.prepare_tokens([1, start, pad, 2, 3, 4, 5, 6, 7], [3, 4, 5])
        self.assertEqual(after, [5, 6, 7])

    def test_literal_pad_expansion_is_counted(self):
        pad = self.tok.encode('<|image_pad|>', parse_special=True)[0]
        start = self.tok.encode('<|vision_start|>', parse_special=True)[0]
        literal = self.tok.encode('<|image_pad|>', parse_special=False)
        out, points = self.prepare_tokens([1, pad, 2, start, pad, 3, 4, 5], [1, 2, 5])
        self.assertEqual(points, [1, 1 + len(literal), 3 + len(literal) + 3])
        self.assertEqual(out[1:1 + len(literal)], literal)

    def test_history_selection_and_actual_geni(self):
        messages = [{'role': 'user', 'content': 'first'}, {'role': 'assistant', 'content': 'answer'},
                    {'role': 'user', 'content': [{'type': 'image', 'source': 'a'}]},
                    {'role': 'assistant', 'content': 'seen'}, {'role': 'user', 'content': 'next'}]
        original = self.svc.encode_prompt(messages, None, {})
        anchors = self.svc.assistant_checkpoint_positions(messages, None, {}, original)
        ids, thinking, max_new = self.svc.prepare(messages, None, {})
        pad = self.tok.encode('<|image_pad|>', parse_special=True)[0]
        image_at = ids.index(pad)
        expected = [p + (2 if p > image_at else 0) for p in anchors]
        self.assertEqual(self.svc.checkpoints.positions, expected)
        self.assertTrue(any(p < image_at for p in expected))
        self.assertTrue(any(p > image_at for p in expected))

        engine = StrataEngine.__new__(StrataEngine)
        engine.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None)
        engine.lines, engine.can_stop, engine.max_context = queue.Queue(), False, 4096
        engine.lines.put('DONE 0 1 0 0 stop 0 0 0')
        engine.turn_ids = set()
        self.svc.engine = engine
        list(self.svc._run(ids, thinking, None, max_new, {}, threading.Event()))
        line = engine.proc.stdin.getvalue()
        self.assertTrue(line.startswith('GENI '))
        self.assertIn(' checkpoints=' + ','.join(map(str, expected)) + ' ', line)

    def test_text_without_images_unchanged(self):
        messages = [{'role': 'user', 'content': 'hello'}, {'role': 'assistant', 'content': 'ok'},
                    {'role': 'user', 'content': 'next'}]
        ids, _, _ = self.svc.prepare(messages, None, {})
        self.assertEqual(self.svc.checkpoints.positions,
                         self.svc.assistant_checkpoint_positions(messages, None, {}, ids))
        self.assertEqual(self.vision.calls, [])
