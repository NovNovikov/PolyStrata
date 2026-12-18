"""Negotiated Poly checkpoints as seen by the actual request path (synthetic text only)."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine
from serve.test_late_system import NATIVE


class Recorder(MockEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.sent = dict(sampling or {})
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class Milestones(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / 'template.jinja'
        path.write_text(NATIVE, encoding='utf8')
        self.tok = ByteTokenizer()
        self.e = Recorder(self.tok, 'ok', max_context=8192)
        self.s = Service(self.e, self.tok, ChatTemplate(path))

    def history(self, m):
        h = [dict(role='system', content='S'), dict(role='developer', content='D')]
        count = {}
        for t in range(1, m+1):
            h.extend([dict(role='user', content=f'u{t}'), dict(role='assistant', content=f'a{t}')])
            count[t] = len(h)
        return h + [dict(role='user', content='?')], count

    def oracle(self, h, i):
        text = self.s.template.template.render(messages=h[:i], tools=None, add_generation_prompt=False)
        return len(self.tok.encode(text, parse_special=True))

    def test_sixteen_promotions_and_exact_cap_on_wire(self):
        for m in range(17):
            h, ends = self.history(m)
            for cap in (0,1,2,3,4,5,6):
                self.e.poly_milestone_cap = cap
                ids, _, n = self.s.prepare(h, None, {}, max_new=2)
                list(self.s.run(ids, False, None, n, {}, threading.Event()))
                latest = [self.oracle(h, ends[m])] if m else []
                desired = latest + [self.oracle(h, 2)]
                if m >= 5:
                    f = m//5*5
                    desired.append(self.oracle(h, ends[f]))
                    if f >= 10 and m <= f+2:
                        desired.append(self.oracle(h, ends[f-5]))
                expected = sorted(list(dict.fromkeys(desired))[:max(0, cap-1)])
                self.assertEqual((self.e.sent['strata_milestone'],self.e.sent['strata_checkpoints']),
                                 (cap>0,expected), (cap,m))
                self.assertTrue(all(0<p<len(ids)-1 for p in expected))

    def test_one_shot_hints_never_request_new_snapshots(self):
        h, ends = self.history(11)
        self.e.poly_milestone_cap = 5
        ids, _, n = self.s.prepare(h, None, {}, max_new=2)
        list(self.s.run(ids, False, None, n, {"strata_checkpoint": False}, threading.Event()))
        expected = [self.oracle(h,k) for k in (2, ends[5], ends[10], ends[11])]
        self.assertEqual(self.e.sent["strata_checkpoints"], [])
        self.assertEqual(StrataEngine.checkpoint_key(ids, self.e.sent, gen=True),
                         " retain=" + ",".join(map(str, expected)))
        # Only GEN receives hints. AUTORESTORE may reuse its deepest match,
        # regardless of whether the optional old R/F/L snapshot was ever taken.
        self.assertEqual(StrataEngine.checkpoint_key(ids, self.e.sent), "")

    def test_feature_changes_after_prepare(self):
        h, ends = self.history(11)
        self.e.poly_milestone_cap = 5
        ids, _, n = self.s.prepare(h, None, {}, max_new=2)
        for cap in (4, None):
            with mock.patch.object(self.s, 'ensure_loaded', side_effect=lambda: setattr(self.e,'poly_milestone_cap',cap)):
                list(self.s.run(ids, False, None, n, {}, threading.Event()))
            expected = (self.s.assistant_checkpoint_positions(h,None,{},ids) if cap is None else
                        sorted([self.oracle(h,2),self.oracle(h,ends[10]),self.oracle(h,ends[11])]))
            self.assertEqual(self.e.sent['strata_checkpoints'], expected)
            self.assertEqual(self.e.sent.get('strata_milestone',False), cap is not None)

    def test_no_root_hidden_empty_assistant_and_swipe(self):
        # Full render removes the empty assistant; it cannot advance the milestone ordinal.
        h, _ = self.history(9)
        h = h[2:]
        h[4:4] = [dict(role='assistant',content=''),dict(role='system',content='later')]
        clean = [v for v in h if v['content']]
        self.e.poly_milestone_cap = 5
        for text in ('?', 'different swipe'):
            h[-1]['content'] = text
            ids, _, n = self.s.prepare(h, None, {}, max_new=2)
            list(self.s.run(ids, False, None, n, {}, threading.Event()))
            a = [i+1 for i,v in enumerate(clean) if v['role']=='assistant']
            self.assertEqual(self.e.sent['strata_checkpoints'], [self.oracle(clean,a[i]) for i in (4,8)])
        # Middle truncation is not evidence for a fabricated milestone.
        priority = []
        self.s.assistant_checkpoint_positions(h,None,{},ids[:4]+[99999]+ids[5:],milestones=priority)
        self.assertEqual(priority,[])
