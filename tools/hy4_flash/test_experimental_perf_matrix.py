import unittest
from experimental_perf_matrix import EXPERIMENTS, DFLY_ONLY, matrix


class MatrixTests(unittest.TestCase):
    def test_isolation_and_base(self):
        base = {flag: '1' for flag in EXPERIMENTS.values()}
        base.update(STRATA_HY4_FLASH_CPU_WORKERS='5', STRATA_HY4_FLASH_WINDOW_GRAPH='1')
        snapshot = dict(base)
        plan = matrix(base)
        self.assertEqual(len(plan['cases']), len(EXPERIMENTS)+1)
        self.assertEqual(base, snapshot)
        for case in plan['cases']:
            env = case['environment']
            enabled = [f for f in EXPERIMENTS.values() if env[f]=='1']
            self.assertEqual(enabled, [] if case['name']=='base' else [EXPERIMENTS[case['name']]])
            self.assertEqual(env['STRATA_HY4_FLASH_PERF_STATS'], '1')
            self.assertEqual(env['STRATA_HY4_FLASH_CPU_WORKERS'], '5')
            self.assertEqual(env['STRATA_HY4_FLASH_WINDOW_GRAPH'], '0')
        self.assertNotEqual(id(plan['cases'][0]['environment']), id(plan['cases'][1]['environment']))

    def test_no_draft(self):
        cases = matrix({}, decoder='ordinary')['cases']
        self.assertEqual({c['name'] for c in cases}, {'base'} | (set(EXPERIMENTS)-DFLY_ONLY))

    def test_bad_decoder(self):
        with self.assertRaises(ValueError):
            matrix({}, decoder='invalid')
