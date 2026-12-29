#!/usr/bin/env python3
"""Produce isolated engine-environment cases for the same Hy4 API benchmark.

This does not launch a server or rewrite any user's configuration. Pass its
JSON output to the existing benchmark runner; restart the worker per case.
In each case the diagnostic switch is common and exactly one new experimental
switch is enabled. The native Full RAM flag and DFly settings are shared
baseline controls, not experimental-switch combinations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

EXPERIMENTS = {
    'prefill_bulk_dma': 'STRATA_HY4_FLASH_PREFILL_BULK_DMA',
    'prefill_route_heat': 'STRATA_HY4_FLASH_PREFILL_ROUTE_HEAT',
    'prefill_sparse': 'STRATA_HY4_FLASH_PREFILL_SPARSE',
    'window_cold_first': 'STRATA_HY4_FLASH_WINDOW_HOT_CPU_COLD_FIRST',
    'window_width_balance': 'STRATA_HY4_FLASH_WINDOW_WIDTH_BALANCE',
    'dfly_explore': 'STRATA_HY4_FLASH_DFLY_EXPLORE',
    'dfly_w1_fast': 'STRATA_HY4_FLASH_DFLY_W1_FAST',
    'decode_extra_cache': 'STRATA_HY4_FLASH_DECODE_EXTRA_CACHE',
    'gpu_gather_experts': 'STRATA_HY4_FLASH_GPU_GATHER_EXPERTS',
    'window_graph_safe': 'STRATA_HY4_FLASH_WINDOW_GRAPH_SAFE',
}
DFLY_ONLY = {'window_cold_first', 'window_width_balance', 'dfly_explore', 'dfly_w1_fast', 'window_graph_safe'}


def matrix(base_env: dict[str, str], *, decoder: str = 'dfly') -> dict:
    if decoder not in ('dfly', 'ordinary'):
        raise ValueError('decoder must be dfly or ordinary')
    # Explicitly zero other experimental flags so nothing inherited from a
    # previous worker contaminates the next comparison. This is additive to
    # the caller's ordinary base environment, which must be identical per case.
    common = dict(base_env)
    common.update({flag: '0' for flag in EXPERIMENTS.values()})
    common.update(STRATA_HY4_FLASH_PERF_STATS='1', STRATA_HY4_FLASH_OFFLOAD_STATS='1')
    # Old whole-window/token graph optimizations were off in the reference
    # Windows benchmark; the new graph feature must opt itself in explicitly.
    common['STRATA_HY4_FLASH_WINDOW_GRAPH'] = '0'
    common['STRATA_HY4_FLASH_TOKEN_GRAPH'] = '0'
    cases = [{'name': 'base', 'environment': dict(common)}]
    for name, flag in EXPERIMENTS.items():
        if decoder == 'ordinary' and name in DFLY_ONLY:
            continue
        cases.append({'name': name, 'environment': {**common, flag: '1'}})
    return {
        'decoder': decoder,
        'shared_native_args': ['--resident-experts', '--resident-experts-full-ram'],
        'baseline': 'Use the same model, build, context, expert cap, VRAM reserve and prompt set for all cases. Keep deferred promotion OFF.',
        'benchmark': {'temperature': 0, 'seed': 42, 'max_tokens': 1000, 'cache_prompt': False,
                      'thinking': False, 'runs_per_type': 3, 'types': ['code', 'fiction', 'analysis'],
                      'warm_summary': 'repeat > 1, total output tokens / total generation seconds'},
        'cases': cases,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base-launch', type=Path, help='Original benchmark launch JSON; only environment is read')
    ap.add_argument('--decoder', choices=['dfly','ordinary'], default='dfly')
    ns = ap.parse_args()
    env = json.loads(ns.base_launch.read_text(encoding='utf-8-sig'))['environment'] if ns.base_launch else {}
    if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k,v in env.items()):
        ap.error('base-launch.environment must map strings to strings')
    print(json.dumps(matrix(env, decoder=ns.decoder), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
