import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const app = readFileSync(new URL('../../../terminal/serve/web/app.js', import.meta.url), 'utf8');
const read = (first, last) => {
  const start = app.indexOf(first);
  const end = app.indexOf(last, start);
  assert.ok(start >= 0 && end > start);
  return app.slice(start, end);
};
test('fixed Hy4 control vector does not use or replace a stored legacy ESP preference', () => {
  const rows = Object.fromEntries(['esp-row', 'hy4-cvec-row', 'hy4-cvec-status'].map(id => [id, {}]));
  const globals = {
    $: id => rows[id],
    tr: (_id, text, vars = {}) => text.replace(/\{(\w+)\}/g, (_, key) => vars[key] ?? ''),
    health: { model: 'qwen', family: 'qwen4' },
    lastMetrics: { engine: { model: 'qwen', cvec: 'project:4-44' } },
    samplingUntouched: () => true,
    old: { esp: false, thinking: 'high', temperature: 1 },
  };
  runInNewContext(read('function currentProjectionEngine()', 'function outputs()') +
                  read('function sharedDefaults(s)', 'async function saveShared('), globals);
  globals.syncProjectionRows();
  assert.equal(rows['esp-row'].hidden, false);
  assert.equal(rows['hy4-cvec-row'].hidden, true);
  assert.equal(globals.sharedDefaults(globals.old).experimental_speed_projection, false);

  globals.health = { model: 'hy4-flash', family: 'hy4-flash' };
  globals.syncProjectionRows();
  assert.equal(rows['esp-row'].hidden, true, 'stale Qwen metrics cannot enable the old toggle on Hy4');
  assert.equal(globals.sharedDefaults(globals.old).experimental_speed_projection, undefined);
  globals.lastMetrics = { engine: { model: 'hy4-flash', hy4_control_vector: 1,
    hy4_control_vector_active: 1, hy4_control_vector_layers: '2:39', hy4_control_vector_scale: 0.5 } };
  globals.syncProjectionRows();
  assert.equal(rows['esp-row'].hidden, true);
  assert.equal(rows['hy4-cvec-row'].hidden, false);
  assert.match(rows['hy4-cvec-status'].textContent, /Projection on layers 2–39, scale 0.5\. Restart/);
  assert.equal(globals.sharedDefaults(globals.old).experimental_speed_projection, undefined);

  globals.lastMetrics.engine.hy4_control_vector_active = 0;
  globals.syncProjectionRows();
  assert.match(rows['hy4-cvec-status'].textContent, /scale 0 \(off\)/);
  globals.health = { model: 'qwen', family: 'qwen4' };
  globals.lastMetrics = { engine: { model: 'qwen', cvec: 'project:4-44' } };
  globals.syncProjectionRows();
  assert.equal(rows['hy4-cvec-row'].hidden, true);
  assert.equal(rows['esp-row'].hidden, false);
  assert.equal(globals.sharedDefaults(globals.old).experimental_speed_projection, false);
});
