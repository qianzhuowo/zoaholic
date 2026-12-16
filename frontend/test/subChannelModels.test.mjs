import { Buffer } from 'node:buffer';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { URL, fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const root = new URL('../src/pages/channels/', import.meta.url);
const { outputFiles } = await build({
  entryPoints: [fileURLToPath(new URL('lib/subChannelModels.ts', root))],
  bundle: true, write: false, platform: 'node', format: 'esm',
});
const { buildChannelModelsRequest } =
  await import(`data:text/javascript;base64,${Buffer.from(outputFiles[0].contents).toString('base64')}`);

const row = (key, disabled = false) => ({ key, disabled, _clientId: 'fixture' });
const parent = (extra = {}) => ({
  base_url: 'https://gateway.invalid/v1', api_keys: [row('dummy-key')],
  preferences: { headers: { Authorization: 'Bearer dummy-custom' }, enabled_plugins: ['dummy-plugin'], proxy: 'http://proxy.invalid' },
  ...extra,
});
const sub = (extra = {}) => ({ engine: 'gemini', preferences: {}, ...extra });

test('main channel keeps its own engine and live preferences', () => {
  const p = parent({ engine: 'custom' });
  assert.deepEqual(buildChannelModelsRequest(p), {
    engine: p.engine, base_url: p.base_url, api_key: 'dummy-key', preferences: p.preferences,
  });
});

test('uses child engine but inherits parent URL, key and preferences', () => {
  assert.deepEqual(buildChannelModelsRequest(parent(), sub()), {
    engine: 'gemini', base_url: 'https://gateway.invalid/v1', api_key: 'dummy-key',
    preferences: parent().preferences,
  });
});

test('child URL and top-level preference overrides match runtime shallow merge', () => {
  const child = sub({ base_url: 'https://gemini.invalid/v1beta',
    preferences: { headers: { 'X-Child': 'child' }, enabled_plugins: [], temperature: 0 } });
  assert.deepEqual(buildChannelModelsRequest(parent(), child), {
    engine: 'gemini', base_url: child.base_url, api_key: 'dummy-key',
    preferences: { headers: { 'X-Child': 'child' }, enabled_plugins: [], proxy: 'http://proxy.invalid', temperature: 0 },
  });
});

test('skips blank and disabled keys without changing key values', () => {
  const p = parent({ api_keys: [row(''), row('  '), row('disabled-key', true), row('first-active'), row('later-active')] });
  assert.equal(buildChannelModelsRequest(p, sub()).api_key, 'first-active');
});

test('missing usable URL or key yields no request', () => {
  assert.equal(buildChannelModelsRequest(parent({ base_url: '' }), sub()), null);
  assert.equal(buildChannelModelsRequest(parent({ api_keys: [] }), sub()), null);
  assert.equal(buildChannelModelsRequest(parent({ api_keys: [row('x', true), row(' ')] }), sub()), null);
  assert.equal(buildChannelModelsRequest(parent({ base_url: '' }), sub({ base_url: 'https://child.invalid' })).base_url, 'https://child.invalid');
});

test('missing preferences are compatible with old drafts', () => {
  assert.deepEqual(buildChannelModelsRequest(parent({ preferences: undefined }), sub({ preferences: undefined })).preferences, {});
});

test('does not mutate frozen parent or child drafts', () => {
  const p = Object.freeze(parent({ api_keys: Object.freeze([Object.freeze(row('dummy-key'))]), preferences: Object.freeze({ parent: true }) }));
  const child = Object.freeze(sub({ preferences: Object.freeze({ child: true }) }));
  const result = buildChannelModelsRequest(p, child);
  assert.deepEqual(result.preferences, { parent: true, child: true });
  assert.notEqual(result.preferences, p.preferences);
  assert.notEqual(result.preferences, child.preferences);
});

test('inline model fetch serializes the tested inherited request, not child-only preferences', () => {
  const source = readFileSync(new URL('hooks/useChannelEditor.tsx', root), 'utf8');
  assert.match(source, /const body = buildChannelModelsRequest\(\{ \.\.\.formData, preferences: currentPreferences\(formData\) \}, sub\)/);
  assert.match(source, /body: JSON\.stringify\(body\)/);
  assert.doesNotMatch(source, /api_key: firstKey\.key, preferences: sub\.preferences/);
});
