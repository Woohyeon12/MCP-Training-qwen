import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {homedir} from 'node:os';
import {resolve} from 'node:path';
import {settings, checkStatus} from '../ops/start.mjs';

const example = readFileSync(new URL('../../.env.linux.example', import.meta.url), 'utf8');

test('Linux defaults use a separate local Python and the DB folder for financial checks', () => {
  const env = settings('\uFEFF' + example.replace(/\r?\n/g, '\r\n'));
  assert.equal(env.KTL_RELEASE_MODE, 'verify');
  assert.equal(env.KTL_LOCAL_PYTHON, resolve('.venv-linux/bin/python'));
  assert.equal(env.MCP_DATA_DIR, resolve(homedir(), 'MCP-Data'));
  assert.equal(env.MCP_FINANCE_CHECKS, resolve(env.MCP_DATA_DIR, 'finance_checks.json'));
});

test('Linux paths preserve spaces and literal shell syntax', () => {
  const env = settings(example.replace('MCP_DATA_DIR=~/MCP-Data', 'MCP_DATA_DIR="시험 자료/$(date)"')
    .replace('MCP_FINANCE_CHECKS=', 'MCP_FINANCE_CHECKS=checks/a b.json'));
  assert.equal(env.MCP_DATA_DIR, resolve('시험 자료/$(date)'));
  assert.equal(env.MCP_FINANCE_CHECKS, resolve('checks/a b.json'));
});

test('reject unknown, duplicate and missing keys, activation, and invalid ports', () => {
  for (const extra of ['NODE_OPTIONS=bad', 'PATH=other', 'KTL_SSH_HOST=x', 'missing_equals']) {
    assert.throws(() => settings(example + '\n' + extra));
  }
  assert.throws(() => settings(example.replace('KTL_SSH_HOST=ktl', 'KTL_SSH_HOST=')), /KTL_SSH_HOST/);
  assert.throws(() => settings(example.replace('KTL_RELEASE_MODE=verify', 'KTL_RELEASE_MODE=activate')), /KTL_RELEASE_MODE/);
  for (const port of ['0', '65536', '8e3', '8766/other']) {
    assert.throws(() => settings(example.replace('KTL_CHAT_PORT=8766', 'KTL_CHAT_PORT=' + port)), /KTL_CHAT_PORT/);
  }
});

test('require a matching release and a resident model before opening the app', () => {
  const info = {ok:true, coverage:{release:'data'}, model_state:'ready', model_worker:{resident:true}};
  checkStatus(info, 'data');
  assert.throws(() => checkStatus(info, 'other'), /버전/);
  assert.throws(() => checkStatus({...info, model_worker:{resident:false}}, 'data'), /35B/);
  assert.throws(() => checkStatus({...info, model_state:'offline'}, 'data'), /35B/);
});
