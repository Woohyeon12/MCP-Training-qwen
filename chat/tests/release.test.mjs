import test from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {appIdentity, bundle, releaseId, remote} from '../ops/release.mjs';
import {run} from '../cli.mjs';

test('the web client pins the shared remote code and excludes run data', () => {
  const {files, manifest} = bundle();
  for (const name of ['chat/remote/live_stdio.py', 'core/executor.py', 'training/status.py',
    'config/model.json', 'serving/planner.py', 'prompts/planner/instructions.txt']) {
    assert.ok(files[name], name);
  }
  const sha = body => createHash('sha256').update(body).digest('hex');
  assert.equal(manifest, Object.keys(files).sort().map(path => {
    assert.match(path, /^(?:(?:config|prompts)\/.*\.(?:json|txt)|(?:chat\/remote\/|[a-z]+\/)?[a-z_]+\.py)$/);
    const source = readFileSync(new URL('../../' + path, import.meta.url), 'utf8').replaceAll('\r\n', '\n');
    return sha(source) + '  ' + path + '\n';
  }).join(''));
  assert.equal(releaseId, sha(manifest));
  assert.ok(remote.includes('/releases/' + releaseId));
  assert.ok(remote.includes('sha256sum --strict --quiet --check'));
  const config = JSON.parse(readFileSync(new URL('../../.vscode/mcp.json', import.meta.url)));
  assert.match(config.servers['mcp-research'].args[0], /\/chat\/mcp\.mjs$/);
});

function identity(action, env = process.env) {
  return execFileSync(process.execPath, ['ops/release.mjs', action], {
    cwd: new URL('../', import.meta.url), encoding: 'utf8', env,
  }).trim();
}

test('PC edits invalidate process reuse without changing the remote release', () => {
  const cliId = identity('app-id');
  assert.equal(cliId, appIdentity());
  const {files} = bundle();
  for (const path of ['chat/server.mjs', 'chat/mcp.mjs', 'chat/bridge/workflows.mjs',
    'chat/sources/local_data.py', 'web/dialogue.mjs']) {
    assert.ok(!(path in files), path);
    const changed = appIdentity(url => {
      const text = readFileSync(url, 'utf8').replaceAll('\r\n', '\n');
      return url.pathname.endsWith('/' + path) ? text + '\n' : text;
    });
    assert.notEqual(changed, cliId, path);
  }
});

test('changing the SSH target or local data settings invalidates only the PC process', () => {
  const settings = {
    KTL_SSH_HOST: 'test-host', KTL_CHAT_REMOTE_DIR: '/opt/app', KTL_CHAT_REMOTE_PYTHON: '/opt/python',
    KTL_LOCAL_PYTHON: 'python', MCP_DATA_DIR: 'data', MCP_FINANCE_CHECKS: 'finance.json',
  };
  const env = {...process.env, ...settings};
  const id = identity('app-id', env);
  assert.match(id, /^[a-f0-9]{64}$/);
  assert.equal(identity('id', env), releaseId);
  for (const [key, value] of Object.entries(settings)) {
    assert.notEqual(identity('app-id', {...env, [key]: value + '2'}), id, key);
  }
});

test('CLI queries use the web client argument and result checks', async () => {
  const tools = [{name:'ktl_chat_status'}, {name:'demo', description:'자료', inputSchema:{properties:{}}}];
  const client = {
    connect: async () => tools,
    call: async (name, args = {}) => ({name, ...args, sourceMode:'local'}),
  };
  assert.equal(await run(client, ['tools']), tools);
  assert.equal((await run(client, ['status'])).name, 'ktl_chat_status');
  assert.equal((await run(client, ['call', 'demo'])).name, 'demo');
  assert.equal((await run(client, ['ask', '질문'])).model, 'base');
  await assert.rejects(run(client, ['call', 'ktl_chat_status']));
  await assert.rejects(run(client, ['call', 'demo', '--args', '{"extra":true}']));
  await assert.rejects(run(client, ['ask', '질문', '--model', 'unknown']));
});
