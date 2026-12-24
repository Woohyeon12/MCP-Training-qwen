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

test('PC edits invalidate process reuse without changing the remote release', () => {
  const cliId = execFileSync(process.execPath, ['ops/release.mjs', 'app-id'], {
    cwd: new URL('../', import.meta.url), encoding: 'utf8',
  }).trim();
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
