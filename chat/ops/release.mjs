import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {readFileSync, readdirSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
import {chat} from '../bridge/config.mjs';

const root = new URL('../../', import.meta.url);
const sha = body => createHash('sha256').update(body).digest('hex');
const source = url => readFileSync(url, 'utf8').replaceAll('\r\n', '\n');

export const host = process.env.KTL_SSH_HOST || chat.ssh.host;
const service = process.env.KTL_CHAT_REMOTE_DIR || chat.ssh.remote_dir;
const python = process.env.KTL_CHAT_REMOTE_PYTHON || chat.ssh.python;
if (!/^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$/.test(host) ||
    ![service, python].every(p => /^\/[a-zA-Z0-9_./-]+$/.test(p) && !p.split('/').includes('..'))) {
  throw Error('SSH 별칭과 원격 절대 경로를 확인하세요.');
}

// The PC bridge and GPU socket directory are not part of the remote Python release.
export function bundle() {
  const paths = ['pipeline.py', 'settings.py'];
  for (const dir of ['chat/remote', 'core', 'serving', 'tools', 'training', 'evaluation', 'generation']) {
    for (const name of readdirSync(new URL(dir + '/', root))) {
      if (/^[a-z_]+\.py$/.test(name)) paths.push(dir + '/' + name);
    }
  }
  for (const name of ['model', 'tools', 'execution', 'training', 'evaluation']) paths.push('config/' + name + '.json');
  for (const entry of readdirSync(new URL('prompts/', root), {recursive: true})) {
    const name = entry.replaceAll('\\', '/');
    if (/^(?:[a-z_]+\/)*[a-z_]+\.txt$/.test(name)) paths.push('prompts/' + name);
  }
  return pack(paths);
}

function pack(paths, read = source) {
  const files = {};
  const manifest = paths.sort().map(name => {
    files[name] = read(new URL(name, root));
    return sha(files[name]) + '  ' + name + '\n';
  }).join('');
  return {id: sha(manifest), manifest, files};
}

export const releaseId = bundle().id;

// The PC process keeps the SSH session and SQLite worker bound to its startup settings.
export function appIdentity(read = source) {
  const paths = ['chat/server.mjs', 'chat/mcp.mjs', 'chat/ops/release.mjs',
    'web/dialogue.mjs', 'web/insights.mjs', 'web/presentation.mjs'];
  for (const [dir, ext] of [['chat/bridge', '.mjs'], ['chat/sources', '.py']]) {
    for (const name of readdirSync(new URL(dir + '/', root))) {
      if (name.endsWith(ext)) paths.push(dir + '/' + name);
    }
  }
  return sha(JSON.stringify([
    releaseId, pack(paths, read).id, host, service, python,
    process.env.KTL_LOCAL_PYTHON, process.env.MCP_DATA_DIR, process.env.MCP_FINANCE_CHECKS,
  ]));
}

const directory = service + '/releases/' + releaseId;
export const remote = [
  'cd ' + directory,
  'echo "' + releaseId + '  SHA256SUMS" | sha256sum --check --status',
  'sha256sum --strict --quiet --check SHA256SUMS',
  'exec env -u PYTHONPATH KTL_CHAT_RESIDENT_DIR="${KTL_CHAT_RESIDENT_DIR:-' + service + '/run}" ' + python + ' -B -u chat/remote/live_stdio.py',
].join(' && ');

function publish(action) {
  const payload = action === 'deploy' ? bundle() : {id: releaseId};
  if (payload.id !== releaseId) throw Error('Source changed during packaging.');
  const installer = source(new URL('./install.py', import.meta.url)).replaceAll("'", "'\\''");
  const command = python + " -B -c '" + installer + "' " + service + ' ' + action;
  const result = spawnSync('ssh', ['-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', host, command], {
    input: JSON.stringify(payload), stdio: ['pipe', 'inherit', 'inherit'], timeout: 90000,
  });
  if (result.error) throw result.error;
  if (result.status !== 0) throw Error('MCP release ' + action + ' failed.');
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  const action = process.argv[2];
  if (action === 'id') console.log(releaseId);
  else if (action === 'app-id') console.log(appIdentity());
  else if (['deploy', 'verify', 'activate'].includes(action)) publish(action);
  else throw Error('usage: node chat/ops/release.mjs id|app-id|deploy|verify|activate');
}
