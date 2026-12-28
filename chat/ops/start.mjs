import {execFileSync, spawn, spawnSync} from 'node:child_process';
import {closeSync, existsSync, openSync, readFileSync} from 'node:fs';
import {homedir} from 'node:os';
import {resolve} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {pathToFileURL} from 'node:url';

const tools = JSON.parse(readFileSync(new URL('../../config/tools.json', import.meta.url))).tools;

export function settings(text) {
  const required = ['MCP_DATA_DIR', 'KTL_SSH_HOST', 'KTL_CHAT_REMOTE_DIR', 'KTL_CHAT_REMOTE_PYTHON',
    'KTL_RELEASE_MODE', 'KTL_CHAT_PORT'];
  const config = {};
  for (const line of text.split('\n').map(s => s.trim())) {
    if (!line || line.startsWith('#')) continue;
    const sep = line.indexOf('=');
    const key = line.slice(0, sep);
    if (sep < 1 || (!required.includes(key) && key !== 'MCP_FINANCE_CHECKS') || Object.hasOwn(config, key)) {
      throw Error('.env.linux에 잘못된 항목 또는 중복이 있습니다. .env.linux.example을 확인하세요.');
    }
    config[key] = line.slice(sep + 1).trim().replace(/^(['"])(.*)\1$/, '$2');
  }
  for (const key of required) if (!config[key]) throw Error('.env.linux에 ' + key + ' 값이 필요합니다.');
  if (!['deploy', 'verify'].includes(config.KTL_RELEASE_MODE)) throw Error('KTL_RELEASE_MODE는 verify 또는 deploy입니다.');
  if (!/^[1-9]\d{0,4}$/.test(config.KTL_CHAT_PORT) || Number(config.KTL_CHAT_PORT) > 65535) {
    throw Error('KTL_CHAT_PORT는 1~65535 정수여야 합니다.');
  }
  const localPath = value => value.startsWith('~/') ? resolve(homedir(), value.slice(2)) : resolve(value);
  config.MCP_DATA_DIR = localPath(config.MCP_DATA_DIR);
  config.MCP_FINANCE_CHECKS = config.MCP_FINANCE_CHECKS
    ? localPath(config.MCP_FINANCE_CHECKS) : resolve(config.MCP_DATA_DIR, tools.finance_checks);
  config.KTL_LOCAL_PYTHON = resolve('.venv-linux/bin/python');
  return config;
}

function checkData(config) {
  if (!existsSync(resolve(config.MCP_DATA_DIR, tools.database))) {
    throw Error('MCP_DATA_DIR에 ' + tools.database + ' 파일이 필요합니다.');
  }
  if (existsSync(resolve(config.MCP_DATA_DIR, tools.companies)) && !existsSync(config.MCP_FINANCE_CHECKS)) {
    throw Error('기업 DB의 재무 검증 파일(MCP_FINANCE_CHECKS)을 확인하세요.');
  }
  const output = execFileSync(config.KTL_LOCAL_PYTHON, ['-I', '-B', '-X', 'utf8', 'chat/sources/local_data.py'], {
    input: '{"id":1,"name":"coverage","args":{}}\n', encoding: 'utf8', timeout: 60000,
  });
  const {data} = JSON.parse(output);
  const coverage = data?.rows?.[0];
  if (!data?.read_only || !coverage?.release) throw Error('SQLite 자료의 형식과 읽기 권한을 확인하세요.');
  if (coverage.business_error) throw Error('기업 DB와 재무 검증 파일의 버전과 경로를 확인하세요.');
  if (!coverage.business) console.warn('기업 DB가 없어 기업 재무 조회가 제한됩니다.');
  return coverage.release;
}

async function request(url, timeout) {
  const response = await fetch(url, {redirect: 'error', signal: AbortSignal.timeout(timeout)});
  if (!response.ok) {
    const info = await response.json().catch(() => ({}));
    const detail = String(info.error || '연결 상태를 확인하세요.').replace(/[\x00-\x1f\x7f]/g, ' ').slice(0, 240);
    throw Error('HTTP ' + response.status + ' · ' + detail);
  }
  return response.json();
}

async function running(url, id) {
  try {
    const info = await request(url + '/api/app', 2500);
    if (info.app === 'ktl-mcp-chat' && info.appId === id) return true;
  } catch (err) {
    if (err.cause?.code === 'ECONNREFUSED') return false;
  }
  throw Error('다른 앱 또는 설정이 포트를 사용합니다. .env.linux의 KTL_CHAT_PORT를 변경하세요.');
}

export function checkStatus(info, release) {
  if (!info.ok || info.coverage?.release !== release) throw Error('기존 앱과 로컬 DB의 자료 버전이 다릅니다.');
  if (['busy', 'loading', 'waiting_gpu'].includes(info.model_state)) {
    console.warn('35B 준비 대기 중 (' + info.model_state + ')');
  } else if (info.model_state !== 'ready' || !info.model_worker?.resident) {
    throw Error('KTL의 35B 워커와 KTL_CHAT_MODEL_ID, KTL_CHAT_RESIDENT_DIR 설정을 확인하세요.');
  }
}

async function openBrowser(url) {
  const commands = [['xdg-open', url], ['gio', 'open', url]];
  if (process.env.WSL_INTEROP || process.env.WSL_DISTRO_NAME) {
    commands.unshift(['wslview', url], ['rundll32.exe', 'url.dll,FileProtocolHandler', url]);
  }
  for (const [command, ...args] of commands) {
    const opened = await new Promise(done => {
      const app = spawn(command, args, {detached: true, stdio: 'ignore'});
      // Some xdg-open implementations wait for the browser window to close.
      const timer = setTimeout(() => { app.unref(); done(true); }, 2000);
      app.once('error', () => { clearTimeout(timer); done(false); });
      app.once('exit', code => { clearTimeout(timer); done(code === 0); });
    });
    if (opened) return;
  }
  console.warn('브라우저에서 위 주소를 직접 열어 주세요.');
}

async function launchServer(url, id, mode) {
  if (await running(url, id)) return;
  const result = spawnSync(process.execPath, ['chat/ops/release.mjs', mode], {stdio: 'inherit'});
  if (result.status !== 0) throw Error('KTL ' + mode + ' 실패. SSH 별칭·배포 경로·버전과 권한을 확인하세요.');
  const log = '.venv-linux/server-' + process.env.KTL_CHAT_PORT + '.log';
  const fd = openSync(log, 'a', 0o600);
  let child;
  try {
    child = spawn(process.execPath, ['chat/server.mjs'], {detached: true, stdio: ['ignore', fd, fd]});
  } finally {
    closeSync(fd);
  }
  try {
    for (let i = 0; i < 50; i++) {
      await delay(200);
      if (child.exitCode !== null || child.signalCode) break;
      if (await running(url, id)) return child;
    }
    throw Error('서버 시작 실패. 로그 확인: ' + log);
  } catch (err) {
    child.kill();
    throw err;
  }
}

async function start() {
  const config = settings(readFileSync('.env.linux', 'utf8'));
  Object.assign(process.env, config);
  // release.mjs reads SSH settings once at import time.
  const {appIdentity} = await import('./release.mjs');
  const id = appIdentity();
  const url = 'http://127.0.0.1:' + config.KTL_CHAT_PORT;
  console.log('[3/4] 읽기 전용 SQLite 연결 검사');
  const release = checkData(config);
  console.log('[4/4] KTL 연결과 MCP TEST 확인');
  const child = await launchServer(url, id, config.KTL_RELEASE_MODE);
  try {
    checkStatus(await request(url + '/api/status', 60000), release);
    child?.unref();
  } catch (err) {
    child?.kill();
    throw err;
  }
  console.log('MCP TEST ' + url);
  if (!process.argv.includes('--no-browser')) await openBrowser(url);
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  start().catch(err => {
    console.error('MCP TEST: ' + err.message);
    process.exitCode = 1;
  });
}
