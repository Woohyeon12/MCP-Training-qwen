import {sources} from './bridge/sources.mjs';
import {chat, timeoutMs} from './bridge/config.mjs';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';

const host = process.env.KTL_SSH_HOST || chat.ssh.host;
const service = process.env.KTL_CHAT_REMOTE_DIR || chat.ssh.remote_dir;
const python = process.env.KTL_CHAT_REMOTE_PYTHON || chat.ssh.python;
function sshProcess() {
  if (!/^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$/.test(host) ||
      ![service,python].every(value => /^\/[a-zA-Z0-9_./-]+$/.test(value))) {
    throw new Error('SSH 별칭과 원격 절대 경로를 확인하세요.');
  }
  const remote = python + ' -B -u ' + service + '/live_stdio.py';
  return spawn('ssh', ['-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12',
    '-o', 'ServerAliveInterval=25', '-o', 'ServerAliveCountMax=3', host, remote],
    { shell: false, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] });
}

export class KtlMcp {
  constructor() { this.nextId = 1; this.pending = new Map(); }
  async connect() {
    if (!this.ready) {
      const attempt = this.initialize();
      this.ready = attempt;
      try { await attempt; } catch (error) { if (this.ready === attempt) this.close(); throw error; }
    }
    return this.ready;
  }
  async initialize() {
    const child = sshProcess(); const intercept=sources(child);this.proc = child;
    let diagnostic = '';
    child.stderr.setEncoding('utf8').on('data', chunk => { diagnostic = (diagnostic + chunk).slice(-4000); });
    const ended = err => {
      if (this.proc !== child) return;
      this.close(err || new Error('KTL 연결이 끊겼습니다. ' + diagnostic.split('\n').filter(s => /denied|timed out|not found|Error:/.test(s)).slice(-1).join('').slice(0,240)));
    };
    child.once('error', ended);
    child.once('exit', () => ended());
    child.stdin.on('error', ended);
    const lines = createInterface({ input: child.stdout, crlfDelay: Infinity });
    lines.on('line', line => {
      if (this.proc !== child || !line.trim() || intercept?.(line)) return;
      let msg; try { msg = JSON.parse(line); } catch { return ended(new Error('KTL MCP 응답 형식이 잘못됐습니다.')); }
      if(msg.method==='notifications/progress'){
        const pending=this.pending.get(msg.params?.progressToken);
        if(pending?.onPlan||pending?.onUpdate){
          let event;
          try{event=JSON.parse(msg.params.message);}catch{return;}
          if(event?.type==='execution_plan'&&Array.isArray(event.plan?.nodes))pending.onPlan?.(event.plan);
          if(event?.type==='execution_update'&&event.value?.kind)pending.onUpdate?.(event.value);
        }
        return;
      }
      const req = this.pending.get(msg.id);
      if (!req) return;
      this.pending.delete(msg.id); clearTimeout(req.timer);
      if (msg.error) req.reject(new Error(msg.error.message || 'MCP 요청 오류'));
      else req.resolve(msg.result);
    });
    const hello = await this.request('initialize', { protocolVersion: '2025-11-25', capabilities: {},
      clientInfo: {name: 'ktl-local-chat', version: '1.0.0'} }, 35000);
    if (!hello?.capabilities?.tools) throw new Error('KTL이 도구 목록을 제공하지 않습니다.');
    child.stdin.write(JSON.stringify({jsonrpc:'2.0',method:'notifications/initialized'}) + '\n');
    const all = []; let cursor;
    do {
      const page = await this.request('tools/list', cursor ? {cursor} : {});
      all.push(...page.tools); cursor = page.nextCursor;
    } while (cursor);
    this.tools = all; return all;
  }
  request(method, params, timeout = 45000, onPlan, onUpdate) {
    const id = this.nextId++;
    return new Promise((resolve,reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error('KTL 응답 대기 시간을 초과했습니다.'));
      }, timeout);
      this.pending.set(id,{resolve,reject,timer,onPlan,onUpdate});
      if(onPlan||onUpdate)params={...params,_meta:{progressToken:id}};
      this.proc.stdin.write(JSON.stringify({jsonrpc:'2.0',id,method,params}) + '\n');
    });
  }
  async call(name, args = {}, onPlan, onUpdate) {
    const tools = await this.connect();
    if (!tools.some(t=>t.name===name)) throw new Error('등록되지 않은 MCP 도구입니다.');
    const result = await this.request('tools/call',{name,arguments:args},timeoutMs,onPlan,onUpdate);
    const snippet = result.content?.find(x=>x.type==='text')?.text;
    if (result.isError) throw new Error((snippet || 'KTL 조회 실패').slice(0,550));
    let data = result.structuredContent;
    if (!data && snippet) data = JSON.parse(snippet);
    if (data && Object.keys(data).length===1 && Object.hasOwn(data,'result')) data=data.result;
    if (!data || typeof data!=='object') throw new Error('도구 반환값을 확인할 수 없습니다.');
    return data;
  }
  close(reason = new Error('KTL 연결을 종료했습니다.')) {
    const old = this.proc; this.proc = null; this.ready = null; this.tools = null;
    for (const req of this.pending.values()) { clearTimeout(req.timer); req.reject(reason); }
    this.pending.clear(); if (old && old.exitCode===null) { old.stdin.destroy(); old.kill(); }
  }
}

// Standard local stdio entry point for other MCP clients, transparently backed by KTL.
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const child=sshProcess();
  const route=sources(child);
  createInterface({input:process.stdin,crlfDelay:Infinity}).on('line',line=>{
    if(line.trimStart().startsWith('{'))child.stdin.write(line+'\n');
  }).on('close',()=>child.stdin.end());
  createInterface({input:child.stdout,crlfDelay:Infinity}).on('line',line=>{
    if(!route?.(line))process.stdout.write(line+'\n');
  });
  child.stderr.pipe(process.stderr);
  child.stdin.on('error',()=>{});
  child.on('error',e=>{console.error(e.message);process.exitCode=1;process.stdin.destroy();});
  child.on('exit',(code)=>{process.stdin.destroy();process.exitCode=code??1;});
  process.on('SIGINT',()=>child.kill()); process.on('SIGTERM',()=>child.kill());
}
