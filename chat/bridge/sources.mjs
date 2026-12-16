import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {createInterface} from 'node:readline';

export const marker='!ktl-read ';
const script=fileURLToPath(new URL('../sources/local_data.py',import.meta.url));
export const python=process.env.KTL_LOCAL_PYTHON||(process.platform==='win32'?'python':'python3');

// No remote database route. The only child here is the local read-only SQLite adapter.
export function sources(child){
  let worker;
  const pending=new Map();
  function finish(id,data){
    const timer=pending.get(id);
    if(!timer)return;
    clearTimeout(timer); pending.delete(id);
    if(child.stdin.writable)child.stdin.write(marker+JSON.stringify({id,data})+'\n');
  }
  function close(proc){
    if(!proc||proc!==worker)return;
    worker=undefined;
    for(const id of pending.keys())finish(id,{error:'PC의 로컬 테스트 자료와 Python 실행 환경을 확인하세요.'});
    proc.stdin.destroy();
    if(proc.exitCode===null)proc.kill();
  }
  function start(){
    const proc=spawn(python,['-I','-B','-u','-X','utf8',script],{
      windowsHide:true,shell:false,stdio:['pipe','pipe','ignore']});
    worker=proc;
    proc.on('exit',()=>close(proc));proc.on('error',()=>close(proc));proc.stdin.on('error',()=>close(proc));
    createInterface({input:proc.stdout,crlfDelay:Infinity}).on('line',line=>{
      if(worker!==proc)return;
      try{
        const {id,data}=JSON.parse(line);
        if(!data.error&&!(data.read_only===true&&data.origin==='pc_sqlite'&&Array.isArray(data.rows)))
          return close(proc);
        finish(id,data);
      }catch{close(proc);}
    });
    return proc;
  }
  child.once('exit',()=>close(worker));
  return line=>{
    if(!line.startsWith(marker))return false;
    let req;
    try{req=JSON.parse(line.slice(marker.length));}catch{return true;}
    const {id,name,args}=req;
    if(!Number.isSafeInteger(id)||pending.has(id))return true;
    const proc=worker||start();
    pending.set(id,setTimeout(()=>close(proc),45000));
    if(line.length>8192)finish(id,{error:'조회 인수가 너무 깁니다.'});
    else proc.stdin.write(JSON.stringify({id,name,args})+'\n');
    return true;
  };
}
