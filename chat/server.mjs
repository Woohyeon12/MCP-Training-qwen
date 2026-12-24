import limits from '../config/execution.json' with {type:'json'};
import {catalog} from './bridge/live.mjs';
import {chat, enabledModel, timeoutMs} from './bridge/config.mjs';
import http from 'node:http';
import {readFile} from 'node:fs/promises';
import {KtlMcp} from './mcp.mjs';
import {appIdentity, releaseId} from './ops/release.mjs';
import {respond, retiredModel} from './bridge/workflows.mjs';
import {workbook} from './bridge/workbook.mjs';

const appId=appIdentity();
const port=Number(process.env.KTL_CHAT_PORT||chat.port);
const host='127.0.0.1', authority=host+':'+port, origin='http://'+authority;
const mcp=new KtlMcp();
const assets=new Map([['/', ['index.html','text/html']],['/app.js',['app.js','text/javascript']],['/dialogue.mjs',['dialogue.mjs','text/javascript']],['/style.css',['style.css','text/css']]]);
for(const name of ['export.mjs','insights.mjs','presentation.mjs','charts.mjs','vendor/echarts.min.js'])assets.set('/'+name,[name,'text/javascript']);

const json=(res,status,obj)=>{res.writeHead(status,{'Content-Type':'application/json; charset=utf-8'});res.end(JSON.stringify(obj));};
async function body(req,limit=limits.execution.history_bytes+6*limits.execution.max_question_chars+1024) {
  const chunks=[];let len=0;
  for await(const c of req){len+=c.length;if(len>limit)throw Error('요청이 너무 큽니다.');chunks.push(c);}
  return JSON.parse(Buffer.concat(chunks).toString('utf8'));
}
let running=0;
const server=http.createServer(async (req,res)=>{
  res.setHeader('Cache-Control','no-store');
  res.setHeader('X-Content-Type-Options','nosniff');
  res.setHeader('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'");
  if(req.headers.host!==authority || (req.headers.origin && req.headers.origin!==origin))return json(res,403,{error:'로컬 화면에서만 사용할 수 있습니다.'});
  try{
    const url=new URL(req.url,origin),path=url.pathname;
    if(path==='/'&&url.searchParams.has('source')){
      res.writeHead(302,{Location:'/'});return res.end();
    }
    if(req.method==='POST'&&url.searchParams.has('source'))
      return json(res,409,{error:'로컬 자료 전용으로 바뀌었습니다. 화면을 새로고침하세요.'});
    if(req.method==='GET' && path==='/config/execution.json'){
      const {max_question_chars,history_turns,history_bytes,history_reply_chars}=limits.execution;
      return json(res,200,{execution:{max_question_chars,history_turns,history_bytes,history_reply_chars}});
    }
    if(req.method==='GET' && assets.has(path)){
      const [name,kind]=assets.get(path);
      const bytes=await readFile(new URL('../web/'+name,import.meta.url));
      res.writeHead(200,{'Content-Type':kind+'; charset=utf-8'});return res.end(bytes);
    }
    if(req.method==='GET'&&path==='/api/app')return json(res,200,{app:'ktl-mcp-chat',version:5,appId,releaseId,sourceMode:"local",answerRouting:true,active:running});
    if(req.method==='GET'&&path==='/api/status'){
      const tools=await mcp.connect();
      const info=await mcp.call('ktl_chat_status');
      if(info.split!=='local'||!info.coverage?.counts)throw Error('로컬 시험 자료 연결을 확인하세요.');
      const models=(info.active_models||['base']).filter(enabledModel).map(id=>{
        const worker=info.model_workers?.[id]??info.model_worker;
        const cycle=Number.isInteger(worker?.cycle)?' '+worker.cycle+'주기':'';
        return {id,label:chat.models[id].label+cycle,state:worker?.state,gpu:worker?.gpu};
      });
      return json(res,200,{ok:true,host:'KTL',...info,releaseId,models,catalog:catalog(tools)});
    }
    if(path==='/api/workbook'&&req.method==='POST'){
      if(!/^application\/json\b/i.test(req.headers['content-type']||''))return json(res,415,{error:'JSON 본문이 필요합니다.'});
      if(running>=chat.max_requests)return json(res,429,{error:'다른 작업이 끝난 뒤 다시 시도하세요.'});
      running++;
      try{
        const data=await workbook(await body(req,12*1024*1024));
        res.writeHead(200,{'Content-Type':'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet','Content-Disposition':'attachment; filename="MCP.xlsx"'});
        return res.end(data);
      }finally{running--;}
    }
    if(path==='/api/result'&&req.method==='POST'){
      if(!/^application\/json\b/i.test(req.headers['content-type']||''))return json(res,415,{error:'JSON 본문이 필요합니다.'});
      const {reportKey,model='base'}=await body(req);
      if(!enabledModel(model))return json(res,400,{error:'모델을 확인하세요.'});
      if(typeof reportKey!=='string'||!/^[\w-]{32}$/.test(reportKey))return json(res,400,{error:'결과 번호를 확인하세요.'});
      const data=await mcp.call('read_result_table',{context:reportKey,model});
      return data.expired?json(res,410,{error:'결과가 만료되었습니다. 원래 조회를 다시 실행하세요.'}):json(res,200,data);
    }
    if(path==='/api/chat'&&req.method==='POST'){
      if(!/^application\/json\b/i.test(req.headers['content-type']||''))return json(res,415,{error:'JSON 본문이 필요합니다.'});
      const query=await body(req);
      if(retiredModel(query))
        return json(res,409,{error:'현재 서비스에서 지원하지 않는 모델입니다.'});
      if(!query || Array.isArray(query) || typeof query!=='object')return json(res,400,{error:'질문 형식을 확인해 주세요.'});
      if(running>=chat.max_requests)return json(res,429,{error:'다른 조회가 끝난 뒤 다시 시도해 주세요.'});
      running++;
      res.writeHead(200,{'Content-Type':'application/x-ndjson; charset=utf-8'});
      const send=v=>{if(!res.destroyed)res.write(JSON.stringify(v)+'\n');};
      const pulse=setInterval(()=>send({event:'heartbeat'}),15000);
      try{send({event:'progress',text:'KTL에 연결하고 있습니다.'});
        const value=await respond(mcp,query,t=>send({event:'progress',text:t}),
          plan=>send({event:'plan',value:plan}),
          value=>send({event:'update',value}));
        send({event:'result',value});
      }catch(e){send({event:'error',text:e.message});}
      finally{clearInterval(pulse);running--;res.end();}
      return;
    }
    json(res,404,{error:'경로를 찾을 수 없습니다.'});
  }catch(e){
    if(!res.headersSent)json(res,503,{error:e.message});else res.end();
  }
});
server.requestTimeout=timeoutMs;
server.on('error',err=>{console.error('MCP TEST: '+err.message);process.exitCode=1;});
server.listen(port,host,()=>console.log('MCP TEST '+origin));
for(const sig of ['SIGINT','SIGTERM'])process.on(sig,()=>{mcp.close();server.close();process.exit(0);});
