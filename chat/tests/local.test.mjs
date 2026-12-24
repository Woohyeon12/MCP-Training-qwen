import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {catalog} from '../bridge/live.mjs';
import {respond} from '../bridge/workflows.mjs';

const tools=[
  {name:'ktl_chat_status'}, {name:'ask_ktl_alpha'}, {name:'read_result_table'},
  {name:'demo',description:'기업 · 기업별 조회\n입력한 기업을 찾습니다.',inputSchema:{
    properties:{names:{type:'array'},limit:{type:'integer',default:3},month:{anyOf:[{type:'integer'},{type:'null'}]}},
    required:['names']}}
];

test('visible forms follow the actual tool schema',()=>{
  const menu=catalog(tools);
  assert.equal(menu.length,1);
  assert.equal(menu[0].domain,'기업');
  assert.equal(menu[0].name,'기업별 조회');
  assert.deepEqual(menu[0].fields.map(f=>[f.type,f.required]),[['organizations',true],['number',false],['number',false]]);
});

test('old modes, hidden tools and unexpected arguments cannot reach the reader',async()=>{
  let calls=0;
  const mcp={connect:async()=>tools,call:async()=>{calls++;return {sourceMode:'local'}}};
  await assert.rejects(respond(mcp,{kind:'ktl_chat_status'}));
  await assert.rejects(respond(mcp,{kind:'demo',args:{source:'live'}}));
  assert.equal(calls,0);
  await respond(mcp,{kind:'demo',args:{names:['예시']}});assert.equal(calls,1);
  await assert.rejects(respond({...mcp,call:async()=>({live:true})},{kind:'demo'}));
});

test('the active model uses only the PC data path and retired model requests never run',async()=>{
  const calls=[];
  const mcp={call:async(name,{model})=>{calls.push(model);return {model,sourceMode:'local'};}};
  const result=await respond(mcp,{kind:'alpha',question:'관련 논문'});
  assert.equal(result.sourceMode,'local');
  await assert.rejects(respond(mcp,{kind:'compare_models',question:'관련 논문'}),/지원하지/);
  assert.deepEqual(calls,['base']);
  for(const file of ['../mcp.mjs','../bridge/sources.mjs','../server.mjs']){
    const code=readFileSync(new URL(file,import.meta.url),'utf8');
    assert.doesNotMatch(code,/(?:cpu|scrap)-server|company_data\.py|news_data\.py/);
  }
});
