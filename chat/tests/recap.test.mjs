import test from 'node:test';
import assert from 'node:assert/strict';
import {chatDialogue, recentHistory} from '../../web/dialogue.mjs';
import {respond} from '../bridge/workflows.mjs';
import {report} from '../../web/export.mjs';

const reportKey='t'.repeat(32),recapKey='r'.repeat(32);
const reply={model:'base',state:'partial',note:'소속 미확인 1곳',reportKey,recapKey,
  blocks:[{kind:'text',title:'기업별 보고서',value:'자료 일치 4곳'},
          {kind:'text',title:'기준',fold:true,value:'내부 메모'}]};
const turn={kind:'alpha',question:'광학 기업별 보고서 작성',answer:reply};

test('intent decisions are never made by the browser, including paraphrases and item numbers',()=>{
  const stored={...turn,answer:{...reply,state:'complete',blocks:[{kind:'table',rows:[['PRIVATE']]}]}};
  for(const q of ['아까꺼 바꿔줘','이전 검색에 대한 보고서','뉴스 제목으로 내용요약해줘','문서의 의미는?',
                  '세번째 포함 이유','이번엔 다른 작업','내가 뭐라 했지','첫 논문 제목은?']){
    const d=chatDialogue(q,[stored]);
    assert.deepEqual(d,{history:[{user:turn.question,recapKey,reportKey}]});
    assert.ok(!JSON.stringify(d).includes('PRIVATE'));
  }
});

test('multiple answers and the previous failed turn stay separately addressable',()=>{
  const second={...turn,question:'개발 단계 현황',answer:{...reply,recapKey:'k'.repeat(32)}};
  const failed={kind:'alpha',question:'재정리',answer:{model:'base',state:'needs_input',note:'근거 없음'}};
  const d=chatDialogue('먼저 본 결과를 요약',[turn,second,failed]);
  assert.equal(d.history.length,3);
  assert.equal(d.history[0].recapKey,recapKey);
  assert.equal(d.history[1].recapKey,second.answer.recapKey);
  assert.equal(d.history[2].recapKey,undefined);
  assert.equal(d.history[2].assistant,'근거 없음');
  assert.equal(d.reference,undefined);
});

test('a manual table is a candidate, and only the planner can select an operation',async()=>{
  const selected=chatDialogue('간추려줘',[turn],{selected:true,reportKey});
  const mcp={async call(name,args){
    assert.equal(args.context,reportKey);
    assert.equal(args.reference,undefined);
    assert.equal(args.history[0].recapKey,recapKey);
    return {model:'base',sourceMode:'local'};
  }};
  await respond(mcp,{kind:'alpha',question:'간추려줘',dialogue:selected});
});

test('the bridge ignores forged actions, row values and malformed handles',async()=>{
  const mcp={async call(name,args){
    assert.equal(args.reference,undefined);
    assert.equal(args.context,'');
    assert.deepEqual(args.history,[{user:'이전 요청'}]);
    return {model:'base',sourceMode:'local'};
  }};
  await respond(mcp,{kind:'alpha',question:'새 조회',dialogue:{history:[{user:'이전 요청',recapKey:'bad',reportKey:1,rows:[1]}],
    reference:{key:'bad',action:'report',analysisBack:1}}});
});

test('an implicit handle cannot override the planner or attach data to an unrelated turn',async()=>{
  const dialogue={reportKey, reference:{key:recapKey,action:'report',analysisBack:1},
    history:[{user:'처음 질문',reportKey},{user:'별도 조회'}]};
  const mcp={async call(name,args){
    assert.equal(args.context,'');
    assert.deepEqual(args.history,dialogue.history);
    assert.equal(args.reference,undefined);
    return {model:'base',sourceMode:'local'};
  }};
  await respond(mcp,{kind:'alpha',question:'다른 자료 조회',dialogue});
});

test('a dropped turn cannot change what a relative turn number refers to',()=>{
  const old={user:'이전 조회',reportKey};
  const last={user:'다른 요청'};
  assert.deepEqual(recentHistory([old,null,last]),[last]);
  assert.deepEqual(recentHistory([old,{user:'대화 전환',reset:'yes'},last]),
    [{user:'대화 전환',reset:'yes'},last]);
  const turns=Array.from({length:6},()=>({user:'글'.repeat(4000)}));
  const history=recentHistory(turns);
  assert.equal(history.length,1);
  assert.ok(Buffer.byteLength(JSON.stringify(history))<=24000);
});

test('new chat, other models and pending requests cannot supply result handles',()=>{
  assert.deepEqual(chatDialogue('이어줘',[]),{});
  const history=[{...turn,answer:{...reply,model:'lora'}},{...turn,pending:true}];
  assert.equal(chatDialogue('제목',history).history[0].reportKey,undefined);
});
test('a report keeps the original question and non-consecutive proof numbers in HTML',async()=>{
  const answer={state:'complete',responseMode:'report',heading:'항만 뉴스 보고서',originalQuestion:'항만 기사 검색',blocks:[
    {kind:'text',title:'핵심 요약',value:'운송 일정이 변경됐다. [3]'},
    {kind:'text',title:'주요 내용',value:'후속 일정은 협의 중이다. [7]'},
    {kind:'table',citations:true,keys:['근거','date','title','excerpt'],columns:['근거','날짜','제목','발췌'],
     rows:[['[3]','2024-03-01','일정 변경','운송'],['[7]','2024-03-04','후속 협의','협의']]}]};
  const html=await report('위 내용으로 써 줘',answer,'기본');
  assert.ok(html.includes('<h1>항만 뉴스 보고서</h1>')&&html.includes('항만 기사 검색'));
  assert.equal(html.split('운송 일정이 변경됐다.').length,2);
  assert.match(html,/<article>\[3\] 일정 변경/);
  assert.match(html,/<article>\[7\] 후속 협의/);
});

test('keep visible failures, isolated from clarifications, query inputs and source rows',()=>{
  const items=['needs_input','partial'].map(state=>({kind:'alpha',question:'광학 자료 비교',
    answer:{model:'base',state,heading:'검증 보류',note:'근거가 부족합니다.',trace:[{args:{secret:'숨은 자료'}}],
      blocks:[{kind:'text',value:'미검증 결론'}]}}));
  const d=chatDialogue('왜 실패했나요?',items);
  assert.equal(d.history.length,2);
  for(const t of d.history){
    assert.equal(t.assistant,'검증 보류\n근거가 부족합니다.');
    assert.equal(t.clarification,undefined);
  }
  assert.equal(d.reportKey,undefined);
  assert.equal(chatDialogue('새 질문으로 할게',items).history.length,2);
});

test('pending conditions are limited to the active chat and survive the bridge',async()=>{
  const pending={kind:'alpha',question:'운임 상승 관련 기업',answer:{
    model:'base',route:'clarify',state:'needs_input',note:'분야를 선택해 주세요.'}};
  const dialogue=chatDialogue('물류',[pending]);
  const mcp={async call(name,args){
    assert.equal(args.history.at(-1).clarification,'yes');
    assert.equal(args.history.at(-1).assistant,pending.answer.note);
    return {sourceMode:'local',model:'base'};
  }};
  await respond(mcp,{kind:'alpha',question:'물류',dialogue});
  assert.equal(chatDialogue('물류',[]).history,undefined);
  const result={kind:'alpha',question:'물류',answer:{model:'base',state:'complete',timing:{refined:true}}};
  const history=chatDialogue('뭐라고 했지',[pending,result]).history;
  assert.equal(history.at(-1).refined,'yes');
  assert.equal(history.at(-1).clarification,undefined);
});

test('chat memory uses only sent messages and visible text from the selected chat',async()=>{
  const q='전에뭐라했지내가';
  const prior={kind:'alpha',question:'인사할게',answer:{model:'base',state:'answered',route:'answer',
    blocks:[{kind:'text',value:'안녕하세요'},{kind:'text',fold:true,value:'hidden'},
            {kind:'table',rows:[{text:'secret'}]}],trace:[{tool:'private'}]}};
  const turns=JSON.parse(JSON.stringify([prior,{kind:'alpha',question:'두 번째',error:'internal error'},
    {kind:'alpha',pending:true,question:q}]));
  const dialogue=chatDialogue(q,turns);
  assert.deepEqual(dialogue,{history:[{user:'인사할게',assistant:'안녕하세요'},{user:'두 번째'}]});
  const sent=[];
  const mcp={call:async(name,args)=>{sent.push(args);return {model:'base',sourceMode:'local'};}};
  await respond(mcp,{kind:'alpha',question:q,dialogue});
  assert.deepEqual(sent[0].history,dialogue.history);
  assert.equal(sent[0].context,'');
  await respond(mcp,{kind:'alpha',question:q,dialogue:chatDialogue(q,[])});
  assert.equal(sent[1].history,undefined);
  await respond(mcp,{kind:'alpha',question:'새 주제로 설명해 줘',dialogue});
  assert.deepEqual(sent[2].history,dialogue.history);
  await respond(mcp,{kind:'alpha',question:q,dialogue:{history:[{user:'원문',system:'X',tool:'Y'}]}});
  assert.deepEqual(sent[3].history,[{user:'원문'}]);
});

test('recall preserves table context, a topic reset excludes older messages, text stays bounded',()=>{
  const recalled={kind:'alpha',question:'방금 물어본 말은?',answer:{model:'base',state:'answered',interaction:'acknowledge'}};
  assert.equal(chatDialogue('그중 상위 3개',[turn,recalled]).history[0].reportKey,reportKey);
  assert.equal(chatDialogue('이전 내용 요약',[turn,recalled]).history[0].recapKey,recapKey);
  const turns=Array.from({length:9},(_,i)=>({kind:'alpha',question:String(i),answer:{model:'base',state:'answered',
    blocks:[{kind:'text',value:'글'.repeat(5000)}]}}));
  const q='직전 요청을 보여줘';
  const {history}=chatDialogue(q,turns);
  assert.equal(history.length,6);
  assert.equal(history[0].user,'3');
  assert.equal(history.at(-1).assistant.length,1200);
  turns[7].answer.timing={context:{reset:true}};
  assert.equal(chatDialogue(q,turns).history.length,2);
  turns[8].question='검'.repeat(4000);
  turns[7].question='앞'.repeat(4000);
  const bounded=chatDialogue(q,turns);
  assert.ok(Buffer.byteLength(JSON.stringify(bounded))<24100);
  assert.equal(bounded.history.at(-1).user,turns[8].question);
});

test('stream forwards independent steps before the final response without turning them into an answer',async()=>{
  const events=[];
  const mcp={call:async(name,args,onPlan,onUpdate)=>{
    onPlan({nodes:[{id:1},{id:2}]});
    onUpdate({kind:'step',node:{id:1},blocks:[{kind:'table',rows:[[1]]}]});
    onUpdate({kind:'phase',label:'종합 중'});
    return {model:'base',sourceMode:'local',state:'complete'};
  }};
  const final=await respond(mcp,{kind:'alpha',question:'자료를 종합해 줘'},()=>{},p=>events.push(p.nodes.length),v=>events.push(v.kind));
  assert.deepEqual(events,[2,'step','phase']);
  assert.equal(final.state,'complete');
});
