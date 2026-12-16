import test from 'node:test';
import assert from 'node:assert/strict';
import {chatDialogue, dialogueForQuestion, dialogueState, isRecap, visibleRecap} from '../web/dialogue.mjs';
import {respond} from '../bridge/workflows.mjs';

const reportKey='t'.repeat(32),recapKey='r'.repeat(32);
const reply={model:'base',state:'partial',note:'소속 미확인 1곳',reportKey,recapKey,
  blocks:[{kind:'text',title:'기업별 보고서',value:'자료 일치 4곳'},
          {kind:'text',title:'기준',fold:true,value:'내부 메모'}]};
const turn={kind:'alpha',question:'광학 기업별 보고서 작성',answer:reply};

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

test('recap, table and fresh queries have separate contexts',()=>{
  const state=dialogueState([turn],'base');
  for(const q of ['이전내용 요약','방금 보여준 결과를 간단히 요약해줘','앞선 답변 정리']){
    assert.ok(isRecap(q));
    const choice=dialogueForQuestion(q,state);
    assert.equal(choice.reportKey,recapKey);
    assert.equal(dialogueForQuestion(q,choice).reportKey,recapKey);
  }
  assert.equal(dialogueForQuestion('그중 상위 3개',state).reportKey,reportKey);
  assert.equal(dialogueForQuestion('운송 기업별 매출보고서',state).reportKey,undefined);
  assert.equal(dialogueForQuestion('이전내용 요약',{...state,selected:true}).reportKey,reportKey);
  assert.equal(isRecap('이전 내용에 2023년 특허를 추가해 요약'),false);
});

test('a failed recap cannot replace the original table handle',()=>{
  const failed={kind:'alpha',question:'이전내용 요약',usedResult:recapKey,answer:{model:'base',state:'needs_input'}};
  const state=dialogueState([turn,failed],'base');
  assert.equal(state.reportKey,reportKey);
  assert.equal(state.recapKey,recapKey);
  assert.equal(visibleRecap([turn,failed]).note,reply.note);
  const other={kind:'alpha',question:'다른 회사 조회',answer:{model:'base',state:'needs_input'}};
  assert.equal(dialogueState([turn,other],'base').recapKey,undefined);
  assert.equal(visibleRecap([turn,other]),null);
});

test('reloaded conversations retain partial status and exclude hidden and unrelated rows',()=>{
  const old=visibleRecap([{...turn,answer:{...reply,reportKey:null,recapKey:null}}]);
  assert.equal(old.state,'partial');
  assert.equal(old.blocks[0].value,'자료 일치 4곳');
  assert.deepEqual(old.trace,[]);
  assert.equal(old.reportKey,undefined);
  assert.equal(visibleRecap([]),null);
});

test('chat memory uses only sent messages and visible text from the selected chat',async()=>{
  const q='내가 앞서 어떤 질문을 했지?';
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
  assert.equal(sent[2].history,undefined);
  await respond(mcp,{kind:'alpha',question:q,dialogue:{history:[{user:'원문',system:'X',tool:'Y'}]}});
  assert.deepEqual(sent[3].history,[{user:'원문'}]);
});

test('recall preserves table context, a topic reset excludes older messages, text stays bounded',()=>{
  const recalled={kind:'alpha',question:'방금 물어본 말은?',answer:{model:'base',state:'answered',interaction:'acknowledge'}};
  assert.equal(chatDialogue('그중 상위 3개',[turn,recalled]).reportKey,reportKey);
  assert.equal(chatDialogue('이전 내용 요약',[turn,recalled]).reportKey,recapKey);
  const turns=Array.from({length:9},(_,i)=>({kind:'alpha',question:String(i),answer:{model:'base',state:'answered',
    blocks:[{kind:'text',value:'글'.repeat(5000)}]}}));
  const q='직전 요청을 보여줘';
  const {history}=chatDialogue(q,turns);
  assert.equal(history.length,6);
  assert.equal(history[0].user,'3');
  assert.equal(history.at(-1).assistant.length,1200);
  turns[7].question='새 질문으로 할게';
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
  const final=await respond(mcp,{kind:'alpha',question:'자료를 종합해 줘'},()=>{},p=>events.push(p.nodes.length),null,v=>events.push(v.kind));
  assert.deepEqual(events,[2,'step','phase']);
  assert.equal(final.state,'complete');
});

test('elliptical questions carry only source IDs and a candidate handle, including after clarification',async()=>{
  const summary={kind:'alpha',question:'자료를 읽어 줘',answer:{model:'base',state:'complete',reportKey,
    blocks:[{kind:'table',keys:['cn','excerpt'],rows:[['X3','excerpt1'],['X1','excerpt2']]},
      {kind:'table',step:1,reportKey,keys:['cn','title'],rows:[['X1','title1'],['X2','title2'],['X3','title3']]}]}};
  const q='그러면 누가썼는지 알수있나?';
  const missed={kind:'alpha',question:q,answer:{model:'base',state:'needs_input',route:'clarify'}};
  const dialogue=chatDialogue(q,[summary,missed]);
  const ids={key:reportKey,listed:['X1','X2','X3'],cited:['X3','X1']};
  assert.deepEqual(dialogue.reference,ids);
  assert.equal(dialogue.reportKey,undefined);
  assert.doesNotMatch(JSON.stringify(dialogue),/excerpt1|title1/);
  assert.equal(chatDialogue('새 질문으로 할게',[summary]).reference,undefined);
  assert.equal(chatDialogue(q,[summary,{kind:'alpha',question:'다른 주제',answer:{state:'answered',model:'base'}}]).reference,undefined);
  assert.equal(chatDialogue(q,[summary],{reportKey,selected:true}).reference,undefined);
  const sent=[];
  const mcp={call:async(name,args)=>{sent.push(args);return {model:'base',sourceMode:'local'};}};
  await respond(mcp,{kind:'alpha',question:q,dialogue});
  assert.equal(sent[0].context,'');
  assert.deepEqual(sent[0].reference,ids);
  await respond(mcp,{kind:'alpha',question:q,dialogue:{reference:{listed:['x',null],cited:['x;'],key:'bad'}}});
  assert.equal(sent[1].reference,undefined);
});
