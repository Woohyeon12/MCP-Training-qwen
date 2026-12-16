import {catalog} from './live.mjs';
import {dialogueForQuestion,recentHistory,validReference} from '../web/dialogue.mjs';

async function answer(mcp,question,dialogue,model,progress,onPlan,compareTerm,onUpdate){
  const memory=dialogueForQuestion(question,dialogue);
  const history=recentHistory(question,dialogue?.history);
  const reference=!memory.selected&&validReference(question,dialogue?.reference);
  if(compareTerm!==undefined&&(!memory.selected||typeof compareTerm!=='string'||!compareTerm.trim()||compareTerm.length>100))
    throw Error('원본 결과와 비교할 검색어를 확인하세요.');
  progress('35B가 질문에 필요한 조회와 계산을 계획하고 있습니다.');
  const result=await mcp.call('ask_ktl_alpha',{question,model,context:memory.reportKey||'',
    ...(history.length?{history}:{}),...(reference?{reference}:{}),...(compareTerm?{compare_term:compareTerm}:{})},onPlan,onUpdate);
  if(result.sourceMode!=='local'||result.model!==model)throw Error('실행 모델 또는 자료 출처를 확인할 수 없습니다.');
  return result;
}

export async function respond(mcp,req,progress=()=>{},onPlan,onModel,onUpdate){
  if(!['alpha','compare_models'].includes(req.kind)){
    const tool=catalog(await mcp.connect()).find(t=>t.id===req.kind);
    if(!tool)throw Error('PC 로컬 도구 목록에서 선택해 주세요.');
    const args=req.args??{};
    if(typeof args!=='object'||Array.isArray(args)||Object.keys(args).some(k=>!tool.fields.some(f=>f.key===k)))
      throw Error('도구의 입력 항목을 확인하세요.');
    progress('PC에서 자료를 읽고 계산합니다.');
    const result=await mcp.call(tool.id,args,onPlan,onUpdate);
    if(result.sourceMode!=='local')throw Error('PC 로컬 응답을 확인할 수 없습니다.');
    return result;
  }
  const question=String(req.question||'').trim();
  if(!question||question.length>4000)throw Error('질문은 1~4,000자로 입력해 주세요.');
  if(req.kind==='alpha')return answer(mcp,question,req.dialogue,'base',progress,onPlan,req.compareTerm,onUpdate);

  // GPU 1 is shared. Each model keeps only its own verified report key.
  const models=[];
  for(const model of ['base','lora']){
    const started=performance.now();
    onModel?.({model,state:'running'});
    let value;
    try{
      value=await answer(mcp,question,req.dialogues?.[model],model,
        text=>onModel?.({model,state:'running',text}),plan=>onPlan?.(plan,model));
    }catch(error){
      value={state:'runtime_error',heading:'모델 실행 오류',note:error.message,blocks:[],trace:[]};
    }
    const result={model,state:'done',elapsedMs:Math.round(performance.now()-started),answer:value};
    models.push(result);
    onModel?.(result);
  }
  return {revision:5,kind:'compare_models',models};
}
