// Conversation controls operate only on a concrete pending or already executed read in this chat.
import rules from '../remote/dialogue_rules.json' with {type:'json'};
const resetTopic=new RegExp(rules.reset,'iu'),reference=new RegExp(rules.reference,'iu');
const summaryReference=new RegExp(rules.summary,'iu');
// Recaps are scoped to one completed turn. A subject or a new filter requires a fresh plan.
const recapOnly=/^(?:(?:그럼|그러면|그리고)\s*)?(?:이전|직전|앞선|방금|아까|앞서|위|그|이)\s*(?:의|에|한|나온|작성한|조회한|보여준|받은|말한)?\s*(?:대화|답변|내용|결과|분석|자료|보고서|조회)(?:\s*(?:내용|결과|전체))?\s*(?:을|를|만|좀)?\s*(?:다시|좀|간단히|핵심만|짧게)?\s*(?:요약|정리|간추려)(?:\s*(?:해|해서|해줄래|해줘요?|해\s*주세요|부탁해요?|줘))?[.!?。！？\s]*$/u;
export const isRecap=q=>recapOnly.test(String(q??'').normalize('NFKC').trim());

// Pre-upgrade replies and expired sessions lack server handles. Only quote the
// last visible result in the active chat. Never submit this text as query evidence.
export function visibleRecap(turns){
  const prior=turns.findLast(t=>!t.pending&&t.answer?.interaction!=='acknowledge'&&
    !(isRecap(t.question)&&!t.answer?.blocks?.length));
  const a=prior?.answer;
  if(!a||prior.error||a.models||a.model&&a.model!=='base')return null;
  const content=(a.blocks||[]).filter(b=>b.kind==='text'&&!b.fold&&b.value&&b.title!=='대조 기준');
  const tables=(a.blocks||[]).filter(b=>b.kind==='table'&&b.rows?.length&&!b.citations);
  const digest=content.length?content.slice(0,3).map(b=>b.recap||b.value.split('\n\n')[0]):
    tables.map(b=>b.title).filter(Boolean);
  if(!digest.length)return null;
  const facts=digest.join('\n');
  const blocks=[{kind:'text',title:'저장된 답변에서 확인한 내용',value:facts.length>1200?facts.slice(0,1200)+'…':facts}];
  const refs=a.blocks.find(b=>b.citations);
  if(refs)blocks.push(refs);
  return {model:'base',heading:'직전 답변 발췌',mode:'저장 근거 만료 또는 이전 기록 · 35B 호출 없음',
    state:a.state==='complete'?'complete':'partial',note:a.note||'',blocks,
    interaction:'continue',responseMode:'recap',trace:[]};
}
// Bare operations can reuse a result. A new topic or subject must never match this rule.
const operationOnly=/^(?:다시|전체|전체기준으로|검색결과전체|표시된|화면에표시된|목록|결과|연도별|년도별|월별|매체별|언론사별|피인용|횟수|건수|편수|개수|평균|표준편차|중앙값|합계|통계|집계|증감률|증감|전년대비|전월대비|비교|많은|높은|가장|적은|낮은|상위|하위|순위|연도|몇건|몇편|\d{1,3}(?:개|건|편|위)|알려|보여|계산|구해|해|주세요|줘|만|기준|하고|으로|로|와|및|과|랑|을|를|은|는|의|도|수|야|요)+$/u;
const analysisOnly=q=>{
  const s=compact(q).replace(/^(화면에표시된|표시된|반환된|검색결과전체)(?:논문|기사|뉴스|특허)/u,'$1');
  return s.length<70&&/인용|집계|평균|통계|표준편차|중앙값|합계|건수|편수|몇건|몇편|증감|연도별|년도별|월별|언론사별|상위|하위/u.test(s)&&operationOnly.test(s);
};
export function refersBack(question){
  const q=String(question??'').normalize('NFKC').trim();
  const table=/^(?:앞에서|앞서|방금|직전에?|위에서|이전에?)\s*(?:본|조회한|받은|확인한|보여준)?\s*(?:표|결과|자료)/u;
  return !resetTopic.test(q)&&(isRecap(q)||reference.test(q)||table.test(q));
}
const comparisons=new Set(['compare_paper_affiliations','rank_sector_patents','rank_registered_sector_patents','compare_sector_papers','list_sector_companies']);
const yearFilters=new Set(['compare_paper_affiliations','compare_sector_papers','rank_sector_patents','rank_registered_sector_patents','aggregate_company_patents','get_company_patent_filings','aggregate_snapshot_patents','search_papers','search_patent_topics']);
const dateFilters=new Set(['search_company_patents','search_registered_company_patents','search_portal_news']);
const compact=s=>String(s??'').normalize('NFKC').toLowerCase().replace(/[\s.,!?~。！？]+$/g,'').replace(/\s+/g,'');
const yes=/^(?:네+|넵+|넹+|예+|응+|웅+|ㅇㅇ|좋아(?:요)?|맞(?:아|아요|습니다)|그래(?:요)?|그렇게(?:해줘|해주세요)|그대로(?:비교|조회|진행)(?:해줘|해주세요)?|그기준으로|확인|yes|ok)$/u;
const no=/^(?:아니|아니요|아니오|아냐|취소(?:해줘)?|됐어|no)$/u;
const scope=(kind,args)=>typeof kind==='string'&&args&&typeof args==='object'&&!Array.isArray(args)?{kind,args}:null;
const documentKind={search_portal_news:'news',get_portal_news:'news',search_papers:'paper',get_paper:'paper',
  search_ipc_field_papers:'paper',search_company_patents:'patent',search_registered_company_patents:'patent',search_patent_topics:'patent',
  get_company_patent_evidence:'patent',get_patent:'patent'};
const summaryKind={뉴스:'news',기사:'news',논문:'paper',특허:'patent'};
export const isDocumentTool=kind=>Object.hasOwn(documentKind,kind);

// Restore a previously displayed, but non-actionable proposal only from that turn and the live registered sectors.
export function restoreSectorOffer(turn,sectors){
  const a=turn.answer,f=a?.interpretation,t=f?.target;
  if(turn.pending||a?.state!=='needs_input'||a.proposal||a.sectorForm||a.trace?.length||t?.kind!=='industry'||
     !Array.isArray(f.work)||!f.work.some(w=>w.tool==='compare_paper_affiliations')||
     !f.work.every(w=>['list_sector_companies','compare_paper_affiliations','search_company','clarify'].includes(w.tool))||
     !['max','min','compare'].includes(f.operation)||!Array.isArray(f.extra)||f.extra.length||
     !Array.isArray(t.names)||!t.names.length||!t.names.every(n=>sectors.includes(n))||!Array.isArray(f.years))return false;
  const args={sectors:[...new Set(t.names)],order:f.operation};
  if(f.years.length){
    const [start,end]=f.years;
    if(f.years.length!==2||!f.years.every(y=>Number.isInteger(y)&&String(turn.question).includes(String(y)))||start>end)return false;
    args.year_from=start;args.year_to=end;
  }else if(/(?:19|20)\d{2}|올해|작년|최근|지난|분기|상반기|하반기/u.test(turn.question))return false;
  a.sectorForm={kind:'compare_sector_papers',args};
  a.proposal=a.sectorForm;
  a.restoredScopeNote='앞서 해석한 업종 후보는 '+args.sectors.join(' · ')+'입니다. 이 업종의 수록 기업을 찾아 논문 수를 비교할까요?';
  return true;
}

const directReference=/(?:그|위|앞선|직전|아까|방금)\s*(?:(?:말한|준|해준)\s*)?(?:설명|답변|내용|차이)|(?:더|다시)\s*(?:짧게|쉽게|자세히|간단히)|(?:한|두)\s*문장으로\s*(?:줄여|바꿔|다시)/;

export function dialogueState(turns,model='lora'){
  let pending=null,last=null,refs='',documents=[],directAnswer='',reportKey,recapKey;
  for(const t of turns){
    if(t.kind==='alpha'&&model==='base'&&t.answer?.model!=='base'){
      if(!t.pending){pending=null;last=null;refs='';documents=[];directAnswer='';
        recapKey=undefined;reportKey=t.error&&t.usedResult?t.usedResult:undefined;}
      continue;
    }
    const a=t.kind==='compare_models'?
      (t.answer?.models?.find(v=>v.model===model)??t.modelRuns?.[model])?.answer:t.answer;
    if(t.pending||a?.interaction==='acknowledge')continue;
    const keep=(t.usedResult||refersBack(t.question)||analysisOnly(t.question))&&
      (t.error||['partial','needs_input','busy','runtime_error','interpretation_error'].includes(a?.state));
    // A recap handle can only retrieve text. Keep the table handle for further computations.
    reportKey=a?.reportKey||(keep?(t.usedResult===recapKey?reportKey:t.usedResult||reportKey):undefined);
    recapKey=a?.recapKey||(keep?recapKey:undefined);
    directAnswer=a?.answerRoute==='direct'?String(a.blocks?.[0]?.value||'').slice(0,3000):'';
    if(a?.documentSources?.length)documents=a.documentSources;
    else if(!summaryReference.test(String(t.question??'').trim()))documents=[];
    if(a?.proposal&&comparisons.has(a.proposal.kind)){pending=scope(a.proposal.kind,a.proposal.args);last=null;refs='';continue;}
    const reads=(a?.trace??[]).filter(s=>s.tool&&s.args&&!s.error);
    if(reads.length&&['complete','insufficient_evidence'].includes(a.state)){
      const s=reads.at(-1);
      last=a.continuation?.kind==='compare_sector_papers'?scope(a.continuation.kind,a.continuation.args):scope(s.tool,s.args);
      refs=String(a.evidence||'').slice(0,950);pending=null;continue;
    }
    if(a?.interaction==='cancel'){pending=null;last=null;refs='';continue;}
    if(a?.interaction==='continue'&&['partial','busy','runtime_error','interpretation_error'].includes(a.state))continue;
    // Backward compatibility: a previously misinterpreted affirmative does not consume the proposal.
    if(pending&&yes.test(compact(t.question))&&(t.error||['needs_input','busy','runtime_error','interpretation_error'].includes(a?.state)))continue;
    if((t.error||['busy','runtime_error','interpretation_error'].includes(a?.state))&&(refersBack(t.question)||followup(t.question,{pending,last,refs})?.run))continue;
    pending=null;last=null;refs='';
  }
  return {pending,last,refs,...(reportKey?{reportKey}:{}),...(recapKey?{recapKey}:{}),...(documents.length?{documents}:{}),...(directAnswer?{directAnswer}:{})};
}

// A data reference selects exactly one verified action. Chat text never becomes query evidence.
export function dialogueForQuestion(question, state){
  const memory=validState(state);
  if(resetTopic.test(String(question)))return validState();
  if(!memory.selected&&isRecap(question)&&memory.recapKey)return validState({reportKey:memory.recapKey});
  if(memory.reportKey&&(memory.selected||analysisOnly(question)))return memory;
  if(memory.directAnswer&&directReference.test(String(question)))return validState({directAnswer:memory.directAnswer});
  const reference=summaryReference.exec(String(question??'').normalize('NFKC').trim());
  if(reference){
    const kind=summaryKind[reference[1]];
    if(memory.reportKey&&!memory.documents?.length)return validState({reportKey:memory.reportKey});
    return validState({documents:memory.documents?.filter(action=>!kind||documentKind[action.kind]===kind)});
  }
  if(!followup(question,memory)&&!refersBack(question))return validState();
  if(memory.pending)return {pending:memory.pending,last:null,refs:''};
  return memory;
}

// The browser and the bridge share the same allowlist and wire budget. Keep complete
// user messages, newest first when budgeting, and never skip a long intervening turn.
export function recentHistory(question, input){
  if(resetTopic.test(String(question))||!Array.isArray(input))return [];
  const recent=[],encoder=new TextEncoder();
  let remaining=24000;
  for(const item of input.slice(-6).reverse()){
    if(typeof item?.user!=='string'||!item.user.trim()||item.user.length>4000)break;
    const turn={user:item.user};
    if(typeof item.assistant==='string'&&item.assistant.trim()){
      const chars=Array.from(item.assistant);
      turn.assistant=chars.length>1200?chars.slice(0,1199).join('')+'…':item.assistant;
      if(item.clarification==='yes')turn.clarification='yes';
    }
    if(item.refined==='yes')turn.refined='yes';
    remaining-=encoder.encode(JSON.stringify(turn)).length+1;
    if(remaining<0)break;
    recent.unshift(turn);
    if(resetTopic.test(item.user))break;
  }
  return recent;
}

// A possible referent is not an instruction to query it. Send handles/IDs only;
// the server must recover the factual fields from its verified result or SQLite.
export function validReference(question,ref){
  if(!ref||resetTopic.test(String(question)))return;
  const key=validState({reportKey:ref.key}).reportKey;
  const ids=items=>Array.isArray(items)&&items.length>0&&items.length<=100&&
    items.every(v=>typeof v==='string'&&/^[a-zA-Z0-9._-]{1,64}$/.test(v))?items:undefined;
  const listed=ids(ref.listed),cited=ids(ref.cited);
  if(!key&&!listed&&!cited)return;
  return {...(key?{key}:{}),...(listed?{listed}:{}),...(cited?{cited}:{})};
}

function lastReference(question,turns){
  for(const t of turns.slice(-6).reverse()){
    const a=t.answer;
    if(t.pending)continue;
    if(resetTopic.test(t.question)&&!a?.reportKey)return;
    if(a?.interaction==='acknowledge'||a?.route==='clarify')continue;
    if(!a||a.models||a.model&&a.model!=='base')return;
    const papers=(a.blocks||[]).filter(b=>b.kind==='table'&&b.keys?.includes('cn')&&b.rows?.length);
    const ids=b=>b?.rows.map(row=>row[b.keys.indexOf('cn')]);
    const cited=ids(papers.find(b=>b.keys.includes('excerpt')&&!b.step));
    const listed=ids(papers.findLast(b=>b.step&&b.reportKey===a.reportKey));
    return validReference(question,{key:a.reportKey,cited,listed});
  }
}

export function chatDialogue(question,turns,state=dialogueState(turns,'base')){
  const {reportKey,selected}=dialogueForQuestion(question,state);
  const messages=[];
  for(let i=turns.length-1;i>=0&&messages.length<6;i--){
    const t=turns[i];
    if(t.pending||!['alpha','compare_models'].includes(t.kind))continue;
    const a=t.kind==='compare_models'?t.answer?.models?.find(m=>m.model==='base')?.answer:t.answer;
    const entry={user:t.question};
    if(!t.error&&a?.model==='base'){
      if(a.timing?.refined)entry.refined='yes';
      if(a.state==='answered'||a.state==='complete'){
        const lines=a.blocks?.filter(b=>b.kind==='text'&&!b.fold&&!b.citations&&typeof b.value==='string');
        entry.assistant=lines?.map(b=>b.value).join('\n');
      }else if(a.state==='needs_input'&&(a.route==='clarify'||(!a.route&&a.mode==='35B 조건 확인'))){
        entry.assistant=a.note;
        entry.clarification='yes';
      }
    }
    messages.unshift(entry);
  }
  const history=recentHistory(question,messages);
  const reference=!selected&&lastReference(question,turns);
  return {...(reportKey?{reportKey}:{}),...(selected?{selected:true}:{}),...(history.length?{history}:{}),
    ...(reference?{reference}:{})};
}

export function validState(input){
  const clean=action=>{
    if(!action||typeof action.kind!=='string'||!/^\w{1,64}$/.test(action.kind)||!action.args||typeof action.args!=='object'||Array.isArray(action.args))return null;
    if(JSON.stringify(action.args).length>1800)return null;
    return {kind:action.kind,args:action.args};
  };
  const pending=clean(input?.pending);
  const documents=[];
  const sources=Array.isArray(input?.documents)?input.documents.slice(0,8):[];
  for(const source of sources){
    const action=clean(source);
    if(action&&isDocumentTool(action.kind)&&JSON.stringify([...documents,action]).length<=3500)documents.push(action);
  }
  const directAnswer=typeof input?.directAnswer==='string'?input.directAnswer.slice(0,3000):'';
  return {pending:pending&&comparisons.has(pending.kind)?pending:null,last:clean(input?.last),refs:String(input?.refs??'').slice(0,950),
    ...(typeof input?.recapKey==='string'&&/^[\w-]{32}$/.test(input.recapKey)?{recapKey:input.recapKey}:{}),
    ...(typeof input?.reportKey==='string'&&/^[\w-]{32}$/.test(input.reportKey)?{reportKey:input.reportKey,...(input.selected===true?{selected:true}:{})}:{}),
    ...(documents.length?{documents}:{}),...(directAnswer?{directAnswer}:{})};
}

export function followup(question,memory){
  const {pending,last}=validState(memory);
  const raw=compact(question);
  if(yes.test(raw)){
    if(pending)return {run:pending};
    if(last)return {acknowledge:true,note:'앞선 조회 결과와 조건을 이어서 사용할 수 있습니다.'};
    return {note:'조회할 내용을 입력해 주세요.'};
  }
  if(no.test(raw)&&pending)return {cancel:true,note:'제안한 조회를 취소했습니다. 원하는 대상이나 조건을 입력해 주세요.'};
  const prior=pending||last;
  if(!prior)return null;
  let q=raw.replace(/^(?:네|넵|응|예)[,，]/u,'');
  q=q.replace(/^(?:(?:그럼|그러면|그중에서|그중|앞선조건에서|같은조건으로|이번에는|이번엔)[,，]?)+/u,'');
  const args={...prior.args};let changed=false;
  if(yearFilters.has(prior.kind)||dateFilters.has(prior.kind)){
    const year=q.match(/^(?:((?:19|20)\d{2})(?:년도?)?(?:[~〜～–—-]|부터)((?:19|20)\d{2})(?:년도?)?(?:까지)?|((?:19|20)\d{2})(?:년도?)?)/u);
    if(year){
      const start=Number(year[1]||year[3]),end=Number(year[2]||year[3]);
      if(dateFilters.has(prior.kind)){
        args.date_from=`${start}-01-01`;
        args.date_to_exclusive=`${end+1}-01-01`;
      }else{
        args.year_from=start;
        args.year_to=end;
      }
      changed=true;q=q.slice(year[0].length);
    }
  }
  if(['compare_paper_affiliations','compare_sector_papers'].includes(prior.kind)){
    const sort=q.match(/^(?:에는|에서|만|은|는)?(?:논문(?:수|편수)?(?:가|이)?)?(최다|최소|(?:가장|제일|더)(?:많은|적은))/u);
    if(sort){args.order=['최소','가장적은','제일적은','더적은'].includes(sort[1])?'min':'max';changed=true;q=q.slice(sort[0].length);}
  }
  // Full-string validation keeps a new organization, topic or extra filter on the semantic route.
  if(!changed||!(/^(?:(?:년도|기간|만|도|으로|로|은|는|에서|에는|회사|기업|기관|곳|누구|어디|다시|비교|조회|알려|보여|해|봐|줘|주세요|인가요|인가|야|요))*$/u.test(q)))return null;
  return {run:{kind:prior.kind,args}};
}
