import {articleItems,previewTable,publicLink} from './presentation.mjs';
import {exportTools} from './export.mjs';
import {chatDialogue,dialogueState,dialogueForQuestion,isRecap,visibleRecap} from './dialogue.mjs';
const storage='ktl.chats.local';
const $=id=>document.getElementById(id);
function el(tag,cls,value){const n=document.createElement(tag);if(cls)n.className=cls;if(value!==undefined)n.textContent=value;return n;}
function button(label,cls,fn){const n=el('button',cls,label);n.type='button';n.addEventListener('click',fn);return n;}
const makeChat=()=>({id:crypto.randomUUID(),title:'새 대화',turns:[]});
const comparisonModels=[['base','기본 35B'],['lora','LoRA 35B']];
const askModels=question=>ask({kind:'alpha',question},question);
let chats,active;
try {const stored=JSON.parse(sessionStorage.getItem(storage)||'null');chats=stored?.chats;active=stored?.active;}catch{}
if(!Array.isArray(chats)||!chats.length){chats=[makeChat()];active=chats[0].id;}
if(!chats.some(s=>s.id===active))active=chats[0].id;
for(const c of chats)for(const t of c.turns)if(t.pending){t.pending=false;t.error='화면을 다시 열었습니다. 조회 결과를 다시 확인해 주세요.';}
let specs=[],coverage=null,online=false,modelState='unknown',busy=false,checking=null;
const current=()=>chats.find(c=>c.id===active);
const selectedTables=new Map();
const savedKey='ktl.saved.conditions';
function savedConditions(){
  try{
    const items=JSON.parse(localStorage.getItem(savedKey)||'[]');
    return Array.isArray(items)?items.filter(x=>typeof x?.question==='string'&&Array.isArray(x.plan)):[];
  }catch{return [];}
}
function showSelection(){
  const box=$('resultFocus'),source=selectedTables.get(active);
  box.replaceChildren();box.hidden=!source;
  if(!source)return;
  const cancel=button('×','clear-result',()=>{selectedTables.delete(active);showSelection();$('question').focus();});
  cancel.setAttribute('aria-label','표 선택 해제');
  box.append(el('span','',source.title),cancel);
}
function selectTable(table){
  if(busy)return;
  selectedTables.set(active,{reportKey:table.reportKey,title:'추가 분석 · '+table.title});
  showSelection();
  $('question').focus();
}
function compareTable(table){
  if(busy)return;
  const panel=dialog('연도별 건수 비교','비교 대상 추가'),form=el('form','field'),input=el('input');
  input.required=true;input.maxLength=100;input.placeholder='비교할 검색어';
  input.setAttribute('aria-label','비교할 검색어');
  form.append(el('p','form-help',table.title+' · 같은 조건의 두 검색어를 연도별 전체 건수로 비교합니다.'),input,el('button','solid','비교하기'));
  form.onsubmit=e=>{
    e.preventDefault();const compareTerm=input.value.trim();
    if(busy||!compareTerm)return;
    $('panel').close();selectTable(table);
    const question='같은 조건으로 ‘'+compareTerm+'’도 추가해 연도별 건수를 비교해 줘.';
    ask({kind:'alpha',question,compareTerm},question);
  };
  panel.append(form);input.focus();
}
function saveConditions(turn,b){
  const {question,answer:{plan}}=turn;
  const old=savedConditions().filter(x=>JSON.stringify(x.plan)!==JSON.stringify(plan));
  try{localStorage.setItem(savedKey,JSON.stringify([{question,plan},...old]));b.textContent='저장 완료';}
  catch{b.textContent='저장 공간 확인 필요';}
}
function showConditions(){
  closeSide();
  const area=dialog('PC 로컬','저장한 조회 조건'),items=savedConditions();
  area.append(el('p','form-help',items.length?'저장한 조건으로 현재 PC 자료를 다시 조회합니다.':'결과 아래에서 조회 조건을 저장할 수 있습니다.'));
  for(const [i,item] of items.entries()){
    const line=el('div','saved-query');
    line.append(el('p','',item.question),button('다시 조회','quiet',()=>{
      if(busy)return;
      $('panel').close();
      ask({kind:'analyze_records',args:{plan_json:JSON.stringify({steps:item.plan})}},item.question);
    }),button('삭제','quiet',()=>{
      localStorage.setItem(savedKey,JSON.stringify(items.filter((_,index)=>index!==i)));showConditions();
    }));
    area.append(line);
  }
}
$('savedQueries').onclick=showConditions;
function save(){try{sessionStorage.setItem(storage,JSON.stringify({chats,active}));}catch{}}
function closeSide(){document.querySelector('.shell').classList.remove('open');$('scrim').hidden=true;}
function history(){
  const box=$('history');box.replaceChildren();const used=chats.filter(x=>x.turns.length);
  if(!used.length)box.append(el('p','empty-history','첫 질문을 보내면 여기에 표시됩니다.'));
  for(const chat of used){
    const b=button(chat.title,'history-item'+(active===chat.id?' active':''),()=>{active=chat.id;closeSide();render();save();});
    b.title=chat.title;box.append(b);
  }
}
function scrollBottom(){requestAnimationFrame(()=>{$('scroll').scrollTop=$('scroll').scrollHeight;});}
function followsLatest(){
  const pane=$('scroll');
  return pane.scrollHeight-pane.clientHeight-pane.scrollTop<90;
}
function newChat(){if(current().turns.length){const c=makeChat();chats.unshift(c);chats=chats.slice(0,18);active=c.id;}
  $('question').value='';closeSide();render();save();$('question').focus();}
$('newChat').onclick=newChat;
$('mobileMenu').onclick=()=>{document.querySelector('.shell').classList.add('open');$('scrim').hidden=false;};
$('scrim').onclick=$('closeSide').onclick=closeSide;
const quick=[
  {id:'company_analysis',name:'기업 지표 비교',detail:'재무·기술과 특허·뉴스·논문 연결',icon:'▦'},
  {id:'search_similar',name:'유사도 검색',detail:'기업 · 특허 · 논문 · 뉴스',icon:'⌕'},
  {id:'company_filings',name:'기업별 특허 추이',detail:'출원 수와 전년 대비 증감',icon:'▥'},
  {id:'news_series',name:'뉴스 추이',detail:'제목 키워드별 월간·연간 건수',icon:'▤'}
];
for(const q of quick){
  const card=$('cardTemplate').content.firstElementChild.cloneNode(true);card.querySelector('.card-icon').textContent=q.icon;
  card.querySelector('strong').textContent=q.name;card.querySelector('small').textContent=q.detail;
  card.onclick=()=>openForm(q.id,true);$('cards').append(card);
}
function dialog(kicker,title){$('panel').scrollTop=0;$('panelKicker').textContent=kicker;$('panelTitle').textContent=title;$('panelBody').replaceChildren();
  if(!$('panel').open)$('panel').showModal();return $('panelBody');}
$('closePanel').onclick=()=>$('panel').close();
$('panel').addEventListener('click',e=>{if(e.target===$('panel')){const r=$('panel').getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)$('panel').close();}});
async function ensureCatalog(){
  if(specs.length&&online)return true;
  const area=dialog('KTL MCP','연결 확인');area.append(el('p','form-help','KTL 서버의 도구 목록을 확인하고 있습니다.'));
  await refresh();
  if(!online){const msg=dialog('KTL MCP','연결 확인 필요');msg.append(el('p','error-text',lastFailure||'서버에 연결할 수 없습니다.'),button('다시 연결','quiet',openTools));return false;}
  return true;
}
async function openTools(){
  if(!await ensureCatalog())return;
  const area=dialog('PC 로컬 자료 · '+specs.length+'개','조회 도구');
  const search=el('input','tool-search'),list=el('div','tool-list');
  search.type='search';search.placeholder='도구 이름이나 분야 검색';search.setAttribute('aria-label',search.placeholder);
  const header=el('div','tool-filter');header.append(search);area.append(header,list);
  const norm=s=>s.replace(/\s/g,'').toLowerCase();
  function draw(){
    list.replaceChildren();
    for(const q of specs){
      if(!norm([q.name,q.domain,q.description,q.id].join(' ')).includes(norm(search.value)))continue;
      const b=button('','tool-row',()=>openForm(q.id,false)),info=el('div');
      info.append(el('b','',q.name),el('small','',q.description));
      b.append(el('span','domain',q.domain),info);list.append(b);
    }
    if(!list.children.length)list.append(el('p','form-help','일치하는 도구가 없습니다.'));
  }
  search.oninput=draw;draw();search.focus();
}
$('toolbox').onclick=openTools;
async function openForm(id,example,initial={}){
  if(!await ensureCatalog())return;
  const q=specs.find(v=>v.id===id);if(!q)return;
  const area=dialog('도구 직접 조회 · '+q.domain,q.name),form=el('form'),fields=el('div','fields');
  area.append(el('p','form-help',q.description),form);form.append(fields);
  for(const f of q.fields){
    const row=el('label','field',f.label);
    if(f.type==='choice'){
      const select=el('select');select.name=f.key;
      for(const value of f.choices){const opt=el('option','',({max:'최다',min:'최소',compare:'건수 비교',all:q.domain==='논문'?'제목·키워드·저자 소속·초록':f.key==='field'?'제목 또는 본문':'모두 포함',topic:'제목·키워드',text:'제목·키워드·초록',keyword:'키워드',affiliation:'저자 소속',any:'하나 이상 포함',content:'본문',true:'예',false:'아니요',
        level:'수준·금액·수량',change:'증감률(%)',rate:'비율(%)',point:'변화폭(%p)',
        mentions:'전체 언급 횟수',documents:'고유 특허 수',title_abstract:'제목과 초록',title:'제목',abstract:'초록',
        auto:'질문에서 범위 확인',year:'연간',month:'월간',paper:'논문',patent:'특허',news:'뉴스',company:'기업',group:'공시 기업집단'})[value]||value);opt.value=value;select.append(opt);}
      select.value=initial[f.key]??f.value;row.append(select);fields.append(row);continue;
    }
    const multiline=['organizations','terms'].includes(f.type);
    const input=el(multiline?'textarea':'input');input.name=f.key;input.required=f.required;
    if(multiline)input.rows=3;else input.type=f.type;
    const range=coverage?.ranges?.[q.domain==='뉴스'?'news':q.domain==='논문'?'papers':'filings'];
    const last=(['company_analysis','company_finance'].includes(q.id)&&coverage?.business?.default_year)
      ||Number(String(range?.[1]??'').slice(0,4));
    const initialValue=initial[f.key]??(f.key.startsWith('year_')&&last&&f.value!==''?Math.min(f.value,last):f.value!==''?f.value:(example?(f.example??''):''));
    input.value=multiline&&Array.isArray(initialValue)?initialValue.join('\n'):String(initialValue);
    if(f.example)input.placeholder='예: '+f.example;
    if(f.type==='number')input.step='1';
    row.append(input);fields.append(row);
  }
  if(id==='company_analysis'&&coverage?.business){
    const meta=coverage.business,focus=form.elements.namedItem('focus');
    const hint=el('p','form-help','기술정보 수록 연도 '+meta.tech_years.join('·')+'년 · 매출 자료가 가장 많은 해 '+meta.default_year+'년');
    form.append(hint);
    let auto=true;
    for(const name of ['year_from','year_to'])form.elements.namedItem(name).oninput=()=>{auto=false;};
    focus.onchange=()=>{if(auto)for(const name of ['year_from','year_to'])form.elements.namedItem(name).value=focus.value==='기술'?meta.tech_years.at(-1):meta.default_year;};
  }
  const actions=el('div','form-actions');actions.append(button('도구 목록','quiet',openTools));const ok=el('button','solid','조회하기');ok.type='submit';ok.disabled=busy;actions.append(ok);form.append(actions);
  form.onsubmit=e=>{e.preventDefault();if(busy)return;const args={};const summary=[];
    for(const f of q.fields){const field=form.elements.namedItem(f.key);
      const val=['organizations','terms'].includes(f.type)?field.value.split(/\r?\n/).map(x=>x.trim()).filter(Boolean):field.value.trim();
      if(val.length){args[f.key]=f.type==='number'?Number(val):val;summary.push(f.label+' '+(Array.isArray(val)?val.join(' · '):val));}}
    $('panel').close();ask({kind:id,args},q.name+' · '+summary.join(', '));};
}
let lastFailure='';
async function refresh(){
  if(checking)return checking;
  checking=(async()=>{
    let gpuLabel='GPU';
    try{
      const resp=await fetch('/api/status',{cache:'no-store'});const result=await resp.json();
      if(!resp.ok||!result.ok)throw Error(result.error||'KTL 연결 실패');
      online=true;specs=result.catalog;coverage=result.coverage;modelState=result.model_state;lastFailure='';
      if(Number.isInteger(result.model_worker?.gpu))gpuLabel='GPU '+result.model_worker.gpu;

    }catch(e){online=false;modelState='unknown';lastFailure=e.message;}
    $('connection').querySelector('span').textContent=online?'KTL 연결됨':'연결 확인 필요';
    $('connection').querySelector('i').className='lamp '+(online?'ok':'off');$('sideLamp').className='lamp '+(online?'ok':'off');
    $('sourceLabel').textContent=online?'SSH 연결 · 읽기 전용':'SSH 연결 대기';
    const totals=coverage?.counts;
    const fmt=n=>n.toLocaleString('ko-KR');
    $('scopeLabel').textContent=online&&totals
      ? 'PC 로컬 · 기업 '+fmt(totals.company_info??totals.companies)+'종목 · 특허 문서 '+fmt(totals.patents)+'건 · 뉴스 '+fmt(totals.news)+'건 · 논문 '+fmt(totals.papers)+'편'
      : 'PC 로컬 자료 연결 대기';
    const modelLabels={ready:gpuLabel+' · 기본 35B 상주',busy:gpuLabel+' · 35B 응답 중',loading:gpuLabel+' · 35B 적재 중',waiting_gpu:gpuLabel+' 사용 대기',offline:'35B 서비스 연결 대기'};
    $('modelStatus').textContent=online?(modelLabels[modelState]||'모델 상태 확인 필요'):'서버 연결 대기';
  })().finally(()=>{checking=null;});return checking;
}
$('connection').onclick=async()=>{await refresh();const d=dialog('연결 정보','KTL 서버');
  if(online){
    const {ranges,counts}=coverage;
    d.append(el('p','form-help','PC에 저장한 자료만 읽습니다. KTL은 모델과 도구 실행을 담당합니다. 운영 DB 연결은 사용하지 않습니다.'));
    const rows=[
      ['등록 기업',counts.companies.toLocaleString()+'곳'],
      ['고유 출원번호',counts.union.toLocaleString()+'건 · '+ranges.filings.join('~')+'년'],
      ['특허 문서',counts.patents.toLocaleString()+'건 · '+ranges.patents.join(' ~ ')],
      ['뉴스',counts.news.toLocaleString()+'건 · '+ranges.news.join(' ~ ')],
      ['논문',counts.papers.toLocaleString()+'편 · 초록 '+counts.paper_abstracts.toLocaleString()+'편 · '+ranges.papers.join('~')+'년']
    ];
    if(coverage.business){
      const b=coverage.business;
      rows.push(['기업 기본정보',counts.company_info.toLocaleString()+'종목 · 기존 명부 대조 '+b.matched.toLocaleString()+'곳'],
        ['규모명 확인',b.sizes.toLocaleString()+'곳 · 사내 명부 대조'],
        ['재무 원자료',counts.company_finance.toLocaleString()+'행 · 기준연도 형식 오류 '+b.bad_year.toLocaleString()+'행 포함'],
        ['기술정보',counts.company_tech_info.toLocaleString()+'행 · '+b.tech_years.join(', ')+'년'],
        ['기업 자료 추출일',b.asof.slice(0,10)]);
    }
    if(coverage.business_error)d.append(el('p','error-text',coverage.business_error));
    addBlock(d,{kind:'table',title:'시험 자료 범위',columns:['구분','수록 자료'],rows});
    const check=coverage.verification;
    if(check){
      const quality=[['특허 초록','patents'],['뉴스 본문','news'],['논문 초록','papers']].map(([label,key])=>
        [label,check[key].text_records.toLocaleString(),check[key].distinct_texts.toLocaleString()]);
      addBlock(d,{kind:'table',title:'50자 이상 텍스트 확인',columns:['구분','문서 수','중복 제거 후'],rows:quality});
    }
    d.append(el('p','form-help','출원 집계에는 문서가 없는 출원번호도 포함합니다. 검색과 요약은 PC에 수록된 표본에 한정하며 긴 초록과 기사 본문은 일부만 제공합니다.'));
  }else d.append(el('p','error-text',lastFailure));
  d.append(el('p','form-help',$('modelStatus').textContent),button('다시 확인','quiet',async()=>{$('panel').close();await refresh();}));};
function articleList(part,items){
  const size=4;
  let start=0;
  const list=el('div','article-list'),pager=el('div','article-pager');
  const range=el('span');
  range.setAttribute('aria-live','polite');
  const prev=button('이전','quiet',()=>show(start-size));
  const next=button('다음','quiet',()=>show(start+size));
  function show(first){
    start=first;
    list.replaceChildren();
    for(const item of items.slice(start,start+size)){
      const entry=el('article','article-preview');
      const head=el(item.url?'a':'strong','article-title',item.title);
      if(item.url){
        head.href=item.url;
        head.target='_blank';
        head.rel='noopener noreferrer';
        head.setAttribute('aria-label',item.title+' 원문 새 창에서 열기');
      }
      if(item.meta)entry.append(el('small','',item.meta));
      entry.append(head,el('p','',item.preview));
      list.append(entry);
    }
    const end=Math.min(items.length,start+size);
    range.textContent=(end===start+1?String(end):(start+1)+'–'+end)+' / '+items.length+'건';
    prev.disabled=start===0;
    next.disabled=start+size>=items.length;
  }
  pager.append(range,prev,next);
  part.append(list);
  if(items.length>size)part.append(pager);
  show(0);
}

function addBlock(parent,b){
  if(b.kind==='metric'){const box=el('div','result-block metric');box.append(el('span','',b.title),el('b','',Number(b.value).toLocaleString()+' '+b.unit),el('small','',b.note));parent.append(box);return;}
  if(b.kind==='table'){const part=el(b.fold?'details':'div',b.fold?'details':'result-block');part.append(el(b.fold?'summary':'h4','',b.title));const wrap=el('div','table-wrap'),tab=el('table'),head=el('thead'),hr=el('tr'),body=el('tbody');
    const articles=articleItems(b);
    if(articles.length){articleList(part,articles);parent.append(part);return;}
    b=previewTable(b);
    const business=b.keys?.includes('size_code');
    const cross=business&&b.rows.length>0&&b.rows.length<=4;
    if(business)tab.className=cross?'company-compare':'company-list';
    const index=key=>b.keys.indexOf(key);
    const columns=cross?['기업 지표',...b.rows.map(r=>[r[index('company')],r[index('year')]].filter(Boolean).join(' · '))]:b.columns;
    const data=cross?b.columns.map((name,k)=>[name,...b.rows.map(r=>r[k])]):b.rows;
    for(const x of columns)hr.append(el('th','',x));head.append(hr);tab.append(head,body);
    for(const [i,row] of data.entries()){
      if(cross&&['company','year'].includes(b.keys[i]))continue;
      const line=el('tr');
      for(const [j,x] of row.entries()){
        const key=b.keys?.[cross?i:j];
        const format=business&&typeof x==='number'&&!['year','institute_year'].includes(key);
        const cell=el('td','',format?x.toLocaleString('ko-KR',{maximumFractionDigits:6}):x??'—');
        const reference=['reference','url'].includes(key)&&(!cross||j>0);
        const href=publicLink(reference?x:j===Math.max(0,b.keys?.indexOf('title')??0)?b.rowLinks?.[i]:null);
        if(href){
          const link=el('a','article-link',reference?'원문 확인':x);
          link.href=href;link.target='_blank';link.rel='noopener noreferrer';cell.replaceChildren(link);
        }else if(reference)cell.textContent='—';
        line.append(cell);
      }
      body.append(line);
    }
    if(!b.rows.length){const line=el('tr'),cell=el('td','empty-rows','반환된 항목이 없습니다.');cell.colSpan=b.columns.length;line.append(cell);body.append(line);}
    wrap.append(tab);part.append(wrap);parent.append(part);return;}
  if(b.fold){const d=el('details','details');d.append(el('summary','',b.title),el('p','',b.value));parent.append(d);return;}
  const part=el('div','result-block');
  if(b.title)part.append(el('h4','',b.title));
  part.append(el('p','',b.value));parent.append(part);
}
const delayThresholdMs=30000;
const duration=ms=>ms<1000?Math.round(ms)+'ms':(ms/1000).toFixed(1)+'초';
function planView(plan,pending=false){
  const box=el('details','details plan');
  box.open=pending;
  const depth=plan.max_depth,nodes=plan.nodes;
  const counts={mcp:0,cache:0,compute:0,llm:0};
  for(const node of nodes)counts[node.kind||'mcp']++;
  const legend={mcp:'MCP 조회',cache:'직전 결과 재사용',compute:'코드 계산',llm:'LLM 분석'};
  const report=Object.entries(counts).filter(([,n])=>n>0).map(([kind,n])=>legend[kind]+' '+n+'개');
  box.append(el('summary','','실행 계획 · 최대 깊이 '+depth+' · '+report.join(' · ')));
  if(plan.deliverables?.length)box.append(el('p','','요청 결과 · '+plan.deliverables.join(' / ')));
  for(const n of nodes){
    const line=el('div','plan-step'),peers=nodes.filter(p=>p.depth===n.depth).length;
    line.append(el('b','','#'+n.id+' · 깊이 '+n.depth+(peers>1?' · 병렬 가능':'')+' · '+n.goal),
      el('div','',n.kind==='llm'?'LLM 분석 · '+(n.analysis==='keywords'?'키워드 추출':'근거 기반 서술'):(legend[n.kind]||'MCP 조회')+' · '+n.tool),
      el('div','','선행 · '+(n.after.length?n.after.map(id=>'#'+id).join(', '):'질문에서 시작')),
      el('div','','입력 · '+n.inputs),el('div','','산출 · '+n.output));
    if(n.cases?.length)line.append(el('div','','분기 · '+n.cases.map(c=>c.when+' → '+c.take+'곳 '+({analysis:'문서 분석',documents:'문서 목록',companies:'기업 목록'}[c.action])).join(' / ')));
    if(n.status)line.append(el('div','','실행 · '+n.status+' ('+n.calls+'회)'));
    if(n.analysis?.requirements?.length)
      line.append(el('div','','확인한 요청 · '+n.analysis.requirements.join(' / ')));
    if(n.analysis?.sources?.length)
      line.append(el('div','','근거 입력 · '+n.analysis.sources.map(s=>'#'+s.step+' '+s.included+'/'+s.available+'건').join(' · ')));
    if(n.filters && Object.keys(n.filters).length)line.append(el('div','','적용 조건 · '+Object.entries(n.filters).map(([k,v])=>k+'='+v).join(' / ')));
    const count=n.coverage;
    if(Number.isInteger(count?.input_sources))line.append(el('div','','분석 입력 '+count.input_sources+'건 / 선행 조회 반환 '+count.returned_sources+'건'));
    if(Number.isInteger(count?.expected))line.append(el('div','','대상 검수 · '+count.observed+'/'+count.expected+'건 확인'));
    if(count?.missing_ids?.length)line.append(el('div','','미조회 · '+count.missing_ids.join(', ')));
    if(count?.missing_positions?.length)line.append(el('div','','목록에서 확보하지 못한 순번 · '+count.missing_positions.join(', ')));
    if(n.gate)line.append(el('div','','실행 조건 · '+n.gate));
    box.append(line);
  }
  return box;
}
function timingDetails(turn,chat){
  const t=turn.latency,detail=el('details','details');
  detail.append(el('summary','','응답 시간 · '+duration(t.finalMs)));
  if(Number.isFinite(t.ackMs))detail.append(el('p','','첫 서버 상태 안내 · '+duration(t.ackMs)));
  if(Number.isFinite(t.firstDataMs))detail.append(el('p','','첫 조회 결과 · '+duration(t.firstDataMs)));
  const calls=turn.answer?.timing?.router_calls;
  if(turn.answer?.timing?.answer_route_calls)detail.append(el('p','','답변 경로 선택 · '+duration(turn.answer.timing.answer_route_ms)));
  if(turn.answer?.timing?.direct_answer_calls)detail.append(el('p','','직접 답변 생성 · '+duration(turn.answer.timing.direct_answer_ms)));
  const conversational = ['answer','clarify','recall','continue','fields'].includes(turn.answer?.route);
  if(Number.isInteger(calls)){
    const label = conversational ? '35B 답변 경로 선택' : turn.answer.timing.plan_source==='model' ? '35B 실행계획 생성' : '35B 질문 해석 호출';
    detail.append(el('p','',label+' · '+calls+'회'));
  }
  const policyCalls=turn.answer?.timing?.policy_calls;
  if(policyCalls>0)detail.append(el('p','','도구 선택·호출 추론 · '+policyCalls+'회'));
  else if(Number.isInteger(turn.answer?.timing?.alpha_calls))detail.append(el('p','','LoRA 알파 추론 · '+turn.answer.timing.alpha_calls+'회'));
  const details=turn.answer?.timing||{};
  if(details.reference_rows)detail.append(el('p','','직전 결과에서 확인한 행 · '+details.reference_rows+'개'));
  if(details.recall_offset)detail.append(el('p','','이 대화에서 '+details.recall_offset+'회 전 메시지 확인'));
  if(details.history_used)detail.append(el('p','','이 대화의 최근 '+details.history_used+'개 문답 참고'));
  if(details.refined)detail.append(el('p','','직전 질문에 이번 답변을 추가 조건으로 적용'));
  if(Number.isInteger(details.mcp_calls)){
    const usage = ['MCP 데이터 조회 '+details.mcp_calls+'회'];
    if(Number.isInteger(details.cache_hits))usage.push('직전 결과 재사용 '+details.cache_hits+'회');
    if(Number.isInteger(details.calculation_count))usage.push('코드 계산 '+details.calculation_count+'단계');
    detail.append(el('p','',usage.join(' · ')));
  }
  if(details.plan_retry)detail.append(el('p','','35B 재계획 사유 · '+details.plan_retry));
  if(details.plan_source==='explicit')detail.append(el('p','','직접 지정한 도구 또는 저장 계획 실행'));
  if(details.proposed_ops && !conversational){
    detail.append(el('p','','모델 제안 단계 · '+details.proposed_ops.join(' → ')+
      (details.routing_adjusted?' · 실행 전 단계 보완':details.plan_source==='model'?' · 단계와 인수 변경 없음':'')));
    if(details.plan_source==='model'&&!details.routing_adjusted&&turn.answer.plan){
      const raw=el('details','details');
      raw.append(el('summary','','35B가 작성한 계획 JSON'),el('pre','',JSON.stringify({steps:turn.answer.plan},null,2)));
      detail.append(raw);
    }
  }
  if(details.paper_abstracts)detail.append(el('p','','요약 입력 · 논문 초록 '+details.paper_abstracts+'편'));
  if(details.article_bodies)detail.append(el('p','','요약 입력 · 기사 본문 '+details.article_bodies+'건'));
  if(turn.answer?.timing?.rag_calls)detail.append(el('p','','35B 근거 분석 · '+turn.answer.timing.rag_calls+'회 · '+duration(turn.answer.timing.rag_ms)));
  const labels={model_ready_ms:turn.answer?.timing?.model_resident?'상주 모델 연결·입력 준비':'모델 준비',interpretation_ms:'질문 분해·도구 선택·대상 식별',decompose_ms:'질문 분해',routing_ms:'도구 선택',resolution_ms:'대상 식별',execution_ms:'조회·모델 실행',completion_ms:'요구사항과 결과 대조',release_ms:'워커 종료'};
  for(const [key,label] of Object.entries(labels)){
    const ms=turn.answer?.timing?.[key];
    if(Number.isFinite(ms))detail.append(el('p','',label+' · '+duration(ms)));
  }
  if(!chat)return detail;
  const groupOf=v=>v.kind!=='alpha'?'도구 직접 조회':v.answer?.interaction?'문맥 이어 조회':'모델 해석';
  const group=groupOf(turn);
  const samples=chat.turns.filter(v=>Number.isFinite(v.latency?.finalMs)&&groupOf(v)===group);
  const late=samples.filter(v=>v.latency.finalMs>delayThresholdMs).length;
  const failed=samples.filter(v=>v.error||['runtime_error','interpretation_error','busy'].includes(v.answer?.state)).length;
  detail.append(el('p','','이 대화의 '+group+' 중 30초 초과 '+late+'/'+samples.length+'건 ('+Math.round(100*late/samples.length)+'%) · 오류·사용 대기 '+failed+'건'));
  return detail;
}
function resultTools(t,modelName,tableNodes){
  const a=t.answer,bar=el('div','result-tools');
  const tables=a.blocks.filter(b=>b.reportKey&&b.rows?.length);
  const proof=a.blocks.find(b=>b.rowLinks?.some(Boolean)||b.keys?.includes('excerpt'));
  if(proof)bar.append(button('근거 보기','quiet',()=>{
    const node=tableNodes.get(proof);
    if(node){if(node.tagName==='DETAILS')node.open=true;node.scrollIntoView({block:'center'});}
  }));
  if(!modelName&&tables.length){
    const select=el('select','table-picker');
    select.setAttribute('aria-label','추가 분석할 표');
    for(const b of tables)select.add(new Option(b.step+'단계 · '+b.title));
    const last=tables.findIndex(b=>b.reportKey===a.reportKey);
    select.selectedIndex=last<0?tables.length-1:last;
    if(tables.length>1)bar.append(select);
    const compare=button('비교 대상 추가','quiet',()=>compareTable(tables[select.selectedIndex]));
    select.onchange=()=>{compare.hidden=!tables[select.selectedIndex].canCompareTerm;};
    select.onchange();
    bar.append(button('추가 분석','quiet',()=>selectTable(tables[select.selectedIndex])),compare);
  }
  if(!modelName&&a.state==='complete'&&a.plan?.length&&!a.plan.some(s=>s.op==='previous')){
    const b=button('조회 조건 저장','quiet',()=>saveConditions(t,b));bar.append(b);
  }
  bar.append(exportTools(t.question,a,modelName||a.mode));
  return bar;
}
// A turn owns its live elements. Switching chats never moves a result to another turn.
// Previews do not enter sessionStorage, dialogue history, export, or the next model request.
const streams=new WeakMap();
function streamFor(t){
  if(streams.has(t))return streams.get(t);
  const root=el('div','stream'),plan=el('div'),log=el('div','stream-log'),status=el('p','pending');
  const label=el('span','',t.progress||'질문을 전달하고 있습니다.');
  status.setAttribute('role','status');
  status.append(el('i','pulse'),label);
  root.append(plan,log,status);
  const state={root,plan,log,status,label,steps:new Map(),tables:new Map()};
  streams.set(t,state);
  return state;
}
function refreshPlan(t,state){
  if(!t.plan)return;
  const open=state.plan.firstElementChild?.open;
  state.plan.replaceChildren(planView(t.plan,Boolean(open)));
}
function updateStream(t,chat,event,sent){
  const state=streamFor(t);
  const follow=current()===chat&&followsLatest();
  const n=event.node;
  if(event.kind==='phase')state.label.textContent=event.label;
  if(event.kind==='plan'){
    refreshPlan(t,state);
    state.label.textContent=t.plan.nodes[0].goal+' 진행 중';
  }
  if(event.kind==='step'&&n&&t.plan?.nodes[n.id-1]?.id===n.id){
    t.plan.nodes[n.id-1]=n;
    refreshPlan(t,state);
    const next=t.plan.nodes[n.id];
    state.label.textContent=next?next.goal+' 진행 중':'조회 결과와 요청 조건을 확인하고 있습니다.';
  }
  const blocks=event.blocks||[];
  if(n||blocks.length){
    const id=n?.id??event.kind;
    if(!state.steps.has(id)){
      const failure=n&&n.status!=='완료';
      const article=el('section','stream-item'+(failure?' incomplete':''));
      const header=el('div','stream-head');
      header.append(el('span','stream-index',n?String(n.id):'근거'),
                    el('strong','',n?.goal||event.label),el('small','',n?.status||'선정'));
      article.append(header);
      if(!blocks.length||failure)article.append(el('p',failure?'warning':'note',n?.output||''));
      for(const block of blocks){
        if(block.kind==='table'&&block.rows?.length){
          t.latency.firstDataMs??=performance.now()-sent;
          const holder=el('div','stream-preview');
          const count=block.rows.length<block.rowCount?' · '+block.rows.length+'행 미리보기':'';
          addBlock(holder,{...block,title:block.title+count,fold:false});
          article.append(holder);
          if(n&&blocks.length===1)state.tables.set(n.id,{article,holder,header});
        }else addBlock(article,block);
      }
      state.steps.set(id,article);
      state.log.append(article);
    }
  }
  if(follow)scrollBottom();
}
function attachFullTable(item,b){
  if(item.toggle)return;
  const toggle=button('전체 표','stream-toggle',()=>{
    if(!item.full){
      item.full=el('div');
      addBlock(item.full,{...b,fold:false});
      item.article.append(item.full);
    }
    item.holder.hidden=!item.holder.hidden;
    item.full.hidden=!item.holder.hidden;
    toggle.textContent=item.full.hidden?'전체 표':'미리보기';
  });
  item.header.append(toggle);
  item.toggle=toggle;
}
function answerView(t,chat,modelName){
    const answer=el('section',modelName?'answer model-answer':'answer');
    const head=el('div','answer-head',modelName||'MCP TEST');
    if(modelName){
      answer.setAttribute('aria-label',modelName);
      if(Number.isInteger(t.answer?.timing?.gpu))head.append(el('span','mode','GPU '+t.answer.timing.gpu));
    }else head.append(el('span','mode',t.answer?.mode||(t.kind==='alpha'?'35B 질문 해석':'도구 직접 조회')));
    answer.append(head);
    const stream=streams.get(t);
    if(t.pending){
      if(modelName){
        answer.append(el('p','pending',t.progress));
        if(t.plan?.nodes?.length)answer.append(planView(t.plan,true));
      }else answer.append(streamFor(t).root);
    }
    else if(t.error){
      if(stream?.steps.size)answer.append(stream.log);
      answer.append(el('p','error',t.error));}
    else if(t.answer){
      const a=t.answer;
      const tableNodes=new Map();
      // Keep the actual lookup order for long analyses. Upgrade previews in place
      // using the final payload, so "전체 표" does not trigger a new tool call.
      const stacked=stream?.tables.size&&a.plan?.at(-1)?.op==='summary';
      if(stacked){
        if(a.executionPlan?.nodes?.length)answer.append(planView(a.executionPlan,stream.plan.firstElementChild?.open));
        answer.append(stream.log);
      }
      answer.append(el('h3','',a.heading));
      if(a.note)answer.append(el('p',a.state==='complete'?'note':'warning',a.note));
      if(!stacked&&a.executionPlan?.nodes?.length)answer.append(planView(a.executionPlan));
      for(const b of a.blocks||[]){
        const item=stacked&&b.kind==='table'&&stream.tables.get(b.step);
        if(item){
          attachFullTable(item,b);
          tableNodes.set(b,item.article);
          continue;
        }
        addBlock(answer,b);
        if(b.kind==='table'){answer.lastElementChild.dataset.resultTable='';tableNodes.set(b,answer.lastElementChild);}
      }
      if(a.blocks?.some(b=>b.kind==='table'&&b.rows?.length))answer.append(resultTools(t,modelName,tableNodes));
      if(a.trace?.length){
        const d=el('details','details');
        d.append(el('summary','','로컬 조회 기록 · '+a.trace.length+'회'));
        for(const s of a.trace){const row=el('div','trace-line');row.append(el('b','',specs.find(v=>v.id===s.tool)?.name||s.tool),document.createTextNode(' · '+s.source+(s.executor?' · '+s.executor+' · 계획 #'+s.planStep:'')),el('br'),el('code','',s.tool+' '+JSON.stringify(s.args)));
          if(s.error)row.append(el('br'),document.createTextNode(s.error));d.append(row);}answer.append(d);}
      if(a.state==='busy')answer.append(button('도구 직접 조회하기','quiet',openTools));}
    if(Number.isFinite(t.latency?.finalMs))answer.append(timingDetails(t,chat));
    return answer;
}
function comparisonView(t){
  const grid=el('div','model-comparison');
  for(const [id,label] of comparisonModels){
    const part=t.answer?.models?.find(m=>m.model===id)??t.modelRuns?.[id];
    grid.append(answerView({kind:'compare_models',question:t.question,answer:part?.answer,plan:part?.plan,
      pending:!part?.answer&&t.pending,progress:part?.text||(part?.state==='running'?'GPU 1에서 실행 중입니다.':'실행 순서를 기다리고 있습니다.'),
      error:part?.answer?undefined:t.error,latency:{finalMs:part?.elapsedMs}},null,label));
  }
  return grid;
}
function render(){
  history();showSelection();const c=current(),box=$('messages');box.replaceChildren();$('welcome').hidden=!!c.turns.length;
  for(const t of c.turns){
    const turn=el('article','turn'),u=el('div','user-line');
    u.append(el('div','user-bubble',t.question));
    const answer=t.kind==='compare_models'?comparisonView(t):answerView(t,c);
    turn.append(u,answer);box.append(turn);
  }
  $('send').disabled=busy||!$('question').value.trim();
}
async function ask(query,question){
  if(busy)return;
  const sent=performance.now();
  const chat=current();
  const chosen=selectedTables.get(chat.id);
  const source=chosen?{reportKey:chosen.reportKey,selected:true}:dialogueState(chat.turns,'base');
  const memory=query.kind==='alpha'?chatDialogue(question,chat.turns,source):null;
  const recap=query.kind==='alpha'&&!chosen&&isRecap(question)&&
    (source.recapKey||source.reportKey||chat.turns.at(-1)?.answer?.state!=='answered');
  const fallback=recap?visibleRecap(chat.turns):null;
  selectedTables.delete(chat.id);
  const dialogues=query.kind==='compare_models'?Object.fromEntries(comparisonModels.map(([model])=>
    [model,dialogueForQuestion(question,dialogueState(chat.turns,model))])):null;
  const t={kind:query.kind,question,usedResult:memory?.reportKey,pending:true,progress:'KTL 연결 중',latency:{}};chat.turns.push(t);
  if(chat.turns.length===1)chat.title=question.slice(0,35);busy=true;render();scrollBottom();save();
  try{
    if(recap&&!source.recapKey){
      if(fallback){t.answer=fallback;return;}
      if(!source.reportKey){
        t.answer={model:'base',state:'needs_input',heading:'이전 답변 확인 필요',mode:'현재 대화',
          note:'이 대화에 요약할 조회 결과가 없습니다. 먼저 자료를 조회해 주세요.',blocks:[]};
        return;
      }
    }
    const request=dialogues?{...query,dialogues}:memory&&Object.keys(memory).length?{...query,dialogue:memory}:query;
    const resp=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(request)});
    if(!resp.ok){const v=await resp.json();throw Error(v.error||'요청 실패');}
    const reader=resp.body.getReader(),decode=new TextDecoder();let buf='';
    while(true){
      const {done,value}=await reader.read();if(done)break;
      buf+=decode.decode(value,{stream:true});let n;
      while((n=buf.indexOf('\n'))>=0){const line=buf.slice(0,n);buf=buf.slice(n+1);if(!line)continue;
        const v=JSON.parse(line);
        if(v.event==='progress'){
          t.progress=v.text;
          updateStream(t,chat,{kind:'phase',label:v.text},sent);
          t.latency.ackMs??=performance.now()-sent;
        }
        if(v.event==='update'&&v.value?.kind)updateStream(t,chat,v.value,sent);
        if(v.event==='model'&&comparisonModels.some(([id])=>id===v.value?.model)){
          t.modelRuns??={};
          const id=v.value.model;t.modelRuns[id]={...t.modelRuns[id],...v.value};
          if(current()===chat)render();
          if(v.value.state==='done')save();
        }
        if(v.event==='plan'&&v.value?.nodes?.length){
          if(comparisonModels.some(([id])=>id===v.model)){
            t.modelRuns??={};
            t.modelRuns[v.model]={...t.modelRuns[v.model],plan:v.value,text:'조회 계획에 따라 MCP 도구를 실행하고 있습니다.'};
            if(current()===chat)render();
          }else{
            t.plan=v.value;
            updateStream(t,chat,{kind:'plan'},sent);
          }
        }
        if(v.event==='error')throw Error(v.text);
        if(v.event==='result')t.answer=v.value;
      }
    }
    if(!t.answer)throw Error('응답을 받기 전에 연결이 끊겼습니다.');
    if(fallback&&t.answer.state==='needs_input'&&t.answer.expired)t.answer=fallback;
    delete t.modelRuns;
  }catch(e){t.error=e.message;}finally{
    const follow=current()===chat&&followsLatest();
    t.pending=false;busy=false;t.latency.finalMs=performance.now()-sent;
    delete t.plan;
    save();render();if(follow)scrollBottom();refresh();
  }
}
function submit(){const q=$('question').value.trim();if(!q||busy)return;$('question').value='';askModels(q);}
$('question').addEventListener('input',()=>{$('send').disabled=busy||!$('question').value.trim();});
$('question').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&e.keyCode!==229){e.preventDefault();submit();}});
$('send').onclick=submit;render();refresh();
setInterval(()=>{if(!document.hidden&&!busy)refresh();},45000);
