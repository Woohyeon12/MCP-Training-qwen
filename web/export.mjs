import {analyze} from './insights.mjs';
import {interactivePlot,renderSVG} from './charts.mjs';
import {articleItems,excerpt,previewTable,publicLink} from './presentation.mjs';

const safe=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const css=`
:root{--ink:#18343f;--muted:#576d74;--teal:#086a60;--line:#dae4e6}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#f1f4f4;font:15px/1.7 'Malgun Gothic','Apple SD Gothic Neo',sans-serif;word-break:keep-all;overflow-wrap:anywhere}
main{max-width:970px;margin:24px auto 50px;padding:38px 60px 40px;background:white}
header,footer,.section-title{display:flex;justify-content:space-between;align-items:baseline;gap:6px 16px;flex-wrap:wrap}
header{border-top:3px solid var(--ink);padding-top:12px;font-size:12px;color:var(--muted)}
header b{color:var(--teal);letter-spacing:.6px}
h1{font-size:29px;line-height:1.36;letter-spacing:-.05em;margin:25px 0 9px}
h2{font-size:17px;line-height:1.5;margin:22px 0 9px;break-after:avoid;letter-spacing:-.03em}
p{margin:4px 0;white-space:pre-line}
a{color:var(--teal);text-underline-offset:3px;text-decoration-thickness:1px;text-decoration-color:#9abbb6}
small,footer,.note,.method{color:var(--muted);font-size:12px}
.lead{font-size:17px;line-height:1.65;letter-spacing:-.025em;margin:6px 0 17px}
.metrics{display:flex;flex-wrap:wrap;column-gap:32px}
.metrics b{display:block;font-size:20px;color:var(--teal)}
.warn{padding:8px 12px;background:#fff6e9;color:#854813;border-left:2px solid #c7833d;margin:12px 0}
.item{display:grid;grid-template-columns:126px 1fr;gap:12px;padding:10px 0;border-top:1px solid var(--line);break-inside:avoid}
.item b{font-size:14px;color:var(--teal)}.item p{margin:0}
section{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;border-bottom:1px solid var(--line);padding:9px 12px}
th{background:#f0f5f5;color:#335560;font-size:12px;font-weight:600}th:first-child,td:first-child{text-align:left}
tbody td:first-child{font-weight:600}
tr.pick{background:#e7f4f0;color:var(--teal);font-weight:700}
figure{margin:15px 0 6px;padding:12px 0 0;border-top:1px solid var(--line);break-inside:avoid}
svg{width:100%;height:auto;display:block}
article{border-top:1px solid var(--line);padding:9px 0;break-inside:avoid}
article small{display:block;margin-top:2px}article p{font-size:13px;color:var(--muted)}
details{margin:10px 0}summary{cursor:pointer;color:#31546a;font-size:13px}
details table{white-space:normal;font-size:12px;margin-top:8px}details td,details th{min-width:92px;max-width:400px;vertical-align:top;text-align:left}
.details{margin:18px 0 0;border-top:1px solid var(--line);padding-top:8px}
.details p{margin:8px 0}.note{margin-top:8px}
footer{border-top:1px solid var(--line);margin-top:20px;padding-top:12px}
@media(max-width:700px){main{padding:20px 16px;margin:0}h1{font-size:23px}.item{grid-template-columns:1fr;gap:3px}.lead{font-size:15px}th,td{padding:7px 9px}}
@page{size:A4;margin:14mm}
@media print{body{background:white;font-size:10pt}main{margin:0;padding:0}figure,article,.metrics,.item,tr,.snapshot{break-inside:avoid}details:not([open]){display:none}section{overflow:visible}h1{font-size:19pt;margin:15px 0 8px}h2{font-size:12pt}table,.lead{font-size:10pt}*{print-color-adjust:exact}}
`;

function link(raw,text){
  const href=publicLink(raw);
  return href?'<a href="'+safe(href)+'" rel="noopener noreferrer" target="_blank">'+safe(text)+'</a>':safe(text);
}
function table(b){
  const value=(v,i)=>{
    if(['url','reference'].includes(b.keys?.[i]))return publicLink(v)?link(v,'원문 보기'):'—';
    if(Number.isFinite(v)&&!['연도','기간','기준연도'].includes(b.columns[i])&&!b.keys?.[i]?.endsWith('year'))
      return v.toLocaleString('ko-KR',{maximumFractionDigits:6});
    return safe(v??'—');
  };
  return '<section><table><thead><tr>'+b.columns.map(c=>'<th scope="col">'+safe(c)+'</th>').join('')+'</tr></thead><tbody>'+
    b.rows.map(r=>'<tr'+(r.at(-1)==='선정'?' class="pick"':'')+'>'+r.map((v,i)=>'<td>'+value(v,i)+'</td>').join('')+'</tr>').join('')+'</tbody></table></section>';
}
function items(rows){
  return rows.map(([title,text])=>'<div class="item"><b>'+safe(title)+'</b><p>'+safe(text)+'</p></div>').join('');
}
function sources(d){
  if(!d.sources.length)return '';
  const cards=d.sources.map((s,i)=>'<article>['+safe(s.ref||i+1)+'] '+link(s.url,s.title)+
    '<small>'+safe(s.by)+'</small>'+(s.excerpt?'<p>'+safe(excerpt(s.excerpt))+'</p>':'')+'</article>');
  const rest=cards.length>4?'<details><summary>나머지 출처 '+(cards.length-4)+'건</summary>'+cards.slice(4).join('')+'</details>':'';
  return '<h2>주요 출처</h2>'+cards.slice(0,4).join('')+rest;
}
function articleCard(item){
  return '<article>'+link(item.url,item.title)+'<small>'+safe(item.meta)+'</small><p>'+safe(item.preview)+'</p></article>';
}
function articleSection(articles){
  let content=articles.slice(0,4).map(articleCard).join('');
  for(let start=4;start<articles.length;start+=8){
    const batch=articles.slice(start,start+8);
    const range=batch.length===1?(start+1)+'번':(start+1)+'–'+(start+batch.length);
    content+='<details><summary>기사 '+range+' / '+articles.length+'건</summary>'+
      batch.map(articleCard).join('')+'</details>';
  }
  return content;
}
function appendix(d,blocks){
  const raw=blocks.filter(b=>b.kind==='table'&&b.rows?.length&&!b.citations).map(b=>{
    const articles=articleItems(b);
    const html=articles.length?articleSection(articles):table(previewTable(b));
    return '<details><summary>'+safe(b.title)+'</summary>'+html+'</details>';
  }).join('');
  const calls=d.calls.length?table({columns:['단계','조회 도구','적용 조건','일치 수','자료 기준'],rows:d.calls}):'';
  return '<div class="details"><p class="method">질문  ·  '+safe(d.question)+'</p>'+
    '<details><summary>조회 조건과 계산 기준</summary>'+calls+'<p class="method">'+safe(d.notes.join('\n'))+'</p></details>'+
    (raw?'<details><summary>단계별 자료</summary>'+raw+'</details>':'')+'</div>';
}
export async function report(q,a,m){
  const d=analyze(q,a,m),graphs=[];
  for(const chart of d.charts){
    const svg=await renderSVG(chart);
    graphs.push('<figure>'+svg.replace('<svg ','<svg role="img" aria-label="'+safe(chart.title)+'" ')+'</figure>');
  }
  const metrics=d.metrics.map(([label,value])=>'<div><small>'+safe(label)+'</small><b>'+safe(value)+'</b></div>').join('');
  const interpretation=items([...d.findings,...d.texts.map(t=>[t.title,t.value])]);
  const summary=d.table||d.comparison;
  const tables=a.blocks.filter(b=>b.kind==='table');
  const list=tables.length===1&&!d.synthesis&&!d.texts.length&&!d.charts.length?articleItems(tables[0]):[];
  const documents=list.length?articleSection(list):sources(d);
  return '<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'+
    '<title>'+safe(d.title)+'</title><style>'+css+'</style></head><body><main><header><b>MCP TEST　/　분석 보고서</b><span>'+safe(d.scope)+'</span></header>'+
    '<h1>'+safe(d.title)+'</h1>'+(d.warning?'<p class="warn">'+safe(d.warning)+'</p>':'')+
    '<p class="lead">'+safe(d.answer)+'</p>'+(metrics?'<div class="metrics">'+metrics+'</div>':'')+
    (summary?'<div class="snapshot">'+table(summary)+(d.basis?'<p class="note">'+safe(d.basis)+'</p>':'')+'</div>':'')+
    (graphs[0]||'')+(interpretation?'<h2>결과 해석</h2>'+interpretation:'')+graphs.slice(1).join('')+
    documents+appendix(d,list.length?[]:tables)+'<footer><span>'+safe(m)+'</span><span>PC 로컬 자료 기준</span></footer></main></body></html>';
}

async function excel(question,answer,model){
  const response=await fetch('/api/workbook',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,answer,model})});
  if(!response.ok)throw Error((await response.json()).error||'Excel 저장에 실패했습니다.');
  return response.blob();
}
function download(blob,ext,title){
  const name=String(title||'MCP 분석').replace(/[\\/:*?"<>|\x00-\x1f]/g,' ').replace(/\s+/g,' ').trim().slice(0,75);
  const url=URL.createObjectURL(blob),link=document.createElement('a');
  link.href=url;link.download='MCP '+name+'.'+ext;link.click();setTimeout(()=>URL.revokeObjectURL(url),30000);
}
export async function completeTables(a,read){
  const blocks=[];
  for(const b of a.blocks){
    if(b.kind!=='table'||!(b.rowCount>b.rows.length)){blocks.push(b);continue;}
    if(!b.reportKey)throw Error('전체 표를 복원할 수 없습니다. 조회를 다시 실행하세요.');
    const full=await read(b.reportKey,a.model);
    if(full.rows?.length!==b.rowCount||JSON.stringify(full.keys)!==JSON.stringify(b.keys))
      throw Error('표의 열 또는 전체 행 수가 달라 내보내기를 중지했습니다.');
    blocks.push({...b,rows:full.rows,title:b.title.replace(/ \(화면에는 앞 \d+행\)$/,'')});
  }
  return {...a,blocks};
}

async function loadTable(reportKey,model){
  const r=await fetch('/api/result',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({reportKey,model})});
  const result=await r.json();
  if(!r.ok)throw Error(result.error||'전체 표를 불러올 수 없습니다.');
  return result;
}

export function exportTools(q,a,m){
  const menu=document.createElement('details'),summary=document.createElement('summary'),content=document.createElement('div');
  menu.className='export-menu';summary.textContent='내보내기';menu.append(summary,content);
  let loaded=false;
  menu.ontoggle=async()=>{
    if(!menu.open||loaded)return;
    loaded=true;
    content.textContent='내보낼 표를 확인하고 있습니다.';
    try{
      const data=await completeTables(a,loadTable);
      content.replaceChildren(exportOptions(q,data,m,menu));
    }catch(e){content.textContent=e.message;loaded=false;}
  };
  return menu;
}

function exportOptions(q,a,m,menu){
  const area=document.createElement('div'),select=document.createElement('select'),d=analyze(q,a,m);
  area.className='exports';select.setAttribute('aria-label','그래프 지표');
  const note=document.createElement('small'),message=document.createElement('small');
  message.setAttribute('role','status');
  const add=(name,fn)=>{
    const b=document.createElement('button');b.className='quiet';b.textContent=name;
    b.onclick=async()=>{
      b.disabled=true;message.textContent='파일을 준비하고 있습니다.';
      try{await fn();message.textContent='저장 요청을 보냈습니다.';}
      catch(e){message.textContent=e.message;}finally{b.disabled=false;}
    };
    area.append(b);
  };
  add('보고서 저장',async()=>download(new Blob([await report(q,a,m)],{type:'text/html;charset=utf-8'}),'html',d.title));
  add('Excel 저장',async()=>download(await excel(q,a,m),'xlsx',d.title));
  if(d.charts.length){
    const plot=document.createElement('div');plot.className='chart-preview';
    const caption=document.createElement('small');
    for(const {title} of d.charts)select.add(new Option(title));
    const spec=()=>d.charts[select.selectedIndex]||d.charts[0];
    add('그래프 저장',async()=>download(new Blob([await renderSVG(spec())],{type:'image/svg+xml'}),'svg',spec().title));
    let close,version=0;
    const refresh=async()=>{
      const token=++version;
      close?.();if(!menu.open)return;
      caption.textContent=spec().partial?'마지막 구간은 '+spec().partial+' 기준 누계입니다.':'';
      caption.hidden=!caption.textContent;
      try{
        const dispose=await interactivePlot(plot,spec());
        if(token!==version)dispose();else close=dispose;
      }catch{message.textContent='그래프를 불러올 수 없습니다.';}
    };
    if(d.charts.length>1)area.append(select);
    area.append(plot,caption);
    select.onchange=refresh;
    menu.addEventListener('toggle',refresh);
    requestAnimationFrame(()=>{refresh();if(menu.open)menu.scrollIntoView({block:'nearest'});});
  }
  note.textContent=(a.blocks.some(b=>b.keys?.includes('body'))?'뉴스 본문은 100자 이내로 저장합니다.':'집계표는 전체 행을 저장합니다.')+
    (d.charts.length?'':' 비교할 수치가 부족해 그래프를 만들지 않았습니다.');
  area.append(note,message);
  return area;
}
