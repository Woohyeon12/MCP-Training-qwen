// Display-only projections. The MCP response, evidence and reusable tables stay intact.
export function modelStatus(models){
  const states={ready:'준비됨',busy:'응답 중',loading:'적재 중',waiting_gpu:'사용 대기',offline:'연결 대기',unverified:'체크포인트 미확인'};
  const state=m=>states[m.state]||'상태 확인 필요';
  const gpu=m=>Number.isInteger(m.gpu)?'GPU '+m.gpu+' ':'';
  const [first]=models;
  if(models.length>1&&models.every(m=>m.shared&&m.gpu===first.gpu&&m.state===first.state)){
    return gpu(first)+'공유 · '+state(first);
  }
  return models.map(m=>(models.length>1?m.label+' · ':'')+gpu(m)+state(m)).join(' / ');
}

export function excerpt(value, limit=100){
  if(typeof value!=='string')return value;
  const text=value.replace(/\s+/gu,' ').trim();
  const chars=Array.from(text);
  return chars.length<=limit?text:chars.slice(0,limit-1).join('').trimEnd()+'…';
}

export function publicLink(raw){
  try{
    const url=new URL(raw);
    if(['https:','http:'].includes(url.protocol)&&!url.username&&!url.password)return url.href;
  }catch{}
  return '';
}

const bodyKeys=new Set(['body','article_body','news_body','body_text']);
function bodyIndex(block){
  return block.columns.findIndex((name,i)=>bodyKeys.has(block.keys?.[i])||
    /^(?:(?:뉴스|기사)\s*)?본문(?:\s*발췌|\s*일부)?$/.test(name));
}

export function previewTable(block){
  const body=bodyIndex(block);
  const quote=block.keys?.indexOf('excerpt')??-1;
  if(body<0&&quote<0)return block;
  const columns=block.columns.map((name,i)=>i===body?'본문 일부':i===quote?'근거 발췌':name);
  const rows=block.rows.map(row=>row.map((v,i)=>i===body||i===quote?excerpt(v):v));
  return {...block,columns,rows};
}

// Both current and previously saved chat turns can contain unabridged article text.
export function articleItems(block){
  const {keys=[],rows,rowLinks=[]}=block;
  const body=bodyIndex(block);
  if(body<0||!keys.includes('title')||!rows.length)return [];
  const meta=['date','media','company'];
  const other=keys.map((key,i)=>({key,i})).filter(({key,i})=>
    i!==body&&![...meta,'title','uid','url','reference','code','excerpt'].includes(key));
  return rows.map((row,i)=>{
    const get=name=>row[keys.indexOf(name)];
    const fields=other.filter(({i})=>row[i]!=null&&row[i]!=='').map(({i})=>block.columns[i]+' '+excerpt(row[i],32));
    return {
      title:get('title')||'제목 미제공',
      url:publicLink(rowLinks?.[i])||publicLink(get('url'))||publicLink(get('reference')),
      meta:[...meta.map(get),...fields].filter(Boolean).join(' · '),
      preview:excerpt(row[body])||'본문 미수록'
    };
  });
}

export function formatNumber(value,places=2,minimum=0){
  if(!Number.isFinite(value))return '—';
  return value.toLocaleString('ko-KR',{maximumFractionDigits:places,minimumFractionDigits:minimum});
}

// One scale per chart. Data points and source cells remain in the original unit.
export function displayScale(chart){
  if(chart.unit==='백만원'){
    const values=chart.series.flatMap(s=>s.values).filter(Number.isFinite).map(Math.abs);
    const peak=Math.max(0,...values);
    const smallest=Math.min(...values.filter(v=>v>0));
    if(peak>=1e6&&smallest>=1e4)return {factor:1e6,unit:'조원'};
    if(peak>=1e3&&smallest>=1)return {factor:100,unit:'억원'};
  }
  return {factor:1,unit:chart.unit||''};
}

const asPeriod=s=>String(s).replace(/년$/,'');
function adjacent(a,b){
  const [y,m]=asPeriod(a).split('-').map(Number);
  const [year,month]=asPeriod(b).split('-').map(Number);
  if(!m&&!month)return year===y+1;
  return /^\d{4}-\d\d$/.test(a)&&/^\d{4}-\d\d$/.test(b)&&(year-y)*12+month-m===1;
}

function comparePeriods(chart){
  const {labels,series,partial,display}=chart;
  if(chart.type!=='line'||!labels.every(l=>/^\d{4}(?:년|-\d\d)?$/.test(l)))return;
  const end=labels.length-(partial?2:1);
  if(end<1||!adjacent(labels[end-1],labels[end]))return;
  const period=i=>asPeriod(labels[i]).length===4?asPeriod(labels[i])+'년':labels[i];
  const points=series.map(({name,values})=>{
    const prev=values[end-1],last=values[end];
    const diff=Number.isFinite(last)&&Number.isFinite(prev)?last-prev:null;
    const rate=prev>0&&diff!==null&&display.unit!=='%'?diff/prev:null;
    return {name,prev,last,diff,rate,current:partial?values[end+1]:null};
  });
  if(!points.some(p=>p.diff!==null))return;
  const percent=display.unit==='%';
  const headers=['대상',period(end-1),period(end),percent?'증감(%p)':'증감'];
  if(!percent)headers.push('증감률');
  if(partial)headers.push(period(end+1)+' 누계');
  const number=n=>display.factor>1?formatNumber(n/display.factor,2,2):formatNumber(n,4);
  const rows=points.map(p=>{
    const row=[p.name,number(p.prev),number(p.last),(p.diff>0?'+':'')+number(p.diff)];
    if(!percent)row.push(p.rate===null?'—':(p.rate>0?'+':'')+formatNumber(p.rate*100)+'%');
    if(partial)row.push(number(p.current));
    return row;
  });
  return {end,points,columns:headers,rows,unit:display.unit};
}

function trendHeadline(c,summary){
  const {columns,points}=summary;
  const valid=points.filter(p=>p.diff!==null);
  if(valid.length===2&&valid.every(p=>p.rate!==null)&&valid[0].rate*valid[1].rate>0){
    const [fast,slow]=[...valid].sort((a,b)=>Math.abs(b.rate)-Math.abs(a.rate));
    const gap=formatNumber(Math.abs(fast.rate-slow.rate)*100);
    if(gap!=='0'){
      const word=fast.rate>0?'증가':'감소';
      return columns[1]+' 대비 '+columns[2]+' '+c.title.replace(/ 비교$/,'')+' '+word+'율은 '+
        fast.name+' '+formatNumber(Math.abs(fast.rate)*100)+'%, '+slow.name+' '+formatNumber(Math.abs(slow.rate)*100)+'%로 '+gap+'%p 차이가 났다.';
    }
  }
  const amounts=valid.map(p=>p.diff===0?p.name+' 변동 없음':p.name+' '+formatNumber(Math.abs(p.diff)/c.display.factor)+
    (c.display.unit==='%'?'%p':c.display.unit)+' '+(p.diff>0?'증가':'감소'));
  return columns[1]+' 대비 '+columns[2]+'  ·  '+amounts.join(', ');
}

// Keep only the actual lookup conditions. Internal handles and retrieved text are private.
function queryLog(trace){
  return trace.map(({planStep,tool,args={},source,error,matched})=>{
    const params=Object.entries(args||{}).filter(([k])=>!/^(?:report_?key|api_?key)$|token|session|password|secret|body|content|prompt|question|history|raw|context/i.test(k))
      .filter(([,v])=>v!=null&&(typeof v!=='object'||Array.isArray(v)&&v.every(x=>typeof x!=='object')))
      .map(([k,v])=>k+'='+JSON.stringify(v)).join(' · ');
    return [planStep??'—',tool||'조회',params||'기본 조건',error?'조회 실패':Number.isFinite(matched)?formatNumber(matched)+'건':'',source||''];
  });
}

export function prepareReport(out,answer,tables){
  out.calls=queryLog(answer.trace||[]);
  out.notes=[...new Set(out.notes.flatMap(n=>n.split('\n')).filter(Boolean))];
  const only=tables.length===1?tables[0]:null;
  const plain=!out.synthesis&&!out.texts.length;
  if(only&&bodyIndex(only)>=0&&plain&&only.keys?.includes('title')){
    const term=only.searchTerm||only.spec.term;
    out.title=term?term+' 관련 기사':'뉴스 조회 결과';
    out.answer=only.title;
  }
  const cutoff=out.notes.join(' ').match(/뉴스 수록 최종일\s*(\d{4}-\d{2}-\d{2})/)?.[1];
  for(const chart of out.charts){
    chart.display=displayScale(chart);
    chart.title=chart.title.replace(/\s*\(환산 백만원\)/g,'');
    const inputs=new Set(chart.refs?.flat().filter(Boolean).map(([i])=>tables[i]));
    if(chart.series.length===1&&chart.type==='line'&&[...inputs].some(t=>t?.keys?.includes('company'))){
      const subject=chart.series[0].name;
      if(subject&&subject!==chart.title&&!chart.title.includes(subject))chart.title=subject+' '+chart.title;
    }
    const news=[...inputs].some(t=>t?.op==='news_counts'||t?.documentSource==='news');
    const end=asPeriod(chart.labels.at(-1));
    if(news&&cutoff&&Number.isFinite(Date.parse(cutoff))&&(/^\d{4}$/.test(end)||/^\d{4}-\d\d$/.test(end))&&cutoff.startsWith(end)){
      const next=new Date(Date.parse(cutoff)+86400000).toISOString().slice(0,10);
      if(next.startsWith(end))chart.partial=cutoff;
    }
  }
  const c=out.charts[0];
  if(c&&!out.table){
    const first=c.refs?.flat().find(Boolean);
    const t=first&&tables[first[0]];
    const time=c.type==='line'&&c.labels.every(x=>/^\d{4}(?:년|-\d\d)?$/.test(x));
    const money=c.unit==='백만원';
    const caption=c.title.replace(/ 비교$/,'');
    if(time){
      const range=asPeriod(c.labels[0])+'–'+asPeriod(c.labels.at(-1))+(asPeriod(c.labels[0]).length===4?'년':'');
      const field={title:'기사 제목',content:'기사 본문',all:'제목·본문'}[t?.spec.field];
      const news=t?.op==='news_counts';
      out.scope=[range,news&&field?field+' 일치':'',money?'재무표 기준':'',c.display.unit?'단위 '+c.display.unit:''].filter(Boolean).join(' · ');
      if(money&&t?.keys?.includes('statement_period'))out.basis='이전 연도 수치는 기준 재무표의 비교 금액이며 개별 공시와 별도로 대조하지 않았습니다.';
      if(c.partial)out.basis='뉴스 수록 최종일 '+c.partial+' · 마지막 구간은 누계이며 증감 계산에서 제외했습니다.';
      if(plain||out.texts.some(x=>x.title==='조건부 전망')){
        out.title=(news&&c.series.length>1?'키워드별 ':money&&c.series.length>1?'기업별 ':'')+caption+' 추이'+
          (out.texts.some(x=>x.title==='조건부 전망')?'와 전망':'');
      }
      out.comparison=comparePeriods(c);
      if(!out.comparison&&c.partial&&plain&&out.charts.length===1){
        out.answer='마지막 기간의 수록분은 '+c.partial+' 기준입니다. 비교할 연속된 전체 기간이 부족합니다.';
        out.metrics=[];
        out.findings=[];
      }
      if(out.comparison&&plain&&out.charts.length===1&&c.series.length<=3){
        out.answer=trendHeadline(c,out.comparison);
        out.metrics=[];
        out.findings=[];
      }
      if(out.comparison&&out.synthesis){
        out.metrics=[];
        out.findings=out.findings.filter(([title])=>title!==t?.columns[first[2]]);
      }
    }
  }
  if(out.comparison&&c.series.length===1){
    // Keep previous changes available without repeating the comparison above the chart.
    const deltas=out.texts.find(t=>t.title==='직전 연도 대비');
    if(deltas&&deltas.value.split('\n').every(line=>line.includes(c.series[0].name))){
      out.notes.push(deltas.value);
      out.texts=out.texts.filter(t=>t!==deltas);
    }
  }
  if(out.comparison)out.notes.push('증감과 증감률은 반올림 전 수치로 계산했습니다. 기준값이 0 이하이거나 누락된 경우 증감률을 표시하지 않습니다.');
  out.texts=out.texts.filter(t=>t.value.trim()!==out.answer?.trim());
  return out;
}
