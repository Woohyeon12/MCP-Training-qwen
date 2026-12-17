/** Shared, auditable findings for the HTML report, charts and workbook. */
import {excerpt,publicLink,prepareReport} from './presentation.mjs';
const numeric=Number.isFinite;
function cell(t,row,key){
  const col=t.keys?.indexOf(key)??-1;
  return col>=0&&row>=0?[t.tableIndex,row,col]:null;
}
const fmt=n=>numeric(n)?n.toLocaleString('ko-KR',{maximumFractionDigits:4}):'미확인';
const change=n=>n===0?'변동 없음':fmt(Math.abs(n))+'건 '+(n>0?'증가':'감소');
const signed=n=>n>0?'+'+fmt(n):fmt(n);
const records=b=>b.rows.map(row=>Object.fromEntries((b.keys||b.columns).map((k,i)=>[k,row[i]])));
const clean=s=>String(s||'').replace(/^\[\d+\]\s*/,'').trim();
const oneLine=s=>String(s||'').replace(/\s+/g,' ').trim();
const numSort=(a,b)=>String(a).localeCompare(String(b),'ko',{numeric:true});
const where={ge:'이상',gt:'초과',le:'이하',lt:'미만',eq:'일치'};
function sources(blocks){
  const seen=new Set(),items=[];
  const proof=blocks.filter(b=>b.kind==='table'&&b.keys?.includes('excerpt'));
  const tables=proof.length?proof:blocks.filter(b=>b.kind==='table'&&b.keys?.includes('title'));
  for(const b of tables){
    for(const [i,r] of records(b).entries()){
      const title=clean(r.title),url=publicLink(b.rowLinks?.[i]||r.url);
      const id=r.cn||r.number||r.uid||url||title;
      const ref=b.citations?Number(/^\[(\d+)\]/.exec(r['근거']||r.title)?.[1]):null;
      const key=ref?'ref:'+ref:id;
      if(!title||seen.has(key))continue;
      seen.add(key);
      const media=r.media?.split(';')[0],date=r.date;
      items.push({title,url,media,date,ref:ref||items.length+1,by:[media,r.date||r.year,r.cn||r.number].filter(Boolean).join(' · '),excerpt:excerpt(r.excerpt||'')});
    }
  }
  return items;
}

function gapReview(out,table,tables){
  const raw=records(table),rows=[...raw].sort((a,b)=>a.year-b.year);
  const cells=key=>rows.map(r=>cell(table,raw.indexOf(r),key));
  const base=rows[0];
  if(!base||rows.some(r=>!numeric(r.gap)||!numeric(r.left_count)||!numeric(r.right_count)||
      r.left!==base.left||r.right!==base.right||Math.abs(r.left_count-r.right_count)!==r.gap))return;
  const filter=tables.find(b=>b.op==='filter'&&b.spec.from===table.step&&b.spec.key==='gap');
  const candidates=filter?records(filter):rows;
  const rank=tables.find(b=>b.op==='rank'&&b.spec.from===(filter||table).step&&b.spec.key==='gap');
  const selected=rank?records(rank).filter(r=>r.rank===1):[];
  const years=selected.map(r=>r.year);
  const rule=filter&&where[filter.spec.cmp]?fmt(filter.spec.value)+'건 '+where[filter.spec.cmp]:'';
  const first=rows[0],last=rows.at(-1),ref=selected[0];
  const span=first.year===last.year?first.year+'년':first.year+'~'+last.year+'년';
  out.title=base.left+'·'+base.right+' 특허 출원 격차';
  out.scope=[span,rule?'절대 차이 '+rule:'연도별 절대 차이'].join(' · ');
  const selectedYears=years.map(y=>y+'년').join('·');
  const direction=rank?.spec.order==='asc'?'작은':'큰';
  if(ref){
    out.answer=(rule?'조건을 충족한 '+candidates.length+'개 연도 중 ':'')+'격차가 가장 '+direction+' 해는 '+selectedYears+'이다. '+
      (years.length===1?ref.left+' '+fmt(ref.left_count)+'건, '+ref.right+' '+fmt(ref.right_count)+'건으로 ':'')+fmt(ref.gap)+'건 차이가 났다.';
    out.metrics=[['선정 연도',selectedYears],['출원 격차',fmt(ref.gap)+'건'],['비교 대상',candidates.length+' / '+rows.length+'개 연도']];
  }else{
    out.answer=span+'의 출원 격차는 최소 '+fmt(Math.min(...rows.map(r=>r.gap)))+'건, 최대 '+fmt(Math.max(...rows.map(r=>r.gap)))+'건이었다.';
  }
  if(rule&&candidates.length&&candidates.length<rows.length){
    const closest=candidates.reduce((a,b)=>Math.abs(b.gap-filter.spec.value)<Math.abs(a.gap-filter.spec.value)?b:a);
    const prev=rows.find(r=>r.year===closest.year-1);
    const newly=prev&&!candidates.some(x=>x.year===prev.year);
    const offset=closest.gap-filter.spec.value;
    out.findings.push(['기준선과의 거리',(newly?prev.year+'년에는 '+fmt(prev.gap)+'건 차이였다. ':'')+
      closest.year+'년 격차는 '+fmt(closest.gap)+'건으로 '+(offset?'기준선보다 '+fmt(Math.abs(offset))+'건 '+(offset>0?'높았다.':'낮았다.'):'기준선과 일치했다.')]);
  }
  if(rows.length>1){
    const i=ref?rows.findIndex(r=>r.year===ref.year):-1;
    const b=rows[i>=0&&i<rows.length-1?i+1:rows.length-1],a=rows[rows.indexOf(b)-1];
    const delta=b.gap-a.gap;
    const parts=[[a.left,b.left_count-a.left_count],[a.right,b.right_count-a.right_count]].sort((x,y)=>Math.abs(y[1])-Math.abs(x[1]));
    const share=delta!==0&&Math.abs(parts[0][1])+Math.abs(parts[1][1])===Math.abs(delta)
      ?' 전체 변화량 중 '+parts[0][0]+'의 출원 수 변동이 차지한 비중은 '+(100*Math.abs(parts[0][1]/delta)).toFixed(1)+'%다.':'';
    out.findings.push(['격차 변동의 구성',a.year+'년 대비 '+b.year+'년 출원 수는 '+parts.map(([name,d])=>name+' '+change(d)).join(', ')+'로 집계됐다. 두 회사의 절대 차이는 '+(delta?fmt(Math.abs(delta))+'건 '+(delta>0?'벌어졌다.':'좁혀졌다.'):'같았다.')+share]);
  }
  if(ref&&years.length===1&&filter?.spec.cmp==='ge'&&rank.spec.order==='asc'){
    const others=candidates.filter(r=>r.gap>ref.gap).sort((x,y)=>x.gap-y.gap);
    if(others.length&&Number.isInteger(ref.gap)){
      const alternative=others.filter(r=>r.gap===others[0].gap).map(r=>r.year+'년').join('·');
      out.findings.push(['기준을 바꾸면','최소 격차를 '+fmt(ref.gap+1)+'건으로 높이면 '+ref.year+'년이 제외되고 '+alternative+'이 선택된다.']);
    }
  }
  out.table={columns:['연도',base.left,base.right,'절대 차이','판정'],rows:rows.map(r=>[r.year,r.left_count,r.right_count,r.gap,years.includes(r.year)?'선정':candidates.some(c=>c.year===r.year)?'조건 충족': '조건 제외'])};
  if(!filter&&!rank){out.table.columns.pop();out.table.rows.forEach(r=>r.pop());}
  const labels=rows.map(r=>r.year+'년');
  out.charts.push({title:'연도별 출원 격차',refs:[cells('gap')],labels,unit:'건',series:[{name:'절대 차이',values:rows.map(r=>r.gap)}],
    highlight:years.map(y=>y+'년'),threshold:rule?filter.spec.value:null},
    {title:'기업별 특허 출원 추이',refs:[cells('left_count'),cells('right_count')],labels,unit:'건',type:'line',series:[{name:base.left,values:rows.map(r=>r.left_count)},{name:base.right,values:rows.map(r=>r.right_count)}]});
}

const businessUnits={sales:'백만원',op_profit:'백만원',net_profit:'백만원',rnd:'백만원',margin:'%',
  equity:'백만원',liabilities:'백만원',current_assets:'백만원',current_debt:'백만원',
  employees:'명',tech_staff:'명',tech_ratio:'%',advanced_staff:'명',avg_staff:'명',
  patent_total:'건',news_total:'건',paper_total:'편',designs:'건',developments:'건',transfers:'건',products:'건',
  new_tech:'건',new_product:'건'};

function companyReview(out,t){
  const rows=records(t);
  if(!rows.length||t.rowCount>rows.length||rows.length>4||new Set(rows.map(r=>r.year)).size!==1)return;
  const companies=rows.map(r=>r.company).join(' · ');
  out.title=(rows[0].year?rows[0].year+'년 ':'')+companies+' 기업 지표';
  if(!rows.every(r=>numeric(r.employees)&&r.employees>0&&numeric(r.patent_total)))return;
  const perPerson=rows.map(r=>({label:r.company,n:1000*r.patent_total/r.employees}));
  const description=perPerson.map(r=>r.label+' '+fmt(+r.n.toFixed(2))+'건').join(', ');
  out.answer='직원 1,000명당 특허 출원 수는 '+description+'으로 집계됐다.';
  out.metrics=perPerson.map(r=>[r.label+' · 직원 1,000명당 출원',fmt(+r.n.toFixed(2))+'건']);
  out.findings.unshift(['규모를 고려한 비교','같은 해 기업별 출원 수를 직원 수로 나눈 뒤 1,000을 곱했다. 출원마다 기술 가치가 다르고 공동 출원도 포함되므로 이 값만으로 연구 생산성을 판단하기 어렵다.']);
  out.charts.sort((a,b)=>Number(/특허 출원|기술직 비중/.test(b.title))-Number(/특허 출원|기술직 비중/.test(a.title)));
}

// Align subject/period pairs even when each query produced its own table. Never
// turn an absent period into zero or compare articles with patents or papers.
function comparisons(out,tables,trace){
  const groups=new Map(),used=new Map(),sources=new Map();
  const units={news:'건',news_counts:'건',papers:'편',paper_count:'편',patents:'건',patent_count:'건',filings:'건'};
  const names={news:'뉴스',news_counts:'기사',papers:'논문',paper_count:'논문',patents:'특허',patent_count:'특허',filings:'특허 출원',business:'기업'};
  function append(id,title,unit,subject,period,value,t,key,ri){
    if(!subject||(!numeric(value)&&value!=null))return;
    if(!groups.has(id))groups.set(id,{title,unit,points:new Map(),refs:new Map(),tables:new Map()});
    const g=groups.get(id);
    if(!g.points.has(subject))g.points.set(subject,new Map());
    const pts=g.points.get(subject);
    if(pts.has(period)&&pts.get(period)!==value)g.conflict=true;
    pts.set(period,value??null);
    if(!g.refs.has(subject))g.refs.set(subject,new Map());
    g.refs.get(subject).set(period,cell(t,ri,key));
    g.tables.set(t,key);
  }
  for(const t of tables){
    const s=t.spec, parent=sources.get(s.from), info=s.term?s:parent||s;
    sources.set(t.step,info);
    if(!t.step||t.rowCount>t.rows.length||!t.keys||t.keys.includes('right_count'))continue;
    const hits=trace.filter(x=>x.planStep===t.step&&!x.error);
    const kind=t.documentSource||(['news_counts','filings','business'].includes(s.op)?s.op:info.op);
    if(['news','papers','patents'].includes(s.op)){
      for(const hit of hits){
        const title=hit.args?.term||s.term;
        const {field,years,months,window,year_set}=hit.args||s;
        const scope=JSON.stringify([s.op,field,years,months,window,year_set]);
        if(title&&numeric(hit.matched))append('matched:'+scope,names[s.op]+' 검색 일치',units[s.op],title,'',hit.matched,t,'matched');
        for(const doc of hit.documentTotals||[]){
          const span=[...new Set(doc.years||[])].join('~');
          append('linked:'+s.op+':'+span,'기업별 '+names[s.op]+' 문서 수',units[s.op],doc.company,span,doc.matched,t,'matched');
        }
      }
      continue;
    }
    if(s.op==='total_gap'){
      for(const [ri,row] of records(t).entries()){
        for(const side of ['left','right']){
          append('total:'+t.step,'기업별 누적 출원',units.filings,row[side],'',row[side+'_sum'],t,side+'_sum',ri);
        }
      }
      continue;
    }
    const subject=t.searchTerm||info.term||info.group||(info.names?.length===1?info.names[0]:'')||hits.find(h=>h.args?.term)?.args.term;
    const rows=records(t);
    const keys=['count','delta','rate','share','mean','sum','value',...Object.keys(businessUnits)];
    for(const key of keys.filter(k=>t.keys.includes(k))){
      const unit=businessUnits[key]??(['rate','share'].includes(key)?'%':(s.key==='citations'?'회':units[kind]||''));
      const label=t.columns[t.keys.indexOf(key)];
      const title=businessUnits[key]?label:kind==='news_counts'&&key==='count'?'기사 수':(names[kind]||t.title.split(' · ')[0])+' · '+label;
      for(const [ri,r] of rows.entries()){
        const target=r.company||r.term||r.subject||r.grp||r.query||r.keyword||subject;
        const when=String(r.period??r.year??r.date??'');
        // Do not merge aggregates with per-document values or different date granularities.
        const grain=/^\d{4}$/.test(when)?'year':/^\d{4}-\d{2}$/.test(when)?'month':when?'date':'total';
        const id=JSON.stringify([s.op,kind,s.key,t.searchField||info.field,grain,key,unit,s.by]);
        append(id,title,unit,target,when,r[key],t,key,ri);
      }
    }
  }
  const drawn=new Set();
  for(const g of groups.values()){
    if(g.conflict||g.points.size<2)continue;
    if(g.points.size>240){out.notes.push(g.title+'의 비교 대상이 240개를 넘어 원자료 표로 표시했습니다.');continue;}
    const names=[...g.points.keys()];
    const dates=[...new Set([...g.points.values()].flatMap(p=>[...p.keys()]))].sort(numSort);
    if(!dates.length||dates.length>240||![...g.points.values()].some(p=>[...p.values()].some(numeric)))continue;
    for(const [t,key] of g.tables){
      if(!used.has(t))used.set(t,new Set());
      used.get(t).add(key);
    }
    const tick=d=>/^\d{4}$/.test(d)?d+'년':d;
    const charts=[];
    if(dates.length===1){
      const label=tick(dates[0]);
      for(let i=0;i<names.length;i+=12){
        const batch=names.slice(i,i+12);
        const suffix=names.length>12?' ('+(i+1)+'–'+(i+batch.length)+'/'+names.length+')':'';
        charts.push({title:(label?label+' · ':'')+g.title+' 비교'+suffix,type:'bar',unit:g.unit,labels:batch,
          refs:[batch.map(n=>g.refs.get(n).get(dates[0]))],
          series:[{name:g.title,values:batch.map(n=>g.points.get(n).get(dates[0])??null)}]});
      }
    }else{
      for(let i=0;i<names.length;i+=8){
        const batch=names.slice(i,i+8);
        const suffix=names.length>8?' ('+(i+1)+'–'+(i+batch.length)+'/'+names.length+')':'';
        charts.push({title:g.title+' 비교'+suffix,type:'line',unit:g.unit,labels:dates.map(tick),
          refs:batch.map(n=>dates.map(d=>g.refs.get(n).get(d))),
          series:batch.map(name=>({name,values:dates.map(d=>g.points.get(name).get(d)??null)}))});
      }
    }
    for(const chart of charts){
      const sig=JSON.stringify([chart.title,chart.labels,chart.unit,chart.series]);
      if(!drawn.has(sig)){drawn.add(sig);out.charts.push(chart);}
    }
  }
  return used;
}

function addMetrics(out,tables,used){
  const seen=new Set();
  for(const t of [...tables].reverse()){
    if(t.rowCount>t.rows.length)continue;
    if(t.op==='join'&&used.has(tables.find(p=>p.step===t.spec.from))&&used.has(tables.find(p=>p.step===t.spec.right)))continue;
    const rows=records(t),keys=t.keys||[],base=rows[0];
    if(!base)continue;
    const corporate=keys.includes('size_code');
    const singleYear=corporate&&new Set(rows.map(r=>r.year)).size===1;
    const period=keys.includes('period')?'period':keys.includes('year')&&!singleYear?'year':null;
    const category=period||['company','media','sector','title','ipc','grp','date'].find(k=>keys.includes(k));
    if(!out.metrics.length&&numeric(base.n)&&numeric(base.mean)&&rows.length===1){
      const cites=t.spec.key==='citations';
      out.metrics=[['값이 있는 자료',fmt(base.n)+(cites?'편':'건')],[cites?'평균 피인용':'평균',fmt(base.mean)+(cites?'회':'')],['중앙값',fmt(base.median)]];
      out.answer=(cites?'피인용 수':'관측값')+'가 확인된 '+fmt(base.n)+(cites?'편':'건')+'의 합계는 '+fmt(base.sum)+', 평균은 '+fmt(base.mean)+'이다.';
      if(base.mean!==base.median)out.findings.push(['평균과 중앙값','평균은 중앙값보다 '+fmt(Math.abs(base.mean-base.median))+' '+(base.mean>base.median?'높다.':'낮다.')+' 관측 범위는 '+fmt(base.min)+'~'+fmt(base.max)+'이다.']);
    }
    if(!category||rows.length<2||t.op==='previous'&&tables.some(b=>b.op==='rollup'))continue;
    const measures=['count','right_count','delta','rate','share','mean','value','citations','score','sum',...Object.keys(businessUnits)].filter(k=>keys.includes(k)&&rows.some(r=>numeric(r[k])));
    const group=period&&['company','term'].find(k=>keys.includes(k)&&new Set(rows.map(r=>r[k])).size>1);
    const categories=[...new Set(rows.map(r=>r[category]))];
    if(period)categories.sort(numSort);
    if(categories.length<2||categories.length>240||categories.some(x=>x==null))continue;
    for(const key of measures){
      const groups=group?[...new Set(rows.map(r=>r[group]))]:[''];
      if(groups.length>8)continue;
      const refs=[];
      const sets=groups.map(g=>{
        const part=group?rows.filter(r=>r[group]===g):rows;
        const map=new Map(part.map(r=>[r[category],r]));
        if(map.size!==part.length)return null;
        refs.push(categories.map(x=>cell(t,rows.indexOf(map.get(x)),key)));
        const subject=period&&corporate?base.company:'';
        return {name:g||subject||t.columns[keys.indexOf(key)],values:categories.map(x=>map.get(x)?.[key]??null)};
      });
      if(sets.some(s=>!s))continue;
      const label=t.columns[keys.indexOf(key)];
      const name=corporate?(singleYear&&base.year?base.year+'년 ':'')+label:(t.title||'').split(' · ')[0]+' · '+label;
      const signature=JSON.stringify([key,categories,sets]);
      if(seen.has(signature))continue;
      seen.add(signature);
      const unit=businessUnits[key]??(['count','right_count','delta'].includes(key)?(t.documentSource==='papers'?'편':'건'):['rate','share'].includes(key)?'%':key==='citations'?'회':'');
      const labels=categories.map(x=>String(x)+(category==='year'?'년':''));
      const chart={title:name,labels,unit,refs,type:period&&key!=='delta'?'line':'bar',series:sets};
      if(key==='count'&&keys.includes('right_count')&&!group){
        refs.push(categories.map(x=>cell(t,rows.findIndex(r=>r[category]===x),'right_count')));
        chart.series.push({name:t.columns[keys.indexOf('right_count')],values:categories.map(x=>rows.find(r=>r[category]===x).right_count)});
      }else if(key==='right_count'&&keys.includes('count'))continue;
      if(!used.get(t)?.has(key))out.charts.push(chart);
      if(used.get(t)?.has(key)&&!singleYear||out.answer&&!corporate||sets.length!==1||t.documentSource&&['news','papers','patents'].includes(t.op))continue;
      const points=sets[0].values.flatMap((n,i)=>numeric(n)?[{label:labels[i],n}]:[]);
      if(points.length<2)continue;
      const hi=Math.max(...points.map(p=>p.n)),lo=Math.min(...points.map(p=>p.n));
      if(corporate&&singleYear&&points.length===2&&rows.length===2&&hi!==lo){
        const [a,b]=[...points].sort((x,y)=>y.n-x.n);
        const diff=fmt(hi-lo)+(unit==='%'?'%p':unit);
        out.findings.push([name,a.label+' '+fmt(hi)+unit+' · '+b.label+' '+fmt(lo)+unit+' · 격차 '+diff]);
      }
      if(out.answer||corporate&&(points.length<categories.length||hi===lo))continue;
      const best=points.filter(p=>p.n===hi),peak=best.length<=3?best.map(p=>p.label).join('·'):best.length+'개 구간';
      out.answer=name+'의 최댓값은 '+fmt(hi)+unit+'이며 '+peak+'에서 확인됐다.';
      out.metrics=[['최대',fmt(hi)+unit],['최소',fmt(lo)+unit],['차이',fmt(hi-lo)+(unit==='%'?'%p':unit)]];
      if(period){
        const start=points[0],end=points.at(-1);
        out.findings.push([corporate?name:'양 끝 기간 비교',start.label+' '+fmt(start.n)+unit+', '+end.label+' '+fmt(end.n)+unit+'로 두 시점의 차이는 '+signed(end.n-start.n)+(unit==='%'?'%p':unit)+'이다.']);
      }
      if(key==='count'&&lo>=0&&hi>0&&chart.series.length===1&&period){
        const sum=points.reduce((v,p)=>v+p.n,0);
        out.findings.push(['기간별 집중도','비교한 '+points.length+'개 기간 합계 '+fmt(sum)+unit+' 중 '+peak+'의 비중은 '+(hi*best.length/sum*100).toFixed(1)+'%다.']);
      }
    }
  }
}

export function analyze(question,a,model){
  const steps=a.plan||[],tables=a.blocks.filter(b=>b.kind==='table'&&b.rows?.length).map((b,tableIndex)=>{
    const spec=steps[b.step-1]||{};return {...b,spec,tableIndex,op:spec.op};
  });
  const narratives=a.blocks.filter(b=>b.kind==='text'&&!b.fold&&b.value);
  const out={question,model,title:'조회 결과 분석',scope:'PC 로컬 자료',answer:'',metrics:[],findings:[],charts:[],sources:sources(a.blocks),
    notes:a.blocks.filter(b=>b.kind==='text'&&b.fold).map(b=>b.value),warning:a.note||'',texts:narratives.map(({title,value})=>({title,value}))};
  const gap=tables.find(t=>t.op==='gap'&&(t.rowCount??t.rows.length)<=t.rows.length);
  if(gap){
    gapReview(out,gap,tables);
    if(out.table)out.texts=out.texts.filter(t=>!t.title.startsWith('출원 격차가 가장'));
  }
  {
    const candidates=out.charts.length?tables.filter(t=>t.step!==gap.spec.from&&!t.keys?.includes('right_count')):tables;
    const used=comparisons(out,candidates,a.trace||[]);
    addMetrics(out,candidates,used);
    if(used.size){
      out.notes.push('그래프의 빈 구간은 미확인 값이며 0과 구분합니다. 검색 일치 수는 조회 시 확인한 전체 일치 수입니다.');
      if(!out.answer&&!out.texts.length){
        const c=out.charts[0];
        if(c.series.length>1){
          const index=c.labels.findLastIndex((_,i)=>c.series.every(s=>numeric(s.values[i])));
          if(index>=0)out.answer=c.labels[index]+' 기준 '+c.title+' · '+c.series.map(s=>s.name+' '+fmt(s.values[index])+c.unit).join(', ');
        }else if(c.labels.length<=8)out.answer=c.title+' · '+c.labels.map((label,i)=>label+' '+(numeric(c.series[0].values[i])?fmt(c.series[0].values[i])+c.unit:'미확인')).join(', ');
      }
    }
  }
  const news=steps.find(s=>s.op==='news'&&s.term);
  if(news&&out.sources.length&&out.sources.every(s=>s.date&&s.media)){
    const trace=a.trace?.filter(t=>t.tool==='news'&&t.args?.term===news.term&&numeric(t.matched))||[];
    const dates=out.sources.map(s=>s.date).sort(),media=new Set(out.sources.map(s=>s.media));
    const single=trace.length===1&&steps.filter(s=>s.op==='news').length===1;
    const scope=single?(news.field==='content'?'본문':news.field==='all'?'제목 또는 본문':'제목')+'에 ‘'+news.term+'’가 들어간 '+fmt(trace[0].matched)+'건 중 ':'';
    const interval=dates[0]===dates.at(-1)?dates[0]:dates[0]+'~'+dates.at(-1);
    out.findings.push(['기사 해석 범위',scope+interval+'에 발행된 '+media.size+'개 매체의 기사 '+dates.length+'건을 검토했다. '+
      (gap?'이 시점의 업계 전망만으로 연간 출원 격차의 원인을 판단하기는 어렵다.':'같은 보도가 여러 곳에 실릴 수 있어 기사 수와 사건 수는 다를 수 있다.')] );
  }
  if(!out.answer&&out.texts.length)out.answer=oneLine(clean(out.texts[0].value.split('\n\n')[0]));
  if(!out.answer){
    const last=tables.at(-1),row=last&&records(last)[0];
    if(row&&last.rows.length===1&&numeric(row.count))out.answer=last.title.split(' · ')[0]+'는 '+fmt(row.count)+'건이다.';
    else out.answer=last?.title||a.heading;
  }
  if(!gap){
    const topic=new Set(steps.flatMap(s=>s.term?[s.term]:[])).size===1?steps.find(s=>s.term)?.term:'';
    const title=out.charts[0]?.title||out.texts[0]?.title||tables.at(-1)?.title;
    if(title)out.title=(topic&&!title.includes(topic)?topic+' · ':'')+title;
  }
  if(tables.at(-1)?.keys?.includes('size_code')&&!out.texts.length)companyReview(out,tables.at(-1));
  const conclusion=out.texts.find(t=>t.title==='종합 판단');
  if(conclusion){
    out.synthesis=true;
    out.answer=conclusion.value;
    out.texts=out.texts.filter(t=>t!==conclusion);
    out.title=question.length<=80?question:'종합 분석';
  }
  const sector=a.timing?.sector_report&&out.texts.find(t=>t.title==='기업별 보고서');
  if(sector){
    out.title=question.length<=80?question:steps[0].sector+' 기업별 보고서';
    out.answer=sector.value;
    out.texts=out.texts.filter(t=>t!==sector);
  }
  if(a.state!=='complete'&&!out.warning)out.warning='확인된 자료만 표시합니다. 일부 요청은 완료되지 않았습니다.';
  if(a.responseMode==='report'&&out.texts.length){
    out.title=a.heading;
    out.question=a.originalQuestion||question;
    out.answer=out.texts.shift().value;
    const dates=out.sources.map(s=>s.date).filter(d=>/^\d{4}-\d\d-\d\d$/.test(d)).sort();
    if(dates.length===out.sources.length&&dates.length)
      out.scope='인용 자료 기준 · '+(dates[0]===dates.at(-1)?dates[0]:dates[0]+' ~ '+dates.at(-1));
  }
  return prepareReport(out,a,tables);
}
