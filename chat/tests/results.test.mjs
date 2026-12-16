import test from 'node:test';
import assert from 'node:assert/strict';
import {analyze} from '../web/insights.mjs';

const metricsTable=(step,keys,rows)=>({kind:'table',title:'기간별 자료',step,keys,columns:keys,rows,rowCount:rows.length});

test('independent keyword queries align by calendar year and preserve gaps and zero',async()=>{
  const plan=['풍력','태양광'].map(term=>({op:'news_counts',term,by:'year'}));
  const answer={state:'complete',plan,blocks:[
    metricsTable(1,['period','count'],[['2022',3],['2021',0]]),
    metricsTable(2,['period','count'],[['2023',7],['2022',2]])]};
  const d=analyze('분야별 기사 수',answer,'base');
  assert.equal(d.charts.length,1);
  assert.deepEqual(d.charts[0].labels,['2021년','2022년','2023년']);
  assert.deepEqual(d.charts[0].series,[{name:'풍력',values:[0,3,null]},{name:'태양광',values:[null,2,7]}]);
  const html=await report('분야별 기사 수',answer,'base');
  assert.ok(html.includes('풍력')&&html.includes('태양광'));
});
test('document matches use source totals, not list lengths, and separate document types',()=>{
  const plan=['news','papers'].flatMap(op=>['가','나'].map(term=>({op,term,limit:1})));
  const a={state:'complete',plan,trace:plan.map((s,i)=>({args:s,planStep:i+1,matched:100+i})),
    blocks:plan.map((s,i)=>metricsTable(i+1,['title'],[['제목']]))};
  const d=analyze('분야별 기사와 논문',a,'base');
  assert.deepEqual(d.charts.map(c=>c.series[0].values),[[100,101],[102,103]]);
  assert.deepEqual(d.charts.map(c=>c.unit),['건','편']);
  assert.deepEqual(d.charts[0].labels,['가','나']);
});
test('corporate documents use the pre-limit count for each linked company',()=>{
  const a={state:'complete',plan:[{op:'business'},{op:'patents',from:1,limit:1}],
    blocks:[metricsTable(2,['company','title'],[['파랑','가'],['하늘','나']])],
    trace:['파랑','하늘'].map((company,i)=>({planStep:2,documentTotals:[{company,matched:30+i,years:[2021,2024]}]}))};
  const [chart]=analyze('문서 비교',a,'base').charts;
  assert.deepEqual(chart.labels,['파랑','하늘']);
  assert.deepEqual(chart.series[0].values,[30,31]);
  assert.match(chart.title,/2021~2024/);
});
test('comparison on a saved table preserves the original search label',()=>{
  const a={state:'complete',plan:[{op:'previous'},{op:'rollup',from:1,by:'year'},
    {op:'papers',term:'수력'},{op:'rollup',from:3,by:'year'}],blocks:[
    {...metricsTable(2,['year','count'],[[2021,15],[2022,23]]),documentSource:'papers',searchTerm:'풍력'},
    {...metricsTable(4,['year','count'],[[2021,4],[2022,6]]),documentSource:'papers',searchTerm:'수력'}]};
  const [chart]=analyze('검색어 비교',a,'base').charts;
  assert.deepEqual(chart.series.map(s=>s.name),['풍력','수력']);
  assert.equal(chart.unit,'편');
});
test('keep company charts beyond eight series and export all metric groups',async()=>{
  const rows=Array.from({length:10},(_,i)=>[2022,2023].map(y=>['회사'+i,y,'2',i+y,10*i,5+i])).flat();
  const a={state:'complete',plan:[{op:'business'}],blocks:[metricsTable(1,['company','year','size_code','sales','employees','patent_total'],rows)]};
  const d=analyze('비교',a,'base');
  assert.deepEqual(d.charts.map(c=>c.series.length),[8,2,8,2,8,2]);
  assert.equal(d.charts[1].series[1].name,'회사9');
  assert.equal((await report('비교',a,'base')).match(/<figure>/g).length,6);
});
test('analysis output and sparse citation numbers survive report export',async()=>{
  const a={state:'complete',plan:[],blocks:[{kind:'text',title:'종합 판단',value:'관측 결과 [3]'},
    {...metricsTable(0,['title','excerpt'],[['[3] 검증 원문','선별 문장']]),citations:true}]};
  const d=analyze('질문',a,'base');
  assert.equal(d.answer,'관측 결과 [3]');
  assert.equal(d.sources[0].ref,3);
  assert.ok((await report('질문',a,'base')).includes('[3] 검증 원문'));
});

test('company comparison uses same-year rates and never ranks unresolved amounts',()=>{
  const keys=['company','size_code','year','employees','tech_ratio','patent_total','raw_sales'];
  const table={kind:'table',title:'기업 지표',keys,columns:keys,step:1,rowCount:2,
    rows:[['가','0',2021,500,25,10,'1,000'],['나','1',2021,2000,20,15,'2,000']]};
  const doc={state:'complete',plan:[{op:'business'}],blocks:[table]};
  const result=analyze('기업 비교',doc,'base');
  assert.match(result.answer,/가 20건, 나 7.5건/);
  assert.ok(result.findings.some(([,s])=>s.includes('5%p')));
  assert.ok(result.charts.every(chart=>!chart.title.includes('raw_sales')));
  table.rows[1][3]=null;
  assert.doesNotMatch(analyze('기업 비교',doc,'base').answer,/1,000명당/);
});
import {completeTables,report} from '../web/export.mjs';
import {dialogueState,dialogueForQuestion} from '../web/dialogue.mjs';
import {respond} from '../bridge/workflows.mjs';

test('automatic and explicitly selected analysis never bleed into an unrelated query',async()=>{
  const key='a'.repeat(32);
  const t={kind:'alpha',answer:{model:'base',state:'complete',reportKey:key}};
  const state=dialogueState([t,{kind:'alpha',question:'그 결과의 평균',answer:{model:'base',state:'needs_input'}}],'base');
  assert.equal(dialogueForQuestion('연도별로 집계해줘',state).reportKey,key);
  assert.equal(dialogueForQuestion('평균 피인용 수는?',state).reportKey,key);
  assert.equal(dialogueForQuestion('화면에 표시된 논문만 평균 피인용 수는?',state).reportKey,key);
  assert.equal(dialogueForQuestion('자동차 논문 평균 피인용 수',state).reportKey,undefined);
  assert.equal(dialogueForQuestion('새 질문 뉴스', {...state,selected:true}).reportKey,undefined);
  const mcp={call:async(_,input)=>({...input,sourceMode:'local'})};
  const answer=await respond(mcp,{kind:'alpha',dialogue:{reportKey:key,selected:true},question:'추가 비교',compareTerm:'풍력'});
  assert.equal(answer.context,key);assert.equal(answer.compare_term,'풍력');
});
test('full rows are reloaded only for a truncated table and must retain the original schema',async()=>{
  const b={title:'조회',kind:'table',rowCount:2,keys:['year'],rows:[[2020]],reportKey:'x'};
  const full=await completeTables({blocks:[b]},async()=>({keys:b.keys,rows:[[2020],[2021]]}));
  assert.equal(full.blocks[0].rows.length,2);assert.equal(b.rows.length,1);
  await assert.rejects(completeTables({blocks:[b]},async()=>({keys:['count'],rows:[[1],[2]]})));
});
test('threshold, selection, comparison and escaped source contents go to the same report',async()=>{
  const keys=['year','left','right','left_count','right_count','gap'];
  const table=(step,rows)=>({kind:'table',keys,columns:keys,rows,step,rowCount:rows.length,title:'자료'});
  const rows=[[2022,'A','B',90,40,50],[2023,'A','B',115,40,75],[2024,'A','B',150,35,115]];
  const a={state:'complete',plan:[{op:'gap'},{op:'filter',from:1,key:'gap',value:60,cmp:'ge'},{op:'rank',from:2,key:'gap',order:'asc'}],
    blocks:[table(1,rows),table(2,rows.slice(1)),{...table(3,[[...rows[1],1]]),keys:[...keys,'rank']}]};
  const d=analyze('비교',a,'base');
  assert.equal(d.charts.length,2);assert.deepEqual(d.charts[0].highlight,['2023년']);
  assert.match(d.findings.map(x=>x.join(' ')).join(' '),/40건 벌어졌다/);
  const html=await report('<script>alert(1)</script>',a,'base');
  assert.match(html,/결과 해석/);assert.ok(!html.includes('<script>'));assert.match(html,/<svg/);
});
