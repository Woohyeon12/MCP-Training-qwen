import test from 'node:test';
import assert from 'node:assert/strict';
import {articleItems,excerpt,previewTable,publicLink} from '../../web/presentation.mjs';
import {chartOptions} from '../../web/charts.mjs';
import {analyze} from '../../web/insights.mjs';
import {report} from '../../web/export.mjs';

const newsTable=()=>({
  kind:'table',title:'뉴스 · 5건',step:1,keys:['title','body','date','media','url'],
  columns:['제목','본문 발췌','일자','언론사','링크'],
  rows:Array.from({length:5},(_,n)=>['기사 '+n,'정책 동향\n'.repeat(250)+'마지막 원문','2025-07-03','경제','https://example.org/'+n])
});

test('news previews never change the reusable result or retain a hidden full article', async()=>{
  const b=newsTable();
  const saved=structuredClone(b);
  const items=articleItems(b);
  assert.equal(items[0].preview,('정책 동향 '.repeat(20)).slice(0,99).trimEnd()+'…');
  assert.ok(items[0].preview.endsWith('…'));
  assert.equal(items[4].url,'https://example.org/4');
  assert.equal(previewTable(b).rows[0][1],items[0].preview);
  assert.equal(excerpt('지표\n수치'),'지표 수치');
  assert.equal(Array.from(excerpt('🌿'.repeat(200))).length,100);
  const html=await report('정책 관련 기사',{state:'complete',blocks:[b],plan:[{op:'news',term:'정책'}]},'base');
  assert.match(html,/기사 5번/);
  assert.doesNotMatch(html,/마지막 원문/);
  assert.match(html,/https:\/\/example.org\/4/);
  assert.deepEqual(b,saved);
});

test('empty and unsafe article links are not clickable and cannot expose credentials',()=>{
  const b=newsTable();
  b.rows[0][4]='javascript:alert(1)';
  b.rows[0][1]=null;
  assert.equal(publicLink('https://name:password@example.org/x'),'');
  assert.equal(articleItems(b)[0].url,'');
  assert.equal(articleItems(b)[0].preview,'본문 미수록');
  const other={columns:['연도'],keys:['year'],rows:[[2023]]};
  assert.equal(previewTable(other),other);
});

function counts(rows,day){
  return {state:'complete',plan:[{op:'news_counts',term:'풍력',field:'title',by:'year'}],
    trace:[{tool:'news_counts',planStep:1,args:{term:'풍력',field:'title',reportKey:'private',body:'sensitive'}}],
    blocks:[{kind:'table',title:'기간별 기사 수',step:1,keys:['period','count'],columns:['기간','건수'],rows},
    {kind:'text',fold:true,title:'자료 범위',value:'뉴스 수록 최종일 '+day}]};
}

test('only consecutive complete periods feed the difference and rate',async()=>{
  const a=counts([['2026',300],['2024',100],['2025',120]],'2026-12-14');
  const d=analyze('풍력 기사 수',a,'base');
  assert.deepEqual(d.comparison.rows[0].slice(1),['100','120','+20','+20%','300']);
  assert.match(chartOptions(d.charts[0]).xAxis.data.at(-1),/누계/);
  assert.deepEqual(d.charts[0].refs,[[[0,1,1],[0,2,1],[0,0,1]]]);
  assert.doesNotMatch(await report('풍력 기사 수',a,'base'),/private|sensitive/);
  assert.equal(analyze('',counts([['2025',20],['2026',40]],'2026-08-15'),'').comparison,undefined);
  assert.equal(analyze('',counts([['2023',20],['2025',40]],'2025-12-31'),'').comparison,undefined);
  assert.equal(analyze('',counts([['2024',0],['2025',40]],'2025-12-31'),'').comparison.rows[0].at(-1),'—');
});

test('money is scaled consistently for display and remains linked to the original row',()=>{
  const b={kind:'table',title:'기업 지표',step:1,keys:['company','year','size_code','sales'],
    columns:['기업','연도','규모','매출액(환산 백만원)'],
    rows:[['가',2022,1,1e6],['나',2022,1,2e6],['가',2023,1,1.5e6],['나',2023,1,3e6]]};
  const d=analyze('매출',{state:'complete',plan:[{op:'business'}],blocks:[b]},'base');
  const c=d.charts[0];
  assert.equal(c.display.unit,'조원');
  assert.equal(c.series[1].values[0],2e6);
  assert.deepEqual(c.refs[1][0],[0,1,3]);
  assert.equal(chartOptions(c).series[0].label.formatter({value:1500000}),'1.50');
  assert.deepEqual(d.comparison.rows[0],['가','1.00','1.50','+0.50','+50%']);
});

test('a short synthesis remains the leading answer alongside derived comparisons',()=>{
  const a=counts([['2024',20],['2025',40]],'2025-12-31');
  a.blocks.unshift({kind:'text',title:'종합 판단',value:'요청한 검토 의견 [1]'});
  const d=analyze('비교 설명',a,'base');
  assert.equal(d.answer,'요청한 검토 의견 [1]');
  assert.equal(d.comparison.rows[0][4],'+100%');
});
