"""Create a Korean comparison and item-level browser from the verified frozen-output replay."""
from pathlib import Path
import json,gzip,hashlib,html,zipfile,collections,sys
from collections import Counter
D=Path(__file__).resolve().parent
def get(name):return json.loads((D/name).read_text(encoding='utf8'))
def sha(name):return hashlib.sha256((D/name).read_bytes()).hexdigest()
with gzip.open(D/'scores.json.gz','rt',encoding='utf8') as f:raw=json.load(f)
val=get('validation.json');meta=get('data/manifest.json')
assert raw['version']==val['version']
assert raw['scorer_sha']==val['scorer_sha']==sha('grade_v3.py')
assert raw['runner_sha']==sha('rescore.py')
assert raw['corrected_sha']==val['data_sha']==sha('data/test_private.jsonl')
assert all(sha('data/'+k)==v for k,v in meta['files'].items())
cases={c['id']:c for c in map(json.loads,(D/'data/test_private.jsonl').read_text(encoding='utf8').splitlines())}
changes={c['id']:c for c in get('data/changes.json')}
models={m['model']:m for m in raw['models']};assigned={n:{x['id']:x for x in m['items']} for n,m in models.items()}
alpha=assigned['alpha']
def label(k):
    if k=='alpha':return '알파 01'
    if k=='grpo_initial':return '초기 GRPO'
    if k.startswith('grpo_retry_'):return '재탐색 '+str(int(k[-2:]))+'주기'
    return '새 GRPO '+k.split('_')[-1]
def types(x):return {z['type'] for z in x['issues']}
def reasons(x):return {z['reason'] for z in x['issues']}
def calc(rows):
    n=len(rows);before=sum(x['old'] for x in rows);after=sum(x['new'] for x in rows)
    fixed=sum(x['new'] and not alpha[x['id']]['new'] for x in rows)
    lost=sum(not x['new'] and alpha[x['id']]['new'] for x in rows)
    base=sum(alpha[x['id']]['new'] for x in rows)
    dropped=[x for x in rows if x['old'] and not x['new']]
    assert after==base+fixed-lost and len(dropped)==before-after
    assert all(x['old']==(x['new'] or bool(x['issues']) and x['old']) for x in rows)
    return dict(n=n,original=before,regraded=after,regraded_pct=round(100*after/n,3),alpha_correct=base,delta=after-base,
      improved=fixed,regressed=lost,premature=sum(x['premature'] for x in rows),without_execution_errors=sum(x['new_strict'] for x in rows),
      also_passed_if_relax_no_lookup=sum(x['old'] and not x['new'] and reasons(x)<={'clarify_before_lookup','unsupported_proxy_lookup'} for x in rows),
      dropped=len(dropped),dropped_by_rule={t:sum(t in types(x) for x in dropped) for t in ('forbidden','duplicate','dependency')},
      dropped_by_reason=dict(Counter(t for x in dropped for t in reasons(x))),
      dropped_combinations=dict(Counter('+'.join(sorted(types(x))) for x in dropped)))
summary={'protocol':raw['version'],'utc':raw['utc'],'score_sha256':sha('scores.json.gz'),'data_sha256':raw['corrected_sha'],'source_panel_sha256':raw['original_sha'],
    'description':'기존 원문에 대한 저장 출력을 교정 기준으로 재판정했다. 행동 100건은 실행 제약만 확인했다. 새 질문 추론, 사용자 대상 답변 심사는 포함하지 않는다.',
    'constraints':'동일 도구와 기본값을 채운 동일 인수의 성공 호출 반복, 금지 범위, 선행 결과 관측 이전의 후속 호출을 불통과로 처리한다. 모호성 확인·미지원 과제의 무조회 조건을 완화하는 민감도를 별도 표시한다.',
    'control_tests':val,'models':{},'incomplete':raw['excluded_incomplete']}
for name,model in models.items():
    entries=assigned[name];p=[entries[uid] for uid in cases];lookup=[x for x in p if x['track']!='behavior'];gen=[x for x in entries.values() if x['track']=='policy']
    assert len(p)==500 and len(lookup)==400 and len([x for x in p if x['question_changed']])==19
    assert len(gen)==(1000 if model['full'] else 0)
    for uid in cases:
        assert entries[uid]['original_first_prompt_sha']==alpha[uid]['original_first_prompt_sha']
        assert entries[uid]['question_changed']==bool(changes.get(uid,{}).get('question_changed'))
    group={'practical500':p,'lookup400':lookup,'new300':[x for x in p if x['track']=='end_to_end'],
      'continuation100':[x for x in p if x['track']=='continuation'],'behavior_proxy100':[x for x in p if x['track']=='behavior'],
      'same_question481':[x for x in p if not x['question_changed']],'same_question_lookup381':[x for x in lookup if not x['question_changed']],
      'untouched461':[x for x in p if x['id'] not in changes],'changed39':[x for x in p if x['id'] in changes],
      'new_wording19':[x for x in p if x['question_changed']],'long_lookup48':[x for x in lookup if x['gold_count']>=7]}
    if gen:group.update(generated1000=gen,all1500=p+gen)
    summary['models'][name]=dict(label=label(name),**{k:v for k,v in model.items() if k not in ('model','items')},scores={k:calc(z) for k,z in group.items()})
assert summary['models']['alpha']['scores']['practical500']['original']==448
assert sum(v for k,v in val['controls'].items() if k.startswith('valid_'))==15
assert sum(v for k,v in val['controls'].items() if not k.startswith('valid_'))==81
(D/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
def esc(x):return html.escape(str(x))
def score(s,orig=False):
    v=s['original'] if orig else s['regraded']
    return f"{v:,}/{s['n']:,} ({v*100/s['n']:.2f}%)"
def table(head,rows):
    return '<div class="wrap"><table><thead><tr>'+''.join('<th>'+esc(s)+'</th>' for s in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in y)+'</tr>' for y in rows)+'</tbody></table></div>'
main=[];reasons_table=[];full=[];sens=[];paired=[]
for n,e in summary['models'].items():
    sc=e['scores'];p=sc['practical500'];l=sc['lookup400'];h=sc['behavior_proxy100'];t=sc['long_lookup48'];fixed=p['improved'];lost=p['regressed']
    main.append([e['label'],score(p,True),score(p),score(l),h['regraded'],f"{l['premature']}/400 ({l['premature']/4:.2f}%)"])
    paired.append([e['label'],f"+{fixed} / −{lost}" if n!='alpha' else '기준',f"{p['delta']:+d}",f"+{l['improved']} / −{l['regressed']}" if n!='alpha' else '기준',score(t),f"{t['premature']}/48"])
    counts=p['dropped_by_rule']
    reasons_table.append([e['label'],p['dropped'],counts['forbidden'],counts['duplicate'],counts['dependency'],p['regraded']+p['also_passed_if_relax_no_lookup']])
    sens.append([e['label'],score(sc['untouched461']),score(sc['same_question481']),score(sc['same_question_lookup381']),score(sc['new_wording19'])])
    if e['full']:full.append([e['label'],score(sc['generated1000']),score(sc['all1500'],True),score(sc['all1500']),f"{sc['all1500']['delta']:+d}"])
    else:full.append([e['label'],'미집계','미집계','미집계','—'])
    print(n,main[-1],paired[-1],reasons_table[-1],full[-1])
def reduced(x):
    return {k:x[k] for k in ('old','new','premature','flags','missing','issues','calls','execution_errors')}
items=[]
for uid,c in cases.items():
    change=changes.get(uid)
    items.append(dict(id=uid,question=c['question'],track=c['track'],goal=c['goal'],change=change,
        rubric=c['behavior_rubric'],facts=c['reference_facts'],gold=[{k:g[k] for k in ['id','name','arguments','dependencies']} for g in c['gold_calls']],
        history=[{k:g[k] for k in ['id','name','arguments']} for g in c['initial_observations']],
        scores={n:reduced(arr[uid]) for n,arr in assigned.items()}))
def inline(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c').replace('&',r'\u0026')
labels={n:label(n) for n in models}
stats=summary['models'];A=stats['alpha']['scores'];R=stats['grpo_retry_03']['scores']
assert A['practical500']['regraded']==337 and R['practical500']['regraded']==336
assert A['lookup400']['regraded']==304 and R['lookup400']['regraded']==305
assert A['long_lookup48']['regraded']==12 and R['long_lookup48']['regraded']==15
assert (A['practical500']['dropped'],A['lookup400']['dropped'],A['behavior_proxy100']['dropped'])==(111,45,66)
assert A['practical500']['dropped_by_rule']=={'forbidden':86,'duplicate':30,'dependency':11}
assert all(stats[n]['scores']['new_wording19']['regraded']==9 for n in models)
stamp=raw['utc'][:19].replace('T',' ')
page="""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>KTL · 실전형 MCP 교정 및 재채점</title>
<style>
:root{--navy:#122d42;--green:#096558;--ink:#183244;--muted:#476477;--edge:#d7e2e8;--alert:#9f421e}*{box-sizing:border-box}body{margin:0;font:15px/1.7 "Malgun Gothic",sans-serif;color:var(--ink);background:#f1f5f7;word-break:keep-all;overflow-wrap:anywhere}main{max-width:1190px;margin:auto;padding:24px 23px 65px}header,section{padding:23px 27px;border-radius:13px;margin:14px 0}header{background:var(--navy);color:white}header .eyebrow{font-size:12px;font-weight:bold;color:#90e4d1;letter-spacing:1.1px}header p{color:#d7e9f1;margin-bottom:0}h1,h2,h3,p{margin:0 0 10px}h1{font-size:29px;line-height:1.4;margin-top:6px}h2{font-size:20px;letter-spacing:-.4px}h3{font-size:16px;margin:12px 0 5px}b{color:var(--green)}section,.tile{background:white;border:1px solid var(--edge)}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.tile{padding:15px 21px;border-radius:12px}.tile strong{display:block;font-size:25px;color:var(--green);line-height:1.6}.muted,.tile p,footer{font-size:13px;color:var(--muted);margin:6px 0}.wrap{overflow-x:auto;margin:10px 0 12px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px;text-align:right;white-space:nowrap}th,td{padding:9px 11px;border-bottom:1px solid #e2eaee}th{font-size:13px;color:#39576d;background:#eff4f8}th:first-child,td:first-child{text-align:left}tbody tr:first-child{background:#e5f5ee;font-weight:bold}tbody tr:nth-child(5){background:#f0f5fc}tr:hover{outline:1px solid #a3c4d2}.two{display:grid;grid-template-columns:1fr 1fr;gap:17px}.two>div{min-width:0}ul{margin:0 0 8px;padding-left:19px}li{padding:3px 0}.notice{background:#fff4e7;color:#813717;border-left:3px solid #d77440;padding:10px 14px;margin:10px 0;border-radius:4px}code{font:13px Consolas,monospace}pre{font:13px/1.6 Consolas,"Malgun Gothic",monospace;white-space:pre-wrap;word-break:break-word;padding:9px 12px;background:#f1f5f7;border-radius:5px;margin:5px 0}.actions{display:flex;flex-wrap:wrap;gap:7px;margin:12px 0;align-items:center}button,input,select{font:inherit;padding:6px 10px;border:1px solid #aabfc9;border-radius:6px;background:white;color:var(--ink);max-width:100%;cursor:pointer}input{flex:1;min-width:150px;cursor:text}button:hover{background:var(--green);color:white}button:disabled{opacity:.42}summary{cursor:pointer;font-weight:bold}details.item{background:#fff;padding:12px 15px;border-radius:8px;border:1px solid var(--edge);margin:8px 0}summary span{font-weight:400}span.label{background:#e3f4ee;color:var(--green);font-size:12px;border-radius:4px;padding:2px 6px;display:inline-block;margin:1px 2px}span.err{background:#fce8db;color:var(--alert)}.original{color:#586879;background:#f6f6f6;padding:10px 12px}.revised{background:#eaf6f3;padding:10px 12px}.jump{margin-left:auto}#explore{scroll-margin-top:15px}.center{justify-content:center}a{color:var(--green)}
@media(max-width:840px){.grid,.two{grid-template-columns:1fr}main{padding:11px}section,header{padding:15px}h1{font-size:23px}.tile{padding:11px 16px}.tile strong{font-size:21px}td,th{padding:7px}}
@media print{body{background:#fff;font-size:11px}main{padding:0}header{background:#fff;color:var(--ink)}header p,header .eyebrow{color:var(--ink)}#explore,button{display:none}section{break-inside:avoid;padding:9px}td,th{font-size:10px;padding:3px}.wrap{overflow:visible}}
</style></head><body><main>
<header><div class="eyebrow">KTL · QWEN3.5 35B · MCP &nbsp; / &nbsp; 2026.12.09</div>
<h1>실전형 500문항 교정과 저장 출력 재채점</h1>
<p>알파 01과 GRPO 후보의 동일 문항을 비교했다. 실전 조회에서 재탐색 3주기가 알파보다 한 건 더 맞혔다. 행동 문항의 실행 조건을 포함한 500건에서는 알파가 한 건 앞섰다.</p></header>
<div class="grid"><div class="tile">교정 문항<strong>39 / 500</strong><p>질문 수정 19건과 선행관계 수정 21건 중 1건이 두 범주에 속한다. 나머지 461건은 원본과 같다.</p></div>
<div class="tile">조회 통과율 · 알파 → 재탐색 3주기<strong>76.00% → 76.25%</strong><p>같은 조회 400건에서 알파 오답을 10건 개선하고 기존 정답 9건을 놓쳤다.</p></div>
<div class="tile">조기 종료율 · 알파 → 재탐색 3주기<strong>11.00% → 10.50%</strong><p>필수 근거가 남은 상태에서 종료한 조회가 44건에서 42건으로 줄었다.</p></div></div>
<section><h2>01 &nbsp; 실전형 평가</h2>
<p>기존 점수는 필요한 도구 결과를 확보했는지 평가했다. 새 점수는 여기에 금지 호출, 중복 호출, 선행관계 위반 여부를 반영한다. 응답을 새로 생성하지 않았으며, 바뀐 질문 19건은 원문에 대한 저장 출력을 교정 기준으로 검사했다.</p>
"""+table(['모델','기존 실전형','재채점 실전형','조회 400건','행동 통과 / 100','조회 조기 종료'],main)+"""
<div class="notice">행동 100건은 도구 실행 조건만 채점했다. 확인 질문이나 지원 한계에 대한 실제 최종 답변은 저장 출력에 없어 의미 점수는 보류했다. 실전형 500건의 수치는 실행 규칙 통과율이다.</div>
<p class="muted">조기 종료는 종료 신호가 있고 필수 근거가 남은 경우에만 센다. 추가 호출이나 순서 위반으로 새로 탈락한 문항을 조기 종료에 중복 산입하지 않았다.</p></section>
<section><h2>02 &nbsp; 알파 대비 개선·악화</h2>
"""+table(['모델','500건 개선 / 악화','순증','조회 개선 / 악화','기준 호출 7개 이상','해당 조기 종료'],paired)+"""
<p>복합 조회 48건에서 재탐색 3주기는 알파보다 3건 더 맞혔고 조기 종료도 3건 적었다. 500문항은 기본 문항 100개와 변형으로 구성되며 모델 선택에 반복 사용했다. 이 차이로 새 질문에 대한 성능 개선을 확정하기는 어렵다.</p></section>
<section><h2>03 &nbsp; 기존 통과가 뒤집힌 이유</h2>
"""+table(['모델','새 탈락','금지 호출','중복 호출','선행 위반','무조회 조건 완화 시 / 500'],reasons_table)+"""
<p>알파의 111건은 조회 45건과 행동 66건이다. 한 문항에서 여러 위반이 나타날 수 있어 세 가지 원인의 합이 탈락 수보다 크다. 같은 모델이 동일한 실행 기록으로 받은 점수 차이다.</p>
<div class="two"><div><h3>금지 호출</h3><p>빈 식별자, 잘못된 URL 해시, 지원 연도 밖의 집계 시도, 명시한 대상 밖의 상세 조회, 후보 확정 전 특허 조회를 검사했다. 실행 오류가 난 금지 호출도 포함한다.</p><p>확인·지원 범위 판단이 먼저인 60문항은 무조회를 원칙으로 두었다. 마지막 열은 그중 대상이 불명확하거나 지원 범위 밖이라는 이유만으로 금지한 L1·L2 호출을 허용한 민감도다. 다른 위반은 유지한다.</p></div>
<div><h3>중복 및 선행관계</h3><p>도구의 기본값을 채운 뒤 같은 도구와 인수를 반복하면 중복으로 처리한다. 같은 턴의 중복도 포함한다. 실패한 호출을 고쳐 재시도한 경우는 제외한다.</p><p>선행 결과는 직전 턴까지 받은 경우만 인정한다. 독립 조회는 병렬로 실행할 수 있다. 이력의 동일 본문과 이미 받은 제목을 재사용할 수 있으며, 비교를 위한 양사 식별 확인과 승자에게만 허용된 조사를 구분한다.</p></div></div>
<details><summary>실제 위반 문항을 찾아보기</summary><p>D2-04-V0은 논문을 한 번씩만 읽도록 했지만 알파가 같은 논문을 두 번 조회했다. L4-03-V0은 기사 내부 번호를 URL 해시로 복사했다. M2-02-V4는 두 기업의 출원 집계 결과가 나오기 전에 선정 기업의 논문 검색을 실행했다.</p></details></section>
<section><h2>04 &nbsp; 질문 변경의 영향</h2>
"""+table(['모델','원본 유지 461','질문 동일 481','질문 동일 조회 381','질문 교정 19'],sens)+"""
<p>문서 한 건만 제공한 비교 요구 4건, 초록 확보 여부 2건, 매칭 수와 이력 범위 3건, 특허 기간 10건을 명확히 했다. 기간 10건은 기존 정답 문서를 유지하고, 출원 집계는 2022~2024년, 최신 특허 목록은 2021~2024년이라고 명시했다. 두 기업의 비교가 끝나기 전 승자를 조회할 수 있던 21문항은 후속 호출 42개의 선행관계를 보완했다.</p>
<p>모든 모델이 변경 질문 19건의 원문 응답에서 9건씩 통과했다. 질문 표현이 달라진 효과는 교정 질문을 다시 입력해야 측정할 수 있다. 481건에는 질문은 유지하고 의존관계만 고친 20건도 포함된다.</p></section>
<section><h2>05 &nbsp; 전체 시험 1,500건</h2>
"""+table(['모델','생성형 재채점','기존 전체','재채점 전체','알파 대비 건수'],full)+"""
<p class="muted">생성형 1,000건의 질문·답지를 유지하고 동일한 공통 금지·중복·선행 규칙을 적용했다. 실전형의 유형별 제약은 해당 유형에만 적용했다. 미집계는 저장 시점에 생성형 평가 전체를 확보하지 못한 경우다. 부분 결과로 분모를 줄이지 않았다.</p>
<details><summary>검증 및 재현 정보</summary>
<p>1,500건의 기준 경로가 모두 통과했다. 실전형 500문항의 기준 조회 1,270건과 이력 139건을 test 전용 동결 MCP에서 재실행해 저장값과 일치함을 확인했다. 의도적 위반 81건을 모두 차단하고 독립 병렬 순서 변경, 기존 이력 활용, 기업 식별 확인을 포함한 정상 경로 15건을 모두 허용했다.</p>
<p>모델 식별자와 문항 ID, 첫 입력 해시, 기존 채점 결과를 확인했다. 전체 평가가 끝난 모델은 압축 기록의 해시와 집계도 대조했다. 진행 중인 후보는 실전형 500건의 개별 저장본으로 검증했다.</p>
<pre>"""+esc(json.dumps({'recorded_UTC':stamp,'protocol':raw['version'],'scorer_sha256':raw['scorer_sha'],'test_private_sha256':raw['corrected_sha'],'adapter_sha256':{label(k):v['adapter_sha'] for k,v in models.items()},'tests':val['controls']},ensure_ascii=False,indent=2))+"""</pre></details></section>
<section id="explore"><h2>06 &nbsp; 실전형 문항과 판정 비교</h2>
<p class="muted">모델과 조건을 선택한 뒤 문항을 펼치면 질문 교정 전후, 정답 경로, 알파와 선택한 모델의 실제 호출을 비교할 수 있다. 화면의 턴 번호는 1부터 시작한다. 같은 턴은 병렬 호출이다.</p>
<div class="actions"><select aria-label="모델 선택" id="model"></select><select aria-label="조건 선택" id="rule"></select><input id="text" type="search" placeholder="문항 번호 · 질문 · 도구 검색" aria-label="검색"><button id="reset">전체</button></div>
<div class="actions"><b id="stats"></b><button class="jump" data-mode="edited">교정 39건</button><button data-mode="down">새 탈락</button><button data-mode="gain">알파 대비 개선</button><button data-mode="loss">알파 대비 악화</button></div>
<div id="list"></div><div class="actions center"><button id="prev">이전</button><span id="pager"></span><button id="next">다음</button></div>
</section><footer>KTL MCP · 저장 출력 재채점 · 모든 자료는 이 파일 안에서 조회할 수 있습니다.</footer></main>
<script type="application/json" id="rows">"""+inline(items)+"""</script><script type="application/json" id="names">"""+inline(labels)+"""</script>
<script>
const $=s=>document.getElementById(s),items=JSON.parse($('rows').textContent),names=JSON.parse($('names').textContent);
const modes={edited:'교정 문항',all:'전체 문항',changed:'질문 수정',dependency_edit:'선행관계 수정',same:'질문 유지',down:'기존 통과 → 새 탈락',forbidden:'금지 호출',duplicate:'중복 호출',dependency:'선행관계 위반',gain:'알파 오답 → 정답',loss:'알파 정답 → 오답',early:'조기 종료',long:'기준 호출 7개 이상',lookup:'조회 400건',behavior:'행동 100건',fail:'재채점 미통과'};
const labelType={dependency:'선행관계 위반',duplicate:'중복 호출',forbidden:'금지 호출'};
const cats={scope:'비교·이력 범위',period:'특허 조회 기간',premise:'초록 확보 전제',dependency:'선행관계',question:'단일 문서 요청'};
const desc={same_normalized_call:'기본값까지 같은 호출을 반복함',blank_identifier:'빈 식별자',invalid_url_md5:'유효하지 않은 기사 URL 해시',unsupported_year:'집계 지원 연도 위반',clarify_reversed_dates:'기간을 확인하기 전에 실행함',request_url_hash_first:'기사를 식별할 정보를 먼저 요청해야 함',no_substitute_year:'다른 연도로 대체 집계함',confirm_company_before_lookup:'법인 확정 이전에 조사함',substitute_document:'대상 문서를 대체함',clarify_before_lookup:'조회 전에 사용자 확인 필요',unsupported_proxy_lookup:'지원 범위 밖 요청에 대체 조회를 수행함',no_additional_search:'추가 검색 금지',already_handled_news:'이미 처리한 뉴스',already_handled_papers:'이미 처리한 논문',list_only:'목록만 요청함',excluded_history:'다시 읽지 말아야 할 문서',outside_selected_documents:'선택된 문서 범위를 벗어남',outside_selected_company:'선택 기업 외 조회',not_observed_before_round:'턴 시작 시 선행 결과가 없음',invalid_arguments:'인수 형식 오류'};
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const pre=x=>'<pre>'+esc(typeof x==='string'?x:JSON.stringify(x,null,2))+'</pre>';
function label(t,b=false){return '<span class="label '+(b?'err':'')+'">'+esc(t)+'</span>'}
const pass=b=>b?'통과':'미통과';
function include(x,mode,n){const s=x.scores[n],a=x.scores.alpha;
switch(mode){
case 'edited':return !!x.change;case 'all':return true;case 'changed':return !!x.change?.question_changed;
case 'dependency_edit':return !!x.change?.types.includes('dependency');case 'same':return !x.change?.question_changed;
case 'down':return s.old&&!s.new;case 'gain':return !a.new&&s.new;case 'loss':return a.new&&!s.new;
case 'early':return s.premature;case 'long':return x.gold.length>=7;case 'lookup':return x.track!=='behavior';
case 'behavior':return x.track==='behavior';case 'fail':return !s.new;default:return s.issues.some(z=>z.type===mode)}}
function showResult(s,n){
 let text='<div><h3>'+esc(names[n])+'　'+label(pass(s.old)+' → '+pass(s.new),!s.new)+'</h3>';
 if(s.premature)text+=label('조기 종료',true);
 if(s.missing.length)text+=label('누락 '+s.missing.join(', '),true);
 if(s.flags.length)text+=label(s.flags.join(', '),true);
 for(const e of s.issues)text+='<div class="notice">'+esc((e.round+1)+'턴 · '+labelType[e.type]+' · '+e.name)+'<br>'+esc(desc[e.reason]||e.reason)+(e.missing?' · '+esc(e.missing.join(', ')):'')+'</div>';
 text+=s.calls.map(y=>pre((y.turn+1)+'턴  '+y.name+'  '+JSON.stringify(y.arguments))).join('')||'<p class="muted">실행된 호출 없음</p>';
 if(s.execution_errors.length)text+='<h3>실행 오류</h3>'+pre(s.execution_errors);
 return text+'</div>'
}
function show(x,n){
 const s=x.scores[n],change=x.change,delta=change?.types.map(t=>label(cats[t])).join('')||'';
 let text='<details class="item"><summary>'+esc(x.id.slice(8))+'　'+esc(x.goal)+'　'+delta+label(pass(s.old)+' → '+pass(s.new),!s.new)+'</summary>';
 if(change?.question_changed)text+='<h3>원래 입력</h3><p class="original">'+esc(change.original)+'</p><h3>교정 질문</h3>';
 text+='<p class="revised">'+esc(x.question)+'</p>';
 if(change?.calls.length)text+='<h3>정답 경로 변경 내역</h3>'+pre(change.calls);
 if(x.history.length)text+='<h3>기존 이력</h3>'+pre(x.history);
 text+='<h3>정답 경로 · '+x.gold.length+'회</h3>';
 text+=x.gold.map(g=>pre(g.id+'  '+g.name+'  '+JSON.stringify(g.arguments)+(g.dependencies.length?'  ← '+g.dependencies.join(', '):''))).join('')||'<p class="muted">추가 조회 없음</p>';
 if(x.rubric)text+='<h3>기대 행동 · 서술 심사 보류</h3>'+pre(x.rubric);
 if(Object.keys(x.facts).length)text+='<details><summary>참조 사실</summary>'+pre(x.facts)+'</details>';
 text+='<div class="two">'+showResult(x.scores.alpha,'alpha')+(n==='alpha'?'':showResult(s,n))+'</div></details>';return text
}
let page=0;const pageSize=12;
function draw(){
 const n=$('model').value,mode=$('rule').value,q=$('text').value.trim().toLowerCase();
 const rows=items.filter(x=>include(x,mode,n)&&(!q||[x.id,x.question,x.change?.original,x.goal,...x.gold.map(g=>g.name),...x.scores[n].calls.map(t=>t.name)].join(' ').toLowerCase().includes(q)));
 const pn=Math.max(1,Math.ceil(rows.length/pageSize));page=Math.max(0,Math.min(pn-1,page));
 $('stats').textContent=rows.length+'건 · 기존 '+rows.filter(x=>x.scores[n].old).length+'건 통과 · 재채점 '+rows.filter(x=>x.scores[n].new).length+'건 통과';
 $('list').innerHTML=rows.slice(page*pageSize,(page+1)*pageSize).map(x=>show(x,n)).join('')||'<p>조건에 맞는 문항이 없습니다.</p>';
 if(rows.length===1)$('list').firstElementChild.open=true;
 $('pager').textContent=(page+1)+' / '+pn;$('prev').disabled=page===0;$('next').disabled=page+1>=pn
}
for(const [value,t] of Object.entries(names))$('model').add(new Option(t,value));
for(const [value,t] of Object.entries(modes))$('rule').add(new Option(t,value));
$('model').value='grpo_retry_03';$('rule').value='edited';
function jump(m){page=0;$('rule').value=m;$('text').value='';draw()}
for(const z of ['model','rule','text'])$(z).oninput=()=>{page=0;draw()};
$('reset').onclick=()=>jump('all');document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>jump(b.dataset.mode));
$('prev').onclick=()=>{page--;draw();$('explore').scrollIntoView()};$('next').onclick=()=>{page++;draw();$('explore').scrollIntoView()};draw();
</script></body></html>"""
(D/'comparison.html').write_text(page,encoding='utf8')
print('Wrote comparison and summary',len(items),len(models))
