"""Build a self-contained Korean reader from audited public decisions. Never imports the trainer."""
import argparse
import hashlib
import html
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

ESC = html.escape
LABELS = {"company":"기업 선택","limit":"조회 건수","news":"기사 식별자"}
TITLES = {"증가":"증가폭","감소":"감소폭","평균":"연평균","합계":"기간 합계","마지막":"마지막 연도"}
ROOT = Path(__file__).resolve().parents[1]


def jsonfile(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pretty(value):
    return "<pre>"+ESC(json.dumps(value,ensure_ascii=False,indent=2))+"</pre>"


def metric(question):
    matches=[k for k in TITLES if k in question[:195]]
    if not matches:
        raise ValueError("Unknown comparison criterion")
    return matches[0]


def value(row,kind):
    years=sorted(row["output"]["year_counts"],key=lambda v:v["year"])
    vals=[x["distinct_applications"] for x in years]
    return {"증가":vals[-1]-vals[0],"감소":vals[0]-vals[-1],"평균":Fraction(sum(vals),len(vals)),
            "합계":sum(vals),"마지막":vals[-1]}[kind]


def verify(row):
    """Only a read-back check for this release. Never used for assigning training labels."""
    q=row["question"]
    observations=[o for m in row["previous_messages"] if m["role"]=="tool"
                  for o in json.loads(m["content"])["results"]]
    source={o["call_id"]:o["output"] for o in observations}
    old,new=row["alpha"],row["oss"]
    assert not row["alpha_success"] and row["checks"]["verified"]
    assert len(old["tool_calls"])==len(new["tool_calls"])==1 and old["update"]!=new["update"]
    assert row["turn"]*2==len(row["previous_messages"])+2
    for ev in new["update"]["evidence"]:
        obj=source[ev["call_id"]]
        for key in ev["pointer"].split("/")[1:]:
            obj=obj[int(key)] if isinstance(obj,list) else obj[key.replace("~1","/").replace("~0","~")]
    call=new["tool_calls"][0]
    prior=old["tool_calls"][0]
    if call["name"]=="get_portal_news":
        listing=next(o for o in observations if o["tool"]=="search_portal_news")
        expected=listing["output"]["rows"][0]["url_md5"]
        kind,field="news","url_md5"
        explanation="뉴스 검색 결과 "+listing["call_id"]+"의 첫 행에 있는 기사 식별자와 대조했습니다."
    elif call["name"]=="search_company_patents":
        stats=[o for o in observations if o["tool"]=="aggregate_company_patents"]
        k=metric(q)
        if len(stats)==2:
            order={o["output"]["metadata"]["stock_code"]:q.index(o["arguments"]["applicate_number"])
                   for o in observations if o["tool"]=="get_patent"}
            stats.sort(key=lambda a:order[a["arguments"]["stock_code"]])
            winner=max(stats,key=lambda a:value(a,k))
            kind,field="company","stock_code"
            expected=winner["arguments"][field]
            explanation=" · ".join(o["arguments"][field]+"의 "+TITLES[k]+" "+str(value(o,k))+"건" for o in stats)
            if value(stats[0],k)==value(stats[1],k):
                explanation+=" · 동률이므로 먼저 제시된 특허의 기업 선택"
        else:
            assert len(stats)==1
            minimum=int(re.search(r"(-?\d+)\s*이상",q[:205]).group(1))
            v=value(stats[0],k)
            expected=2 if v>=minimum else 1
            kind,field="limit","limit"
            explanation=f"{TITLES[k]} {v}건 · 기준 {minimum}건 이상이면 2건, 미만이면 1건 조회"
    else:
        raise ValueError("Review this new task type before publishing")
    before,after=prior["arguments"][field],call["arguments"][field]
    if not (after==expected and before!=expected):
        raise ValueError("Independent arithmetic failed "+row["id"])
    return kind,field,str(before),str(after),explanation


STYLE="""*{box-sizing:border-box}body{margin:0;background:#f5f7f9;color:#1b2c40;font:15px/1.65 'Malgun Gothic',sans-serif}
main{max-width:1120px;margin:auto;padding:36px 24px 70px}header{border-top:5px solid #12334d;padding-top:18px}
h1{font-size:29px;margin:7px 0 12px;letter-spacing:-1px}h2{font-size:19px;margin:26px 0 8px}
.eyebrow{font-weight:bold;letter-spacing:1px;color:#006e67}p{margin:5px 0 12px}small,.muted{color:#54687b}
nav{display:flex;gap:8px;flex-wrap:wrap;margin:15px 0}button,input{border:1px solid #c9d4de;border-radius:6px;background:white;
padding:9px 14px;color:inherit;font:inherit}button{cursor:pointer}button[aria-pressed=true]{background:#12334d;color:white}
input{flex:1;min-width:210px}.record{margin:6px 0;border:1px solid #dbe1e7;border-radius:8px;background:white;overflow:hidden}
summary{cursor:pointer;padding:12px 15px;overflow-wrap:anywhere}.record>summary{display:grid;grid-template-columns:36px 125px 62px 1fr 1.25fr 16px;align-items:center;gap:9px}
.record>summary:after{content:'＋'}.record[open]>summary:after{content:'−'}.record[open]>summary{background:#edf4f5}
strong{color:#00635b}.inside{padding:16px 20px}.question{white-space:pre-line;word-break:keep-all;overflow-wrap:anywhere}
.twocol{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}pre{padding:14px;border-radius:6px;font:13px/1.65 Consolas,'Malgun Gothic',monospace;
background:#f4f6f8;overflow-wrap:anywhere;white-space:pre-wrap;margin:5px auto 12px}.evidence{padding:10px 14px;border-left:3px solid #008079;background:#eef8f6}
table{border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums;background:white}td,th{padding:8px 12px;border-bottom:1px solid #dbe1e7}
th:first-child,td:first-child{text-align:left}th{background:#14344e;color:white}.wide{overflow:auto}.wide table{min-width:620px}
@media(max-width:760px){main{padding:18px 10px}.record>summary{grid-template-columns:30px 1fr 45px}.record>summary:after{display:none}.twocol{grid-template-columns:1fr}h1{font-size:23px}}"""


def model_table(report):
    groups=report["comparison"]
    out=[]
    for k,title in [("all1500","전체"),("practical500","실전형"),("generated","생성형"),("long168","7회 이상 조회")]:
        g=groups[k]
        n=g["n"]
        pair=[f"{val:,}/{n:,} ({val/n:.2%})" for val in g["correct"]]
        out.append(f"<tr><td>{title}</td><td>{pair[0]}</td><td>{pair[1]}</td><td>{g['net']:+d}</td>"
                   f"<td>{g['fixed']}</td><td>{g['regressed']}</td></tr>")
    return ("<h2>동일 문항 성능 비교</h2><div class=wide><table><thead><tr><th>구분</th><th>기존 알파</th>"
            "<th>이어학습</th><th>순증</th><th>오답 → 정답</th><th>정답 → 오답</th></tr></thead><tbody>"
            +"".join(out)+"</tbody></table></div><p class=muted>7회 이상 조회 168건은 전체에 포함됩니다. "
            "실전형 행동 100건은 도구 사용 여부를 평가합니다. 최종 서술 품질은 별도 항목입니다.</p>")


def build(folder):
    path=folder/"corrections.jsonl"
    proof=jsonfile(folder/"audit.json")
    if hashlib.sha256(path.read_bytes()).hexdigest()!=proof["messages_sha256"]:
        raise ValueError("Wrong corrections file")
    rows=list(map(json.loads,path.read_text(encoding="utf8").splitlines()))
    if len(rows)!=100 or any(len(set(x[k] for x in rows))!=100 for k in ("id","question","prompt_sha256")):
        raise ValueError("Missing or duplicate corrections")
    hist=Counter()
    cards=[]
    for index,row in enumerate(rows,1):
        group,field,old,new,explanation=verify(row)
        hist[group]+=1
        tag=ESC(row["id"])
        history=[]
        for m in row["previous_messages"]:
            title="MCP 반환값" if m["role"]=="tool" else "알파가 실행한 앞선 단계"
            history.append("<b>"+title+"</b>"+pretty(json.loads(m["content"])))
        cards.append(f"""<details class="record" data-group="{group}"><summary><small>{index:02d}</small>
            <b>{LABELS[group]}</b><span>{row['turn']}턴</span><small>{tag}</small>
            <span>{ESC(old)} → <strong>{ESC(new)}</strong></span></summary><div class=inside>
            <p class=question>{ESC(row['question'])}</p><p class=evidence>{ESC(explanation)}<br>
            <b>{field}</b> &nbsp; {ESC(old)} → <strong>{ESC(new)}</strong></p>
            <div class=twocol><section><b>알파의 실제 오답</b>{pretty(row['alpha'])}</section>
            <section><strong>OSS가 교정한 학습 정답</strong>{pretty(row['oss'])}</section></div>
            <details><summary>오류 직전까지의 실제 호출과 반환값</summary>{''.join(history)}</details>
            <small>응답 기록 {ESC(row['teacher_receipt']['response_id'])} · 이후 기준 호출 {row['checks']['forced_reference_suffix_calls']}개는 검산에만 사용</small>
            </div></details>""")
    filters="".join(f'<button data-filter="{k}" aria-pressed="false">{v} {hist[k]}</button>' for k,v in LABELS.items())
    report=folder/"comparison-1500.json"
    table=model_table(jsonfile(report)) if report.exists() else ""
    out=folder/"review.html"
    top=f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>알파 오답 100건 교정 기록</title><style>{STYLE}</style><main><header><div class=eyebrow>KTL　/　MCP 도구 호출 실험</div>
    <h1>알파 오답 100건 교정 기록</h1><p>학습 원천 5,000건 중 알파가 직접 실행해 실패한 문항을 골랐습니다.
    질문과 선행 이력을 고정하고 GPT-OSS 120B가 교정한 판단 한 번만 학습했습니다.</p>
    <p class=muted>오류 위치는 3턴 {proof['turns'].get('3',0)}건, 6턴 {proof['turns'].get('6',0)}건입니다.
    원본 호출 결과로 변경값 100건을 독립 검산했습니다. 검산 결과는 새 모델의 성능과 구분합니다.</p></header>{table}
    <h2>문항별 변경 내역</h2><p>문항을 펼치면 질문, 교정 전후 결정, 근거로 쓰인 MCP 기록을 볼 수 있습니다.</p>
    <nav><button data-filter="all" aria-pressed="true">전체 100</button>{filters}
    <input type=search aria-label="문항 검색" placeholder="문항 ID 또는 질문 검색"></nav>
    <small id=count aria-live=polite>100건 표시</small>{''.join(cards)}</main>"""
    tail="""<script>
    let key='all'; const input=document.querySelector('input'),buttons=[...document.querySelectorAll('button')];
    const rows=[...document.querySelectorAll('.record')].map(e=>[e,(e.querySelector('summary').textContent+' '+e.querySelector('.question').textContent).toLowerCase()]);
    function show(){let n=0;for(const [e,s] of rows){e.hidden=(key!='all'&&key!=e.dataset.group)||!s.includes(input.value.trim().toLowerCase());if(!e.hidden)n++}
    for(const b of buttons)b.setAttribute('aria-pressed',String(b.dataset.filter==key));document.getElementById('count').textContent=n+'건 표시'}
    input.oninput=show;for(const b of buttons)b.onclick=()=>{key=b.dataset.filter;show()};
    </script></html>"""
    out.write_text(top+tail,encoding="utf8")
    print(out,dict(hist))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,default=ROOT/"results/alpha-error-turn-100")
    build(p.parse_args().folder)
