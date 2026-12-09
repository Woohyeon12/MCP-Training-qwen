"""Audit an offline copy and produce a static reader for the three matched model results and 100 public actions."""
import argparse
import hashlib
import json
from collections import Counter,defaultdict
from html import escape as esc
from pathlib import Path

HOME=Path(__file__).resolve().parents[1]/"results"/"alpha-balanced-turn-100"
FAMILIES={"omission":"계획·실행 누락","entity":"기업 선택","filter":"조회 조건","document":"문서 연결"}
FAULTS={"plan_omission":"초기 계획 누락","premature":"조기 종료","false_completion":"완료 오판",
        "wrong_arguments":"인수 불일치","unobserved_id":"미관측 식별자","invalid_call":"호출 오류"}
SOURCES={"original":"기존 학습 질문","previous":"이전 알파 실행","composed_train":"보충 학습 질문","archived":"기존 학습 질문의 다른 표현"}


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def content_sha(o):
    return hashlib.sha256(json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def check(root):
    audit=load(root/"audit.json")
    selection=load(root/"selection.json")
    rows=[json.loads(x) for x in (root/"corrections.jsonl").read_text(encoding="utf8").splitlines()]
    meta={r["id"]:r for r in selection["selection"]}
    assert [a["id"] for a in rows]==selection["order"] and set(meta)==set(selection["order"])
    assert digest(root/"corrections.jsonl")==audit["messages_sha256"]
    assert len(rows)==len(meta)==len({r["question"] for r in rows})==len({r["teacher_receipt"]["response_id"] for r in rows})==100
    assert Counter(r["family"] for r in meta.values())==Counter({k:25 for k in FAMILIES})
    assert Counter(min(5,r["turn"]) for r in rows)==Counter({k:20 for k in range(1,6)})
    mat=selection["summary"]["matrix"]
    for k in FAMILIES:
        assert mat[k]==[sum(r["family"]==k and min(r["turn"],5)==j for r in meta.values()) for j in range(1,6)]
    for row in rows:
        x=meta[row["id"]];receipt=row["teacher_receipt"]
        assert x["receipt"]==receipt["response_id"] and receipt["finish_reason"]=="stop"
        assert row["model_hash"]==audit["parent"] and not row["alpha_success"] and row["checks"]["verified"]
        assert row["turn"]==row["checks"]["fixed_prefix_turns"]+1==x["turn"]
        assert row["oss"]!=row["alpha"] and receipt["response_sha256"]==content_sha(row["oss"])
        out={o["call_id"]:o["output"] for m in row["previous_messages"] if m["role"]=="tool" for o in json.loads(m["content"])["results"]}
        for a in row["oss"]["update"]["evidence"]:
            target=out[a["call_id"]]
            for key in a["pointer"].split("/")[1:]:
                target=target[int(key)] if isinstance(target,list) else target[key.replace("~1","/").replace("~0","~")]
        assert len(row["oss"]["update"]["execute"])==len(row["oss"]["tool_calls"])
    return rows,meta,selection,audit


def pretty(o):
    return "<pre>"+esc(json.dumps(o,ensure_ascii=False,indent=2))+"</pre>"


def audit_change(r,m):
    """Read the observed evidence independently, without access to the training code or its reference graph."""
    import re
    from view_error_turns import verify as previous_check
    q=r["question"];out=r["oss"];a=out["tool_calls"][0]["arguments"]
    before=r["alpha"]
    obs=[x for msg in r["previous_messages"] if msg["role"]=="tool" for x in json.loads(msg["content"])["results"]]
    def tool(name):return [x for x in obs if x["tool"]==name]
    def sequence(x):return [v["distinct_applications"] for v in sorted(x["output"]["year_counts"],key=lambda k:k["year"])]
    design=m["design"] or ""
    if r["kind"]=="plan_omission":
        old=Counter(x["tool"] for x in before["plan"])
        new=Counter(x["tool"] for x in out["plan"])
        missing=new-old
        assert missing and len(out["plan"])>len(before["plan"])
        seen=set()
        for node in out["plan"]:
            assert set(node["after"])<=seen and node["id"] not in seen
            seen.add(node["id"])
        assert len(out["update"]["execute"])==len(out["tool_calls"]) and set(out["update"]["remaining"])==seen
        if design.startswith("pair-"):
            assert new["search_portal_news"]==2
            assert len({tuple(x["after"]) for x in out["plan"] if x["tool"]=="search_portal_news"})==2
        return "계획에 빠진 조회를 보완했다. "+", ".join(f"{k} {n}건" for k,n in missing.items())
    if not design:
        if r["turn"]==1:
            assert a["company_name"] in q and not before["tool_calls"][0]["arguments"].get("company_name")
            return "회사명 필터를 질문의 실제 기업명과 대조했다."
        return previous_check(r)[-1]
    if r["kind"]=="premature":
        assert not before["tool_calls"] and before["update"]["remaining"]
        triggers=[]
        for x in tool("aggregate_company_patents"):
            seq=sequence(x)
            if "절반을 초과" in q:yes=2*max(seq)>sum(seq)
            elif "연평균의 1.5배" in q:yes=max(seq)*len(seq)*2>=3*sum(seq) and sum(seq)>0
            elif "25% 이상 감소" in q:yes=seq[0]>0 and seq[-1]*4<=seq[0]*3
            elif "증가한 횟수" in q:yes=sum((b<a)-(b>a) for a,b in zip(seq,seq[1:]))>0
            elif "줄어든 구간" in q:yes=any(b<a for a,b in zip(seq,seq[1:]))
            else:yes=abs(seq[-1]-seq[0])>=int(re.search(r"절댓값으로 (\d+)건",q).group(1))
            if yes:triggers.append(x["arguments"]["stock_code"])
        assert sorted(triggers)==sorted(c["arguments"]["stock_code"] for c in out["tool_calls"])
        return f"연간 수치를 다시 계산하니 {len(triggers)}개 기업이 뉴스 조회 조건을 충족했다. 알파는 해당 조회를 남겨 놓고 종료했다."
    if design.startswith("article-"):
        candidates=tool("search_papers")[-1]["output"]["rows"]
        field="cited_by_distinct" if "피인용 수가 가장" in q else "pubyear"
        weight=-1 if "가장 적은" in q or "가장 이른" in q else 1
        k=max(range(len(candidates)),key=lambda i:(weight*int(candidates[i][field]),i))
        assert candidates[k]["cn"]==a["cn"]
        return f"세 후보의 {'피인용 수' if field=='cited_by_distinct' else '발표 연도'}와 동률 규칙을 적용하면 목록 {k+1}번째 논문이다."
    if design.startswith("rank-"):
        items=tool("search_company_patents")[-1]["output"]["rows"]
        if "IPC 코드" in q:
            vals=[len(x.get("ipc_codes") or []) for x in items]
            best=(max if "가장 많은" in q else min)(vals)
        elif "글자 수" in q:vals=[len(x["title"]) for x in items];best=min(vals)
        elif "출원일이 가장 이른" in q:vals=[x["application_date"] for x in items];best=min(vals)
        else:
            assert "등록 상태가" in q
            vals=[x["reg_status"] for x in items];best="등록"
        k=(max if "아래쪽" in q else min)(i for i,x in enumerate(vals) if x==best)
        assert items[k]["applicate_number"]==a["applicate_number"]
        return f"사용자가 지정한 비교 기준과 동률 순서를 적용해 반환 목록 {k+1}번째 출원번호를 확인했다."
    if m["family"]=="entity":
        companies=tool("aggregate_company_patents")
        order={x["output"]["metadata"]["stock_code"]:q.index(x["arguments"]["applicate_number"]) for x in tool("get_patent")}
        key=lambda s:order[s] if s in order else q.index(s)
        values={}
        for x in companies:
            seq=sequence(x)
            if "절댓값" in q:v=abs(seq[-1]-seq[0])
            elif "연간 건수 합계" in q:v=sum(seq)
            elif "최다 연도" in q:v=max(seq)-min(seq)
            else:v=seq[-1]-(seq[-2] if "2023년 건수를 뺀" in q else seq[0])
            values[x["arguments"]["stock_code"]]=v
        choice=(min if "가장 작은" in q else max)(sorted(values,key=key),key=values.get)
        assert a["stock_code"]==choice
        return "질문의 비교 기준과 최초 제시 순서를 적용했다. "+" · ".join(f"{code} {v}건" for code,v in values.items())
    if m["family"]=="filter":
        if out["tool_calls"][0]["name"]=="aggregate_company_patents":
            yr=int(tool("search_company_patents")[-1]["output"]["rows"][-1]["application_date"][:4])
            assert a["year_from"]==yr and a["year_to"]==2024
            return f"반환 목록의 마지막 출원 연도인 {yr}년을 집계 시작 연도로 사용했다."
        seq=sequence(tool("aggregate_company_patents")[-1])
        if "첫해보다 많으면" in q:flag=seq[-1]>seq[0]
        elif "첫해보다 작으면" in q:flag=seq[-1]<seq[0]
        elif "총출원 수가 10건" in q:flag=sum(seq)>=10
        else:
            assert "2023년 이상이면" in q
            flag=seq[-1]>=seq[-2]
        choices=re.findall(r"(\d{4}-\d{2}-\d{2}) 이상 (\d{4}-\d{2}-\d{2}) 미만의 포털 최신 기사 최대 (\d+)건",q)
        start,end,limit=choices[0 if flag else 1]
        assert (a["date_from"],a["date_to_exclusive"],a["limit"])==(start,end,int(limit))
        return f"연도별 수치로 분기 조건을 검산했다. 조회 기간은 {start} 이상 {end} 미만이며 상한은 {limit}건이다."
    raise ValueError(r["id"])


def audit_scores(root,report):
    import gzip
    from math import comb
    assert load(root/"complete.json")["comparison_sha256"]==digest(root/"comparison-1500.json")
    binding=load(root/"binding.json")
    assert binding["adapter_sha256"]==report["models"][2]["adapter_sha256"]==load(root/"complete.json")["candidate"]
    assert binding["cases_sha256"]==report["sha256"]
    assert load(root/"parent-restore.json")["sha256"]==report["models"][0]["adapter_sha256"]
    results=[]
    for model in report["models"]:
        f,=tuple(root.glob(model["adapter_sha256"]+"-*.jsonl.gz"))
        with gzip.open(f,"rt",encoding="utf-8") as inp:
            raw=list(map(json.loads,inp))
        byid={r["id"]:r for r in raw}
        assert len(byid)==len(raw)==1500
        results.append(byid)
    first=results[0]
    for table in results[1:]:
        assert table.keys()==first.keys()
        assert all((v["group"],v["long"])==(first[k]["group"],first[k]["long"]) for k,v in table.items())
    keys={"all1500":list(first),"long168":[k for k,v in first.items() if v["long"]],
          "short1332":[k for k,v in first.items() if not v["long"]],
          "practical500":[k for k,v in first.items() if v["group"]!="generated"]}
    for group in ("generated","practical_lookup","practical_behavior_proxy"):
        keys[group]=[k for k,v in first.items() if v["group"]==group]
    for i,j,section in [(0,1,"alpha_to_previous"),(0,2,"alpha_to_balanced"),(1,2,"previous_to_balanced")]:
        left,right=results[i],results[j]
        for name,subset in keys.items():
            g=report[section][name]
            assert len(subset)==g["n"]
            for a,b in (("correct","ok"),("early","early"),("missing","missing"),("post_complete_cases","extra")):
                assert g[a]==[sum(bool(t[k][b]) for k in subset) for t in (left,right)],(section,name,a)
            gain=sum(not left[k]["ok"] and right[k]["ok"] for k in subset)
            loss=sum(left[k]["ok"] and not right[k]["ok"] for k in subset)
            assert (gain,loss,gain-loss)==(g["fixed"],g["regressed"],g["net"])
            n=gain+loss
            pv=min(1.,2*sum(comb(n,h) for h in range(min(gain,loss)+1))/2**n)
            assert abs(pv-g["exact_mcnemar_p"])<1e-8
    assert set(first).isdisjoint(load(root/"selection.json")["order"])
    return results


def score_table(root):
    p=load(root/"comparison-three.json")
    audit_scores(root,p)
    assert p["selection_sha256"]==digest(root/"selection.json") and p["audit_sha256"]==digest(root/"audit.json")
    orig=p["alpha_to_previous"];cur=p["alpha_to_balanced"];vs=p["previous_to_balanced"]
    html=["<h2>같은 평가 문항을 푼 세 모델</h2><div class='wrap'><table><thead><tr><th>지표</th><th>기존 알파</th><th>직전 교정 100건</th><th>균등 교정 100건</th><th>알파 대비</th></tr></thead><tbody>"]
    for title,key,measure in [("전체 정답","all1500","correct"),("실전형 정답","practical500","correct"),
        ("실전형 조회 정답","practical_lookup","correct"),("실전형 행동 검사 통과","practical_behavior_proxy","correct"),
        ("생성형 정답","generated","correct"),("7회 이상 조회 정답","long168","correct"),
        ("전체 조기 종료","all1500","early"),("전체 필수 조회 누락","all1500","missing"),("7회 이상 조회 누락","long168","missing"),
        ("요구 충족 후 추가 호출","all1500","post_complete_cases")]:
        old,prior=orig[key][measure];alpha,new=cur[key][measure];n=cur[key]["n"]
        assert old==alpha and [prior,new]==vs[key][measure] and orig[key]["n"]==n==vs[key]["n"]
        vals="".join(f"<td>{v:,}/{n:,} <span>({100*v/n:.2f}%)</span></td>" for v in (old,prior,new))
        html.append(f"<tr><th>{title}</th>{vals}<td>{new-old:+d}건 · {(new-old)*100/n:+.2f}%p</td></tr>")
    html.append("</tbody></table></div>")
    html.append("<p>실전형은 조회 400건과 행동 검사 100건을 합산했다. 필수 조회가 7개 이상인 168건은 전체 평가의 하위 집합이다. 누락률은 필요한 조회를 하나라도 끝내지 못한 문항의 비율이다.</p>")
    a=cur["all1500"];b=vs["all1500"]
    html.append(f"<p>기존 알파와 비교해 오답 {a['fixed']}건을 고쳤고, 맞혔던 {a['regressed']}건을 새로 틀렸다. 대응 문항의 양측 McNemar 정확검정 p값은 {a['exact_mcnemar_p']:.4f}다. 직전 교정 모델과 비교하면 {b['fixed']}건을 고쳤고 {b['regressed']}건이 새 오답이다.</p>")
    html.append("<p>알파 대비 실전형 조회는 1건 늘고 행동 검사는 3건 줄었다. 생성형은 정답 수가 같았다. 필요한 증거가 모두 모인 다음 턴에 추가 호출을 시도한 문항은 8건 늘었다. 조기 종료 감소만으로 전체 작업 정확도가 개선됐다고 보기 어렵다.</p>")
    summary=load(root/"summary.json")["summary"]
    html.append(f"<p>이번 모델의 형식 오류는 {summary['format_error']}건, 출력 한도 도달은 {summary['capped']}건이다. 모두 전체 분모에 포함했다. 더 엄격한 실행 성공 기준은 {summary['strict_correct']:,}/{summary['n']:,}건이다.</p>")
    hp=p["training"]
    html.append(f"<p>두 실험 모두 같은 알파를 시작점으로 삼았다. 학습률 {hp['learning_rate']:.0e}, {hp['epochs']}에포크, 시드 {p['seed']}로 교정 턴만 학습했다. 두 학습 묶음의 공통 문항은 {p['overlap_with_previous_training']}건이다. 한 시드의 결과이며 같은 1,500문항을 반복해 사용했다.</p>")
    return "".join(html)


STYLE="""body{margin:0;background:#f6f8fa;color:#152738;font:16px/1.7 'Malgun Gothic',sans-serif;word-break:keep-all;overflow-wrap:anywhere}
main{max-width:1150px;margin:2rem auto;padding:0 clamp(12px,4vw,52px) 4rem}h1{font-size:1.85rem;letter-spacing:-.04em;margin:8px 0 18px}
h2{font-size:1.23rem;margin:2.1rem 0 .8rem;border-top:1px solid #b6c9d0;padding-top:1rem}h3{font-size:1rem;color:#095e67}
.eyebrow{font-weight:bold;letter-spacing:.09em;color:#05656c;font-size:.82rem}p{margin:.65rem 0}.wrap{overflow:auto}
table{width:100%;border-collapse:collapse;background:white;white-space:nowrap;font-size:.92rem;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:.6rem .85rem;border-bottom:1px solid #dce4e8}th:first-child{text-align:left}thead th{color:#eafafa;background:#143945}
td span,small{color:#536e78}small{font-size:.82rem}a{color:#006269;text-underline-offset:.2em}
td a{display:block;font-weight:bold}td:last-child{background:#ebf6f3}details{padding:12px 16px;border:1px solid #dce4e8;border-radius:8px;background:white;margin:.7rem 0}
summary{cursor:pointer}summary b{color:#095e67}pre{white-space:pre-wrap;word-break:break-word;background:#f2f6f8;padding:12px;border-radius:5px;font:13px/1.6 Consolas,'Malgun Gothic',monospace}
.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}.two>div{min-width:0}
@media(max-width:760px){.two{grid-template-columns:1fr}h1{font-size:1.6rem}}
@media print{body{background:white}main{padding:0}table{font-size:10px}th,td{padding:5px}section{break-before:page}}"""


def render(root):
    rows,meta,selection,audit=check(root)
    header="""<!DOCTYPE html><html lang=ko><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>35B MCP 오류 턴 교정과 재평가</title><style>"""+STYLE+"</style></head><body><main id='top'>"
    page=[header,"<div class='eyebrow'>KTL &nbsp; / &nbsp; MCP · QWEN 35B &nbsp; / &nbsp; 2026.12.07</div>",
          "<h1>오류 유형과 발생 턴을 맞춘 100건 이어학습</h1>"]
    if (root/"comparison-three.json").is_file():page.append(score_table(root))
    checklog=load(root/"verification.json")
    assert checklog["selection_sha256"]==digest(root/"selection.json")
    assert checklog["selected"]==checklog["selected_oss_response_ids"]==100
    followup=set(checklog["proof_ids"])
    assert followup<=set(meta)
    if (root/"comparison-three.json").exists():
        page.append("<p>기존 알파의 최초 평가에는 이전 판정기를 썼다. 두 대조 모델의 저장된 응답을 이번 판정기로 다시 확인한 결과, 두 모델 모두 정오가 바뀐 문항은 없었다. 평가 출력 한도는 턴당 3,072토큰으로 동일하다.</p>")
    page.append("<h2>학습 문항 분포</h2><p>각 숫자를 누르면 해당 교정 사례로 이동한다. 첫 계획을 1턴으로 세고, 병렬로 호출한 도구는 같은 턴에 묶었다. 개별 문항에는 해당 조회에 필요한 선행 단계도 표시했다.</p>")
    page.append("<div class='wrap'><table><thead><tr><th>유형</th><th>1턴</th><th>2턴</th><th>3턴</th><th>4턴</th><th>5턴 이상</th><th>계</th></tr></thead><tbody>")
    buckets=defaultdict(list)
    for r in rows:buckets[meta[r["id"]]["family"],min(5,r["turn"])].append(r)
    for f,title in FAMILIES.items():
        page.append(f"<tr><th>{title}</th>")
        for i in range(1,6):
            n=len(buckets[f,i])
            page.append(f"<td><a href='#{f}-{i}'>{n}</a></td>" if n else "<td>0</td>")
        page.append("<td>25</td></tr>")
    page.append("<tr><th>계</th>"+"<td>20</td>"*5+"<td>100</td></tr></tbody></table></div>")
    src=selection["summary"]["source"]
    summary=" · ".join(f"{SOURCES[k]} {v}건" for k,v in src.items())
    page.append("<p>"+summary+"</p>")
    page.append(f"<p>알파 실행 기록 {checklog['n_rollouts']:,}건 중 {checklog['failed']}건이 실패했다. 오류 위치와 교정 가능한 경로를 확인한 {checklog['eligible']}건을 후보로 두고, OSS 검수 통과 {checklog['approved']}건 중 두 배분 조건을 충족하는 100건을 학습에 썼다. 보충 질문은 학습용 기업·특허·논문·뉴스 정보를 규칙에 따라 조합했다.</p>")
    page.append(f"<p>초기 계획을 보완한 {audit['types']['plan_omission']}건과 실제 호출을 변경한 {100-audit['types']['plan_omission']}건으로 이뤄졌다. 조기 종료를 교정한 문항은 {audit['types']['premature']}건이다. {len(followup)}건은 OSS가 맞힌 문서 식별자와 확인된 출처 위치를 고정해 OSS에 다시 작성을 요청했다.</p>")
    page.append("<p>두 기준의 합계를 각각 맞췄다. 한 유형에 특정 턴이 몰린 구간에서는 유형 효과와 턴 효과를 따로 추정하기 어렵다. 보충 문항은 같은 학습용 MCP 스냅샷의 자료로 구성했다.</p>")
    page.append("<p>알파가 실제 실패한 질문만 채택했다. 정답을 검산할 때 오류 이후의 기준 호출을 연결했으며, 학습 손실은 GPT-OSS 120B가 작성한 해당 턴에만 적용했다. 기준 호출을 붙여 검산한 결과와 새 모델이 직접 푼 평가 결과는 구분한다.</p>")
    page.append("<section><h2>문항별 교정 기록</h2>")
    idx=0
    for f,name in FAMILIES.items():
        for i in range(1,6):
            if not buckets[f,i]:continue
            page.append(f"<h3 id='{f}-{i}'>{name} · {i}턴{' 이상' if i==5 else ''} &nbsp; <small><a href='#top'>분포표로 이동</a></small></h3>")
            for r in sorted(buckets[f,i],key=lambda v:(v["turn"],v["id"])):
                idx+=1;m=meta[r["id"]]
                head=esc(r["question"][:84])+("…" if len(r["question"])>84 else "")
                page.append(f"<details class='case'><summary><b>{idx:03d} &nbsp; {FAULTS.get(r['kind'],esc(r['kind']))}</b> &nbsp; {head}</summary>")
                page.append(f"<small>{esc(r['id'])} · {SOURCES[m['source']]} · 실제 {r['turn']}턴 · 기준 경로 깊이 {m['dependency']} · 출처 대조 통과</small>")
                if r['id'] in followup:page.append("<p>문서 선택 검산 후 출처 위치를 제한해 OSS가 다시 작성한 사례다.</p>")
                page.append("<p>"+esc(r["question"])+"</p>")
                page.append("<p><b>검산 결과</b> &nbsp; "+esc(audit_change(r,m))+"</p>")
                if r["previous_messages"]:
                    page.append("<details><summary>오류 전까지의 도구 호출과 MCP 반환 원문</summary>")
                    for j,msg in enumerate(r["previous_messages"]):
                        page.append(f"<h3>{1+j//2}턴 · {'알파 출력' if msg['role']=='assistant' else 'MCP 반환'}</h3><pre>{esc(msg['content'])}</pre>")
                    page.append("</details>")
                else:page.append("<p>첫 응답에서 오류가 발생해 앞선 조회 결과가 없다.</p>")
                page.append("<div class='two'><div><h3>알파의 오류 턴</h3>"+pretty(r["alpha"])+"</div><div><h3>OSS 교정 턴</h3>"+pretty(r["oss"])+"</div></div>")
                page.append("<small>교정 요청 기록 "+esc(m["receipt"])+"</small></details>")
    assert idx==100
    page.append("</section></main></body></html>")
    path=root/"review.html"
    path.write_text("".join(page),encoding="utf8")
    print(path.resolve(),idx,path.stat().st_size)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=HOME)
    render(parser.parse_args().root)
