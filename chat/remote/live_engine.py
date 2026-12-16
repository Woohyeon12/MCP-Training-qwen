"""Shared execution engine for interactive and frozen offline data."""
import json
from live_ops import BUSINESS,LABELS,calculate
from live_plan import COMPUTE,validate
from live_query import Query
import live_sector
from live_verify import record_issues
from live_values import display as observation_blocks
from live_summary import grouped_rows, mixed_documents, news_filter, select_documents, subjects

GOALS=dict(paper_companies="저자 소속별 고유 논문 수",companies="기업 명부 확인",similar="유사도 순위",filings="기업별 연도별 출원",patent_count="연도별 출원",
           group_filings="공시 집단별 출원",related="연관 논문 후보",ipc="IPC 기술분야",paper_count="발행 연도별 논문 수",unique_filings="공동출원 중복 제거 후 연도별 출원",
           patents="특허",news_values="기사 속 지표 추이",news_counts="기간별 기사 수",news="뉴스",papers="논문",filter="조건 필터",stats="기초 통계",
           rank="순위",compare="직전 기간 대비",gap="기업 간 차이",join="표 연결",summary="근거 요약",previous="직전 표")


GOALS.update(share="비중 계산",total_gap="누적 합계와 절대 차이",rollup="검색 결과 전체 집계")
GOALS["business"]="기업규모·재무·기술 및 문서 연계"

def total_search(steps):
    """A terminal total needs a predicate and one COUNT, never a page of source text."""
    first,last=steps[0],steps[-1]
    return (len(steps)==2 and first["op"] in {"papers","news","patents"} and first.get("term")
            and not first.keys() & {"from","cn","number","uid","top_cited","limit"}
            and last["op"]=="rollup" and last.get("from")==1
            and last.get("by","total")=="total" and last.get("key","count")=="count")


def total_label(kind,args,count):
    what,unit={"papers":("논문","편"),"news":("기사","건"),"patents":("특허 문서","건")}[kind]
    fields={"all":"제목·키워드·소속·초록","topic":"제목·키워드","affiliation":"저자 소속",
            "title":"제목","abstract":"초록","keyword":"키워드","text":"제목·키워드·초록"}
    scope=fields.get(args.get("field","topic")) if kind=="papers" else None
    return f"{args['term']} · {what} {count:,}{unit}"+(f" · {scope} 검색" if scope else " · 전체 일치")


def structure(steps):
    nodes=[]
    for i,s in enumerate(steps,1):
        op=s["op"]
        after=s["from"] if isinstance(s.get("from"),list) else [s[k] for k in ("from","right") if k in s]
        depth=1+max([nodes[j-1]["depth"] for j in after],default=0)
        kind="compute" if op in COMPUTE else "cache" if op=="previous" else "llm" if op=="summary" else "mcp"
        nodes.append(dict(id=i,depth=depth,after=after,kind=kind,tool=op,goal=GOALS.get(op,op),
                          inputs=json.dumps({k:v for k,v in s.items() if k!="op"},ensure_ascii=False),
                          output="대기",status="미실행",calls=0))
    return {"max_depth":max(n["depth"] for n in nodes),"nodes":nodes}


def table(title,rows,*,preview=200):
    cols=list(dict.fromkeys(k for row in rows for k in row if row.get(k) is not None or "size_code" in row))
    labels=[LABELS.get(k,"오른쪽 "+LABELS.get(k[6:],k[6:]) if k.startswith("right_") else k) for k in cols]
    if "sample_cn" in cols:
        labels[cols.index("sample_cn")]="근거 논문 ID 예시"
        labels[cols.index("count")]="논문 수"
        labels[cols.index("basis")]="기업 확인 기준"
    if "media" in cols and "basis" in cols:labels[cols.index("basis")]="기업명 일치 위치"
    if "mention" in cols:labels[cols.index("mention")]="본문 언급 부분"
    if "subject" in cols:labels[cols.index("subject")]="검색 대상"
    if "excerpt" in cols:labels[cols.index("excerpt")]="선택한 원문 문장"
    if "cn" in cols and "basis" in cols:labels[cols.index("basis")]="검색어 일치 위치"
    return dict(kind="table",title=title,columns=labels,keys=cols,rowCount=len(rows),
                rows=[[r.get(k) for k in cols] for r in rows[:preview]])


def ranking_summary(steps,data,trace):
    """Display the denominator, verified ties and the outcome for every requested company."""
    for idx,s in enumerate(steps,1):
        if s["op"]!="rank" or s.get("key")!="gap" or not data.get(idx):continue
        lead=[r for r in data[idx] if r["rank"]==1 and "year" in r and "left" in r and "right" in r]
        if not lead:continue
        source=steps[s["from"]-1]
        direction="작은" if s.get("order")=="asc" else "큰"
        title=f"출원 격차가 가장 {direction} 해"
        if source["op"]=="filter" and source.get("key")=="gap":
            title+=f" · 조건 충족 {len(data[s['from']])}개 연도"
        lines=[f"{r['year']}년 · {r['left']} {r['left_count']:,}건, {r['right']} {r['right_count']:,}건 · 차이 {r['gap']:,}건" for r in lead]
        return [dict(kind="text",title=title,value="\n".join(lines))]
    info=next((t for t in trace if t.get("coverage") and t["tool"]=="paper_companies"),None)
    if not info:return []
    idx=info["planStep"]
    stats=info["coverage"]
    scope=steps[idx-1]
    names={"topic":"제목·키워드","text":"제목·키워드·초록","title":"제목","keyword":"키워드","abstract":"초록"}
    span="%d~%d년"%tuple(info["years"])
    if scope.get("recent_years"):
        span+=f" (최신 발행연도 기준 {scope['recent_years']}년)"
    if scope.get("latest"):
        span+=f" (최신 {scope['latest']}편 기준)"
    lines=[f"{span} · {names[scope.get('field','topic')]} 일치 {stats['scanned']}편 중 기업 소속 확인 {stats['linked']}편"]
    rank=next((i for i,s in enumerate(steps,1) if s["op"]=="rank" and s["from"]==idx),None)
    winners=data.get(rank,[])
    if winners:
        lead=[r for r in winners if r["rank"]==1]
        lines.append(("공동 1위" if len(lead)>1 else "1위")+" · "+", ".join(r["company"] for r in lead)+f" (기업별 {lead[0]['count']}편)")
        if len(lead)==stats["companies"]:
            lines.append("기업 소속을 확인한 범위에서 단독 최다 기업을 가릴 수 없습니다." if len(lead)>1 else "확인된 기업이 한 곳뿐이어서 다른 기업과의 우열은 알 수 없습니다.")
        news=next((i for i,s in enumerate(steps,1) if s["op"]=="news" and s.get("from")==rank),None)
        if news:
            executed={t["args"].get("term"):t for t in trace if t["planStep"]==news and not t.get("error")}
            for company in dict.fromkeys(r["company"] for r in winners):
                hits=sum(r.get("company")==company for r in data.get(news,[]))
                status=f"기사 {hits}건 표시" if hits else ("일치 기사 없음" if company in executed else "기사 조회 미확인")
                counts=executed.get(company,{}).get("company_matches")
                if counts and hits:
                    status=f"제목 {counts['제목']}건, 본문 언급 {counts['본문 언급']}건 중 {hits}건 표시"
                lines.append(f"{company} · {status}")
    return [dict(kind="text",title=scope["term"]+" 논문 · 확인 가능한 기업 기준",value="\n".join(lines))]


def synthesis_blocks(docs,report):
    cited=report["excerpts"]
    references=[]
    for i,excerpt in cited.items():
        doc=docs[i-1]
        references.append(dict(title=f"[{i}] "+doc["title"],origin="논문" if "cn" in doc else doc["media"],
                               period=doc.get("year") or doc.get("date"),cn=doc.get("cn"),excerpt=excerpt,url=doc.get("url")))
    links=table("인용한 논문·기사와 근거 문장",references)
    links.update(rowLinks=[r["url"] for r in references],fold=True)
    papers=sum(bool(d.get("cn")) for d in docs)
    title=f"논문 초록 {papers}편 · 기사 본문 {len(docs)-papers}건 대조"
    return [dict(kind="text",title=title,value=report["text"]),links]


def progress_blocks(blocks):
    """Bound the incremental payload. Keep source rows and export handles in the final answer."""
    items=[]
    for b in blocks[:3]:
        if b["kind"]!="table":
            if b["kind"]=="text" and b.get("value") and not b.get("fold"):
                items.append(dict(kind="text",title=b.get("title",""),value=b["value"][:500]))
            continue
        keys=b["keys"]
        if "title" in keys:
            fields=[k for k in ("source","count","year","date","title","media","company","basis") if k in keys]
        else:
            hidden={"raw","reference","business_number","url","check","size_code","source_unit",
                    "statement_period","statement_year","uid","body","abstract","excerpt","affiliation"}
            fields=[k for k in keys if k not in hidden and not k.startswith("raw_")][:6]
        if not fields or not b["rows"]:
            continue
        indexes=[keys.index(k) for k in fields]
        def clip(value):
            if isinstance(value,str) and len(value)>96:
                return value[:95]+"…"
            return value
        items.append(dict(kind="table",title=b["title"],keys=fields,
                          columns=[b["columns"][i] for i in indexes],rowCount=b["rowCount"],
                          rows=[[clip(row[i]) for i in indexes] for row in b["rows"][:4]]))
    return items


def run(steps,reader,previous=None,generate=None,notify=None,select_values=None,*,verify_scope=False,frames=None,advice=False,synthesis=None,search_options=None,on_update=None):
    validate({"steps":steps})
    q=Query(reader,**(search_options or {}))
    plan=structure(steps)
    count_only=total_search(steps)
    if count_only:
        plan["nodes"][0].update(kind="compute",goal=GOALS[steps[0]["op"]]+" 검색 조건 설정")
    if steps[-1].get("target")=="synthesis":
        plan["nodes"][-1]["goal"]="요구사항과 선행 근거 종합"
    if q.sector_report:
        plan["nodes"][-1].update(goal="기업별 자료 대조 및 보고서",kind="llm" if synthesis else "compute")
        for node in plan["nodes"][1:-1]:
            node["goal"]=live_sector.LABEL[node["tool"]]+" · 기업별 전체 일치 수 및 최신 예시"
    if notify:notify(plan)
    data={}
    searches={}
    filters={}
    blocked=set()
    blocks=[]
    highlights=[]
    result=[]
    for i,s in enumerate(steps,1):
        op=s["op"]
        q.step=i
        node=plan["nodes"][i-1]
        start=len(q.trace)
        block_start=len(blocks)
        if count_only and i==1:
            searches[i]=dict(name=op,args={k:v for k,v in s.items() if k!="op"})
            node.update(status="완료",output=s["term"]+" · 전체 일치 조건")
            if on_update:on_update(dict(kind="step",node=node.copy(),blocks=[]))
            continue
        if not count_only and s.get("target") not in {"synthesis","company_report"} and any(x not in data or not data[x] for x in node["after"]):
            node["status"]="선행 표 없음"
            blocked.add(i)
            absent = [str(x) for x in node["after"] if not data.get(x)]
            node["output"]=f"{i}단계에 필요한 {', '.join(absent)}번 조회 결과가 없습니다."
            q.warnings.append(node["output"])
            if on_update:on_update(dict(kind="step",node=node.copy(),blocks=[]))
            continue
        multiple=isinstance(s.get("from"),list)
        parent=[] if multiple else data.get(s.get("from"),[])
        try:
            if op=="previous":
                if not previous:raise ValueError("이전 표가 없거나 보관 시간이 지났습니다.")
                rows=previous["rows"]
                q.notes.extend(previous["sources"])
                if previous.get("selection"):searches[i]=previous["selection"]
                if previous.get("news_filter"):filters[i]=previous["news_filter"]
            elif op=="rollup":
                if s["from"] in blocked or s["from"] not in searches:
                    raise ValueError("원본 검색 조건을 한 가지로 확정할 수 없습니다. 문서 검색 표를 선택해 주세요.")
                before=len(q.warnings)
                source=searches[s["from"]]
                kind=source["name"]
                args=source["args"]
                metric=s.get("key","count")
                group=s.get("by","total")
                if kind=="news" and group in ("year","month") and metric=="count":
                    rows=q.read("news_counts",**args,by=group)
                    if group=="year":
                        rows=[dict(year=int(r["period"]),count=r["count"]) for r in rows]
                    hits=sum(r["count"] for r in rows)
                    q.notes.append(f"검색 조건에 일치한 전체 기사 ID {hits:,}건 집계 · 표시 수 제한 제외")
                else:
                    rows=q.read(kind,**args,rollup=group,metric=metric)
                    hits=sum(r["count"] for r in rows)
                    if count_only:
                        observed=q.trace[-1]
                        if (not observed.get("population") or observed.get("matched")!=hits
                                or len(rows)>1 or (not rows and len(q.warnings)>before)):
                            raise ValueError("검색 범위와 전체 일치 건수를 확인하지 못했습니다.")
                        rows=[dict(count=hits)]
                if len(q.warnings)>before:blocked.add(i)
                searches[i]=source
                if kind=="news":filters[i]=args
                subject={"papers":"논문","patents":"특허 문서","news":"기사"}[kind]
                unit={"total":"전체","year":"연도별","month":"월별","media":"언론사별"}[group]
                node["goal"]=f"{unit} {subject} "+("피인용 통계" if metric=="citations" else "건수")+f" · 전체 {hits:,}건 기준"
                if metric=="citations" and not any(r["n"] for r in rows):
                    raise ValueError("피인용 수가 확인된 논문이 없습니다.")
            elif op in COMPUTE:
                if any(dep in blocked for dep in node["after"]):
                    raise ValueError("일부 로컬 자료가 누락돼 집계하지 않았습니다.")
                rows=calculate(s,parent,data.get(s.get("right")))
                if op in ("rank","filter","compare","share") and s["from"] in filters:
                    filters[i]=filters[s["from"]]
                if op=="compare":q.notes.append("직전 달·연도가 없는 행은 비교 제외. 전기 0건은 증감률 미표시.")
                if op=="rank":q.notes.append("동률은 같은 순위로 표시합니다.")
            elif op=="news_values":
                candidates=q.fetch(s,[])
                if not candidates:raise ValueError("해당 기간 기사에서 지표와 관측 기간이 함께 적힌 수치를 찾지 못했습니다.")
                if not select_values:raise ValueError("원문을 대조할 모델이 연결되지 않았습니다.")
                result,note=select_values(s,candidates)
                data[i]=result
                if note:q.warnings.append(note)
                if result:
                    blocks.extend(observation_blocks(result,table,conflicted=bool(note)))
                    if len(result)<2:q.warnings.append("한 기간만 확인되어 추이를 판단하지 않았습니다.")
                node.update(status="일부 확인" if q.warnings else "완료",output=f"원문 대조 후 {len(result)}개 기간 확인")
                continue
            elif op=="summary":
                if q.sector_report:
                    highlights,result,subset,missing=live_sector.overview(steps,data,q.trace,table)
                    if on_update:
                        on_update(dict(kind="evidence",label="기업별 집계",blocks=progress_blocks(highlights)))
                    if missing:q.warnings.append("조회 범위 미확인 · "+", ".join(missing))
                    meta={"cited":len(result),"companies":len(result),"matchedSample":len(subset[1])}
                    if synthesis:
                        node.update(kind="llm",calls=1)
                        try:
                            selected,detail=synthesis(steps,subset,plan,q.notes,facts=highlights[0]["value"])
                            node["calls"]=detail["calls"]
                            if detail.get("warning"):q.warnings.append(detail["warning"])
                            if detail["written"]:
                                highlights[0].update(title="집계 검산",fold=True)
                                highlights=selected+highlights
                            else:
                                highlights.extend(selected)
                            meta["interpretation"]=detail
                        except ValueError as exc:
                            q.warnings.append("집계 결과만 표시합니다. 근거 해석 보류 · "+str(exc))
                    node.update(status="일부 확인" if blocked or q.warnings or q.omissions else "완료",
                                output=f"기업 {len(result)}곳 대조",analysis=meta)
                    if frames is not None and not missing and len(steps)>2:
                        frames[i]=dict(rows=result,sources=list(dict.fromkeys(q.notes)),result_complete=True)
                    continue
                if s.get("target")=="synthesis":
                    if not synthesis:raise ValueError("종합 답변에는 질문 원문과 요구사항이 필요합니다.")
                    status="일부 확인" if blocked or q.omissions or q.warnings else "완료"
                    node["calls"]=1
                    highlights,meta=synthesis(steps,data,plan,q.warnings+q.omissions+q.notes)
                    node.update(status=status,output=f"근거 {meta['cited']}건 인용",evidenceCount=meta["cited"],analysis=meta)
                    continue
                if not generate:raise ValueError("요약 모델이 연결되지 않았습니다.")
                if multiple:
                    if any(n in blocked for n in node["after"]):
                        raise ValueError("대상별 조회 범위가 불완전해 비교를 보류했습니다.")
                    if s["target"]=="mixed":
                        docs=mixed_documents(steps,data,node["after"])
                        highlights=synthesis_blocks(docs,generate(docs))
                        result=docs
                        node.update(goal="논문·뉴스 종합 분석",output=highlights[0]["title"],status="완료",calls=1)
                        continue
                    parent=grouped_rows(steps,data,node["after"])
                    result=parent
                target=s.get("target")
                partial=None
                if not target:
                    if all("cn" in r for r in parent):target="papers"
                    elif all("uid" in r for r in parent):target="articles"
                if target in {"papers","articles"}:
                    limit=(10 if advice else 4) if target=="articles" else 8
                    docs=select_documents(parent,target,limit=limit)
                    report=generate(docs)
                    value=report["text"] if isinstance(report,dict) else report
                    excerpts=report["excerpts"] if isinstance(report,dict) else {}
                    partial=report.get("partial") if isinstance(report,dict) else None
                    if partial:q.warnings.append(partial)
                    node["evidenceCount"]=len(excerpts)
                    groups=subjects(docs)
                    if target=="papers":
                        title=f"논문 내용 요약 · 조회 {len(parent)}편 중 초록 {len(docs)}편 기준"
                        missing=sum(len((r.get("abstract") or "").strip())<50 for r in parent)
                        if missing:title+=f" · 초록 부족 {missing}편 제외"
                        links=table("근거 논문과 검색어 일치 위치",[
                            dict(title=f"[{n}] "+r["title"],subject=r.get("subject"),year=r.get("year"),cn=r["cn"],basis=r.get("basis"),excerpt=excerpts.get(n))
                            for n,r in enumerate(docs,1)])
                        node["goal"]="논문 초록 요약"
                    else:
                        title=(f"기사 내용 요약 · 본문 {len(docs)}건 중 {len(excerpts)}건만 확인" if partial
                               else f"기사 내용 요약 · 본문 {len(docs)}건 기준")
                        if isinstance(report,dict) and report.get("extractive"):
                            title=f"기사 핵심 문장 · 원문 발췌 {len(docs)}건"
                            if not partial:
                                partial="기사 요약의 근거가 부족해 원문을 발췌했습니다."
                                q.warnings.append(partial)
                        proposing=isinstance(report,dict) and report.get("advice")
                        if proposing:
                            title=f"사업 방향 제안 · 기사 {len(docs)}건 검토 · {len(excerpts)}건 인용"
                        linked={n:r for n,r in enumerate(docs,1) if not proposing or n in excerpts}
                        links=table("제안의 근거 기사" if proposing else "요약에 사용한 기사",[
                            dict(title=f"[{n}] "+r["title"],subject=r.get("subject"),date=r.get("date"),media=r.get("media"),excerpt=excerpts.get(n))
                            for n,r in linked.items()])
                        links.update(rowLinks=[r.get("url") for r in linked.values()])
                        node["goal"]="기사 근거와 사업 제안" if proposing else "기사 본문 요약"
                    if len(groups)>1:
                        what,unit=("논문 초록","편") if target=="papers" else ("기사 본문","건")
                        node["goal"]=what+" 비교"
                        sizes=[name+" "+str(sum(d["subject"]==name for d in docs))+unit for name in groups]
                        title=node["goal"]+" · "+" / ".join(sizes)
                        if target=="papers":
                            q.notes.append("검색 대상별로 반환된 최신 논문에서 초록이 있고 중복되지 않은 자료를 골랐습니다. 초록에만 검색어가 있는 논문은 후순위입니다.")
                    links["fold"]=True
                    highlights=[dict(kind="text",title=title,value=value),links]
                else:
                    # Do not interpret the first eight months of a count series as eight documents.
                    is_series=all("period" in r and "count" in r for r in parent)
                    if is_series and s.get("target")!="table":
                        raise ValueError("기간별 건수에는 기사 본문이 없습니다. 기사 조회 또는 표 요약을 선택하세요.")
                    if is_series and len(parent)>200:
                        raise ValueError("집계표 요약은 200행 이내로 범위를 좁혀 주세요.")
                    sample=parent if is_series else parent[:8]
                    title=f"기간별 기사 수 요약 · {len(parent)}행" if is_series else f"조회 {len(parent)}건 중 앞 {len(sample)}건 요약"
                    value=generate(sample)
                    blocks.append(dict(kind="text",title=title,value=value))
                node.update(output=title,status="일부 확인" if partial else "완료",calls=1)
                continue
            else:
                if op in {"ipc","unique_filings"} and any(dep in blocked for dep in node["after"]):
                    raise ValueError("기업 범위가 확정되지 않아 집계하지 않았습니다.")
                before=len(q.warnings)
                rows=q.fetch(s,parent)
                if len(q.warnings)>before:blocked.add(i)
            if len(rows)>5000:raise ValueError("반환량이 큽니다. 조건을 좁혀 주세요.")
            selections=q.selections.get(i,[])
            if len(selections)==1:
                kind,args=selections[0]
                searches[i]=dict(name=kind,args={k:v for k,v in args.items() if k!="limit"})
            if len(q.filters.get(i,[]))==1:filters[i]=q.filters[i][0]
            if any(dep in blocked for dep in node["after"]):blocked.add(i)
            data[i]=rows
            result=rows
            if not rows and op not in {"filter","join"}:
                q.warnings.append(f"{i}단계에서 일치 자료를 확인하지 못했습니다.")
                blocked.add(i)
            label=node["goal"]+f" · {len(rows):,}행"
            if count_only:label=total_label(kind,args,hits)
            if op=="similar" and s.get("domain")=="company":
                label=f"사업 설명이 비슷한 기업 후보 · {len(rows)}곳"
                q.notes.append("기업 후보는 업종·사업 설명의 유사도 기준입니다. 개별 기업과 특정 사건의 관련성은 별도 근거가 필요합니다.")
            if op=="news_counts" and s.get("term"):
                label=s["term"]+" · "+label
            if op=="papers" and "term" in s:
                hits=next((t["matched"] for t in q.trace[start:] if "matched" in t),None)
                order="피인용 순위 · 동률 포함 " if "top_cited" in s else ""
                label=s["term"]+" 논문 · "+(f"일치 {hits:,}편 중 " if hits is not None else "")+order+f"{len(rows)}편 조회"
            hits=next((t.get("matched") for t in q.trace[start:] if "matched" in t),None)
            if op in ("news","patents") and hits is not None and i in searches:
                label=f"{node['goal']} · 전체 {hits:,}건 일치 · {len(rows):,}건 표시"
            if op=="rollup" and s.get("key")=="citations":
                label+=f" · 피인용 수 확인 {sum(r['n'] for r in rows):,}편"
            if len(rows)>200:label+=" (화면에는 앞 200행)"
            if op=="filter" and not rows:label+=" · 조건 충족 없음"
            if rows and any(rows):
                if op=="news" and parent and "sample_cn" in parent[0]:
                    # Keep the complete article rows in the report for evidence and follow-ups.
                    visible=[{k:r.get(k) for k in ("title","company","basis","date","media","mention","url")} for r in rows]
                    blocks.append(table("선정 기업의 뉴스 · "+str(len(rows))+"건",visible))
                else:
                    blocks.append(table(label,rows))
                blocks[-1]["step"]=i
                if op=="join" and s["from"] in searches and s["right"] in searches:
                    for key,source_id in (("count",s["from"]),("right_count",s["right"])):
                        term=searches[source_id]["args"].get("term")
                        if term and key in blocks[-1]["keys"]:
                            blocks[-1]["columns"][blocks[-1]["keys"].index(key)]=term+" 건수"
                    if s.get("how","inner")=="inner":q.notes.append("조인 표에는 양쪽에서 확인된 공통 기간만 포함합니다.")
                if op=="rollup" and s.get("key")=="citations":
                    for key,name in (("n","피인용 수 확인"),("count","논문 수"),("sum","피인용 합계"),("mean","평균 피인용")):
                        if key in blocks[-1]["keys"]:blocks[-1]["columns"][blocks[-1]["keys"].index(key)]=name
                if frames is not None and i not in blocked:
                    entry=dict(rows=rows,sources=list(dict.fromkeys(q.notes)),result_complete=True)
                    if i in searches:
                        entry["selection"]=searches[i]
                        blocks[-1]["documentSource"]=searches[i]["name"]
                        args=searches[i]["args"]
                        if args.get("term"):
                            blocks[-1]["searchTerm"]=args["term"]
                            blocks[-1]["searchField"]=args.get("field")
                        blocks[-1]["canCompareTerm"]=bool(args.get("term") and not args.keys()&{"codes","entity","months","window"})
                    if i in filters:entry["news_filter"]=filters[i]
                    frames[i]=entry
                if op in ("news","papers","patents","similar") and "title" in rows[0]:
                    blocks[-1]["rowLinks"]=[r.get("url") for r in rows[:200]]
            elif op=="filter":blocks.append(dict(kind="text",title=label,value="조건에 맞는 행이 없습니다."))
            missing=any(t.get("missing") for t in q.trace[start:])
            if rows and "size_code" in rows[0] and op in ("business","rank","filter"):
                # A valid ranking can still lack some of the requested columns for a winner.
                narrowed=any(t.get("from")==i and t["op"] in {"rank","filter","stats"} for t in steps)
                if not narrowed:
                    absent={key:sum(r.get(key) in (None,"") for r in rows) for key in rows[0] if key in BUSINESS}
                    detail=", ".join(f"{BUSINESS[key]} {n}행" for key,n in absent.items() if n)
                    if detail:
                        missing=True
                        q.omissions.append("미확인 또는 비교 제외 · "+detail)
            node.update(status="일부 확인" if i in blocked or missing else "완료",output=label)
            node["rowCount"]=len(rows)
        except (KeyError,TypeError,ValueError,ArithmeticError) as exc:
            why=str(exc) if isinstance(exc,ValueError) else "입력 열 또는 형식을 확인해 주세요."
            node.update(status="중단",output=why)
            blocked.add(i)
            q.warnings.append(f"{i}단계 · {why}")
        finally:
            if op!="summary":node["calls"]=len(q.trace)-start
            if on_update:
                on_update(dict(kind="step",node=node.copy(),blocks=progress_blocks(blocks[block_start:])))
    tables=[b for b in blocks if b["kind"]=="table"]
    if highlights:
        for t in tables:
            t["fold"]=True
        blocks=highlights+blocks
    elif len(tables)>1:
        for t in tables[:-1]:t["fold"]=True
    if steps[-1].get("target") not in {"synthesis","company_report"}:
        blocks=ranking_summary(steps,data,q.trace)+blocks
    notes=list(dict.fromkeys(q.notes))
    if notes:blocks.append(dict(kind="text",title="자료 범위와 계산 기준",value="\n".join(notes),fold=True))
    q.warnings.extend(q.omissions)
    if verify_scope:q.warnings.extend(record_issues(steps,data,sector_report=q.sector_report))
    state="partial" if blocked or q.warnings else "complete"
    diagnostics=list(dict.fromkeys(q.warnings))
    value=dict(state=state,heading="조회·분석 결과" if state=="complete" else "확인 가능한 결과",blocks=blocks,
               note=" / ".join(diagnostics),executionPlan=plan,trace=q.trace,
               timing=dict(mcp_calls=len(q.trace),calculation_count=sum(n["kind"]=="compute" and n["status"]=="완료" for n in plan["nodes"])))
    output=dict(rows=result,sources=notes,result_complete=state=="complete" and bool(result))
    selection=news_filter(q.trace)
    if selection:
        output["news_filter"]=selection
    if frames and state=="complete":
        latest=frames[max(frames)]
        if latest.get("selection"):output["selection"]=latest["selection"]
        if latest.get("news_filter"):output["news_filter"]=latest["news_filter"]
    return value,output
