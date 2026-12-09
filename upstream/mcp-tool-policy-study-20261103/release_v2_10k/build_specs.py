"""Astra-authored executable request/answer specifications; OSS authors the user wording."""
import os,sys,json,hashlib,random,collections,copy,time,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SPLIT=sys.argv[1] if len(sys.argv)>1 else "train"
os.environ["KTL_BENCHMARK_SPLIT"]=SPLIT
import replay_server as m
from jsonschema import validate
CAT=json.loads((ROOT/"tool_catalog.json").read_text())
SCHEMAS={x["name"]:x["input_schema"] for x in CAT}
DOMAINS={n:("company" if n=="search_company" else "patent" if "patent" in n else "papers" if "paper" in n else "news") for n in m.TOOLS}
FAMILIES=["parallel_join","serial_chain","parallel_then_depth","depth_then_parallel"]
CACHE={}
def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"))
def digest(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def ptr(x,path):
    for part in path.strip("/").split("/") if path else []:
        part=part.replace("~1","/").replace("~0","~")
        x=x[int(part)] if isinstance(x,list) else x[part]
    return x
def ref(call,path):return {"$ref":{"call_id":call,"pointer":path}}
def execute(name,args):
    key=canonical([name,args])
    if key not in CACHE:
        validate(args,SCHEMAS[name]);CACHE[key]=m.TOOLS[name](**args)
    return copy.deepcopy(CACHE[key])
def sentence(s,cap=240):
    if not isinstance(s,str) or not s.strip():return None
    return s.strip()[:cap]
def oracle(nodes):
    fields=[];parts=[];facts=[];notes=set();pat_details=[];paper_details=[]
    for n in nodes:
        o=n["output"];name=n["name"];cid=n["id"];r={"call_id":cid,"tool":name,"source":o.get("source")}
        def fact(label,value,path):
            facts.append({"label":label,"value":value,"evidence":[{"call_id":cid,"pointer":path}]})
        if name=="search_company":
            r.update(matched=o["total_matched_in_snapshot"],companies=o["rows"])
            parts.append("기업 조회에서 "+", ".join(x["company_name"]+"(종목코드 "+x["stock_code"]+", 업종 "+str(x.get("sector") or "미제공")+")" for x in o["rows"])+"을 확인했습니다.")
            fact("기업 일치 수",r["matched"],"/total_matched_in_snapshot")
        elif name=="aggregate_company_patents":
            ys=o["year_counts"];r.update(year_counts=ys,total=o["total"],filters=o["filters"])
            if ys:
                delta=ys[-1]["distinct_applications"]-ys[0]["distinct_applications"]
                r["last_minus_first"]=delta
                r["comparison_years"]=[ys[0]["year"],ys[-1]["year"]]
                facts.append({"label":"마지막 연도 출원 수 - 첫 연도 출원 수","value":delta,"operation":"subtract",
                    "operands":[{"call_id":cid,"pointer":"/year_counts/"+str(len(ys)-1)+"/distinct_applications"},{"call_id":cid,"pointer":"/year_counts/0/distinct_applications"}]})
                parts.append("출원인 APT·특허 유형 10의 중복 출원번호 제거 집계는 "+", ".join(str(x["year"])+"년 "+str(x["distinct_applications"])+"건" for x in ys)+"이며, 합계 "+str(o["total"])+"건, 마지막 연도와 첫 연도의 차이는 "+str(delta)+"건입니다.")
            fact("기간 내 출원 합계",o["total"],"/total")
        elif name=="search_company_patents":
            r.update(matched_selected_count=o["matched_selected_count"],returned_count=len(o["rows"]),patents=o["rows"])
            parts.append("수집된 특허 표본에서 조건에 맞는 문서는 "+str(o["matched_selected_count"])+"건이며, 응답에는 "+str(len(o["rows"]))+"건이 반환됐습니다. 반환 순서는 "+", ".join(x["applicate_number"]+"("+x["title"]+")" for x in o["rows"])+"입니다.")
            fact("선별 표본에서 일치한 특허 수",o["matched_selected_count"],"/matched_selected_count")
            notes.add("특허 검색 결과는 회사당 최대 4건의 선별 표본이며 전체 또는 전역 최신 특허 목록이 아닙니다.")
        elif name=="get_patent":
            r["found"]=o["found"]
            if o["found"]:
                meta=o["metadata"];r.update(metadata=meta,ipc_codes=o["ipc_codes"],detail=o["detail"],field_metadata=o["field_metadata"])
                r["verbatim_excerpts"]={k:sentence(v) for k,v in o["detail"].items()}
                r["missing_detail_fields"]=[k for k,v in o["detail"].items() if not v]
                r["adapter_clipped_fields"]=[k for k,v in o["field_metadata"].items() if v["truncated_by_adapter"]]
                r["upstream_clipped_fields"]=[k for k,v in o["field_metadata"].items() if v["source_chars"] is not None and v["source_chars"]>v["captured_chars"]]
                pat_details.append((cid,o))
                txt="특허 "+meta["applicate_number"]+" «"+meta["invention_title"]+"»의 수집 상태는 "+str(meta.get("reg_status"))+"이고, IPC는 "+", ".join(o["ipc_codes"])+"입니다."
                for k,label in [("problem","제시한 문제"),("solution","제시한 해결수단"),("effects","문서가 주장하는 효과")]:
                    quote=r["verbatim_excerpts"][k]
                    txt+=" "+label+" 발췌: «"+quote+"»." if quote else " "+label+" 본문은 제공되지 않았습니다."
                txt+=" 누락된 상세 필드: "+(", ".join(r["missing_detail_fields"]) or "없음")+"; 어댑터에서 잘린 필드: "+(", ".join(r["adapter_clipped_fields"]) or "없음")+"; 원천 길이보다 짧게 수집된 필드: "+(", ".join(r["upstream_clipped_fields"]) or "확인된 항목 없음")+"."
                parts.append(txt)
                fact("특허 출원번호",meta["applicate_number"],"/metadata/applicate_number")
                notes.add("특허의 효과 문구는 해당 문서의 주장입니다. 독립적인 성능 검증이나 사업화 성과를 뜻하지 않습니다.")
        elif name=="search_papers":
            r.update(matched_snapshot_count=o["matched_snapshot_count"],returned_count=len(o["rows"]),papers=o["rows"])
            vals=[x["cited_by_distinct"] for x in o["rows"]]
            r["returned_citation_sum"]=sum(vals)
            r["returned_citation_range"]=(max(vals)-min(vals)) if vals else None
            parts.append("논문 분할 스냅샷의 어휘 검색 일치 수는 "+str(o["matched_snapshot_count"])+"편이며 "+str(len(o["rows"]))+"편을 반환했습니다. 반환 논문의 피인용 수는 "+", ".join(x["cn"]+" "+str(x["cited_by_distinct"])+"회" for x in o["rows"])+". 피인용 수의 단순 합은 "+str(sum(vals))+"회입니다.")
            fact("스냅샷 논문 검색 일치 수",o["matched_snapshot_count"],"/matched_snapshot_count")
            facts.append({"label":"반환 논문의 피인용 수 단순 합","value":sum(vals),"operation":"sum","operands":[{"call_id":cid,"pointer":"/rows/"+str(i)+"/cited_by_distinct"} for i in range(len(vals))]})
            notes.add("피인용 수는 citing.to_paper로 들어오는 DISTINCT from_paper 수입니다. 논문별 피인용 수의 합은 여러 논문 사이의 공통 인용문헌을 중복 제거한 수가 아닙니다.")
            notes.add("논문 후보는 분할 스냅샷의 OR 어휘 검색 결과이며 기술적 유사성·기업 소유·저자 소속을 확정하지 않습니다.")
        elif name=="get_paper":
            r["found"]=o["found"]
            if o["found"]:
                x=o["row"];r["paper"]=x;r["abstract_excerpt"]=sentence(x.get("abstract"),400);paper_details.append((cid,o))
                parts.append("논문 "+x["cn"]+" «"+x["title"]+"»는 "+str(x["pubyear"])+"년 자료이며 피인용 수는 "+str(x["cited_by_distinct"])+"회입니다. 초록 발췌: «"+str(r["abstract_excerpt"] or "본문 미제공")+"».")
                fact("논문의 피인용 수",x["cited_by_distinct"],"/row/cited_by_distinct")
        elif name=="search_portal_news":
            r.update(matched_captured_count=o["matched_captured_count"],returned_count=len(o["rows"]),full_window_count_distinct_url=o["full_window_count_distinct_url"],articles=[{k:x.get(k) for k in ("url_md5","title","date","url")} for x in o["rows"]],full_count_scope=o["full_count_scope"])
            parts.append("분할된 뉴스 사본의 검색 일치 수는 "+str(o["matched_captured_count"])+"건이고 "+str(len(o["rows"]))+"건을 반환했습니다. 전체 기간의 별도 URL 중복 제거 집계는 "+(str(o["full_window_count_distinct_url"])+"건입니다." if o["full_window_count_distinct_url"] is not None else "이 조회 조건에서 제공되지 않았습니다."))
            fact("수집 뉴스 일치 수",o["matched_captured_count"],"/matched_captured_count")
            notes.add("뉴스의 수집 사본 일치 수와 전체 기간의 별도 집계는 모집단이 다릅니다. null 집계와 빈 검색 결과를 전체 뉴스 0건으로 해석하지 않습니다.")
        elif name=="get_portal_news":
            r["found"]=o["found"]
            if o["found"]:
                x=o["row"];r["article"]={k:x.get(k) for k in ("url_md5","title","date","url","media")};r["content_excerpt"]=sentence(x.get("content"),400)
                parts.append("뉴스 «"+x["title"]+"»의 수집 발행일은 "+str(x.get("date"))+"입니다. 기사 발췌: «"+str(r["content_excerpt"] or "본문 미제공")+"».")
                notes.add("뉴스는 기사에 서술된 내용의 근거이며 특허·논문의 성과에 관한 독립적인 검증이나 인과 증거가 아닙니다.")
        fields.append(r)
    comparison={}
    if len(pat_details)>=2:
        a,b=pat_details[:2];sa=set(a[1]["ipc_codes"]);sb=set(b[1]["ipc_codes"])
        comparison["patent_ipc"]={"call_ids":[a[0],b[0]],"common":sorted(sa&sb),"only_first":sorted(sa-sb),"only_second":sorted(sb-sa)}
        parts.append("두 특허의 공통 IPC는 "+(", ".join(sorted(sa&sb)) or "없음")+"이며, 분류코드의 겹침 자체가 기술적 동등성을 증명하지는 않습니다.")
    if len(paper_details)>=2:
        a,b=paper_details[:2];v=a[1]["row"]["cited_by_distinct"]-b[1]["row"]["cited_by_distinct"]
        comparison["paper_citation_difference"]={"call_ids":[a[0],b[0]],"first_minus_second":v}
        parts.append("상세 조회한 두 논문의 피인용 수는 첫 번째에서 두 번째를 빼면 "+str(v)+"회 차이입니다.")
    notes.add("본문은 수집된 원문·발췌 범위에 한정됩니다. 누락이나 잘림은 반환된 메타데이터에 따라 해석해야 합니다.")
    links=[];link_text=[]
    for target in nodes:
        if target["name"]=="search_papers":
            query=target["arguments"]["query"]
            for source in nodes:
                candidates=[]
                if source["name"]=="get_patent" and source["output"]["found"]:
                    candidates=[(source["output"]["metadata"]["invention_title"],"/metadata/invention_title",source["output"]["metadata"]["applicate_number"])]
                elif source["name"]=="search_company_patents":
                    candidates=[(x["title"],"/rows/"+str(i)+"/title",x["applicate_number"]) for i,x in enumerate(source["output"]["rows"])]
                hit=next((x for x in candidates if x[0]==query),None)
                if hit:
                    links.append({"kind":"patent_title_to_paper_search","from_call":source["id"],"from_pointer":hit[1],"to_call":target["id"],"to_argument":"query","value":query,"semantic_relationship_proven":False})
                    link_text.append("특허 "+hit[2]+"의 제목을 논문 검색어와 연결했고, 그 검색에서 분할 스냅샷 후보 "+str(target["output"]["matched_snapshot_count"])+"편이 일치했습니다.")
                    break
        if target["name"]=="search_portal_news" and target["arguments"].get("term"):
            term=target["arguments"]["term"]
            for source in nodes:
                if source["name"]!="search_papers":continue
                hit=next(((i,x) for i,x in enumerate(source["output"]["rows"]) if x["title"]==term),None)
                if hit:
                    links.append({"kind":"paper_title_to_news_search","from_call":source["id"],"from_pointer":"/rows/"+str(hit[0])+"/title","to_call":target["id"],"to_argument":"term","value":term,"semantic_relationship_proven":False})
                    link_text.append("논문 "+hit[1]["cn"]+"의 제목을 해당 기업 뉴스의 추가 검색어로 사용한 결과, 수집 기사 "+str(target["output"]["matched_captured_count"])+"건이 일치했습니다.")
        if target["name"] in ("search_company_patents","search_portal_news"):
            code=target["arguments"]["stock_code"]
            for source in nodes:
                if source["name"]!="search_company":continue
                hit=next(((i,x) for i,x in enumerate(source["output"]["rows"]) if x["stock_code"]==code),None)
                if hit:
                    links.append({"kind":"company_stock_code_to_source_query","from_call":source["id"],"from_pointer":"/rows/"+str(hit[0])+"/stock_code","to_call":target["id"],"to_argument":"stock_code","value":code})
                    kind="특허" if target["name"]=="search_company_patents" else "뉴스"
                    link_text.append(hit[1]["company_name"]+"의 확인된 종목코드 "+code+"로 "+kind+" 자료를 연결했습니다.")
    if link_text:
        parts.insert(0,"조회 결과를 엮으면 다음과 같습니다. "+" ".join(dict.fromkeys(link_text))+" 제목을 통한 후보 검색 연결은 실제 기술적 연관성이나 인과관계의 증명이 아닙니다.")
    return {"structured":{"results":fields,"comparisons":comparison,"evidence_links":links},"narrative":"\n\n".join(parts+sorted(notes)),"atomic_facts":facts,"limitations":sorted(notes),
      "authorship":{"model":"gpt-6-astra","method":"Astra-authored executable oracle and evidence-bound Korean renderer; no per-row Astra API call","oss_answer_used":False,"individual_freeform_astra_generation":False}}
def build(c,tier,fam,variant):
    code=c["stock_code"];name=c["company_name"]
    patents=execute("search_company_patents",{"stock_code":code,"limit":4})["rows"]
    if len(patents)<2:raise ValueError("need two patents")
    chosen=patents[variant%len(patents)];query=chosen["title"];app=chosen["applicate_number"]
    nodes=[];known={};public={}
    def add(tool,args):
        cid="call_"+str(len(nodes)+1);deps=[];bindings=[]
        def res(v,key):
            if isinstance(v,dict) and "$ref" in v:
                r=v["$ref"];deps.append(r["call_id"]);bindings.append({"argument":key,**r})
                return ptr(known[r["call_id"]],r["pointer"])
            return v
        actual={k:res(v,k) for k,v in args.items()}
        out=execute(tool,actual)
        node={"id":cid,"name":tool,"arguments_spec":args,"arguments":actual,"depends_on":list(dict.fromkeys(deps)),"bindings":bindings,"output":out,"output_sha256":digest(out)}
        node["level"]=1+max([x["level"] for x in nodes if x["id"] in deps] or [0])
        nodes.append(node);known[cid]=out
        return cid
    def comp():
        public["company_name"]=name
        return add("search_company",{"company_name":name,"limit":10})
    def stocks(x=None):
        if x:
            matches=[i for i,row in enumerate(known[x]['rows']) if row['company_name']==name]
            if len(matches)!=1:raise ValueError('company name did not resolve uniquely by exact name')
            return ref(x,f'/rows/{matches[0]}/stock_code')
        public["stock_code"]=code;return code
    def pat(x=None):
        return add("search_company_patents",{"stock_code":stocks(x),"date_from":"2021-01-01","date_to_exclusive":"2025-01-01","limit":2+variant%2})
    def pd(x=None,index=0):
        if x:return add("get_patent",{"applicate_number":ref(x,"/rows/"+str(index)+"/applicate_number")})
        public["applicate_number"]=app
        return add("get_patent",{"applicate_number":app})
    def ps(x=None,detail=False):
        if x:q=ref(x,"/metadata/invention_title" if detail else "/rows/0/title")
        else:public["paper_query"]=query;q=query
        return add("search_papers",{"query":q,"year_from":[2000,2005,2010][variant%3],"year_to":2026,"min_citations":0,"limit":2+variant%2})
    def pdetail(x,index=0):return add("get_paper",{"cn":ref(x,"/rows/"+str(index)+"/cn")})
    def news(x=None,paper=None):
        args={"stock_code":stocks(x),"date_from":"2025-11-01","date_to_exclusive":"2026-11-03","limit":2+variant%2}
        if paper:args["term"]=ref(paper,"/rows/0/title")
        return add("search_portal_news",args)
    def nd(x):return add("get_portal_news",{"url_md5":ref(x,"/rows/0/url_md5")})
    def agg():
        return add("aggregate_company_patents",{"stock_code":stocks(),"year_from":[2021,2022,2023][variant%3],"year_to":2024})
    if tier==1:
        if fam==0:agg();pat();pd()
        elif fam==1:pd(pat())
        elif fam==2:agg();pd(pat())
        else:
            a=pat();pd(a);pd(a,1)
    elif tier==2:
        if fam==0:pd();ps()
        elif fam==1:pdetail(ps(pat()))
        elif fam==2:
            a=pat();b=ps();pd(a);pdetail(b)
        else:
            b=ps(pat());pdetail(b);pdetail(b,1)
    elif tier==3:
        if fam==0:comp();pd();ps()
        elif fam==1:pdetail(ps(pat(comp())))
        elif fam==2:
            c1=comp();b=ps();a=pat(c1);pdetail(b);pd(a)
        else:
            a=pat(comp());pd(a);ps(a)
    else:
        if fam==0:comp();pd();ps();news()
        elif fam==1:
            c1=comp();a=pat(c1);b=ps(a);news(c1,b)
        elif fam==2:
            c1=comp();b=ps();a=pat(c1);n=news(c1);pdetail(b);pd(a);nd(n)
        else:
            c1=comp();a=pat(c1);pd(a);b=ps(a);n=news(c1);pdetail(b);nd(n)
    domains=sorted(set(DOMAINS[n["name"]] for n in nodes))
    assert len(domains)==tier
    counts=collections.Counter(x["level"] for x in nodes)
    if fam==0:assert len(counts)==1 and counts[1]>=2
    if fam==1:assert all(v==1 for v in counts.values()) and len(counts)>=2
    if fam==2:assert counts[1]>=2 and len(counts)>=2
    if fam==3:assert counts[1]==1 and max(counts.values())>=2
    return {"company_group":code,"company_name":name,"public_inputs":public,"source_domains":domains,"source_count":tier,"graph_family":FAMILIES[fam],
       "max_depth":max(counts),"max_parallel_width":max(counts.values()),"nodes":nodes,"answer_key":oracle(nodes)}
def main():
    out=ROOT/"private";out.mkdir(exist_ok=True)
    cs,p,pa,ns,cnt=m.data()
    counts=collections.Counter(x["stock_code"] for x in p["patent_metadata"])
    pool=sorted([c for c in cs if counts[c["stock_code"]]>=2 and ns.get(c["stock_code"])],key=lambda x:digest(x["stock_code"]))
    target=250 if SPLIT=="train" else 25
    rng=random.Random("astra-toolpolicy-v1-"+SPLIT);rng.shuffle(pool)
    rows=[];fail=0;seen=set()
    for tier in range(1,5):
        quotas=[target//4]*4
        for i in range(target%4):quotas[(tier+i)%4]+=1
        index=0
        for fam,num in enumerate(quotas):
            for j in range(num):
                for attempt in range(len(pool)*4):
                    offset=(index*7+tier*19+fam*31+attempt)%len(pool)
                    c=pool[offset]
                    try:
                        r=build(c,tier,fam,j+attempt*7+tier)
                        key=digest([r["graph_family"],[(n["name"],n["arguments"]) for n in r["nodes"]]])
                        if key in seen:continue
                        seen.add(key);break
                    except (KeyError,IndexError,ValueError):fail+=1
                else:raise RuntimeError("seed candidates exhausted")
                r.update(id=f"KTL-TP1-{SPLIT}-{tier}-{index+1:04d}",split=SPLIT,plan_hash=key)
                rows.append(r);index+=1
    path=out/(SPLIT+".plans.jsonl")
    path.write_text("".join(canonical(r)+"\n" for r in rows))
    report={"split":SPLIT,"rows":len(rows),"company_pool":len(pool),"company_used":len(set(r["company_group"] for r in rows)),"source_counts":dict(collections.Counter(r["source_count"] for r in rows)),"graph_families":dict(collections.Counter(r["graph_family"] for r in rows)),"rejected_candidates":fail,"cached_calls":len(CACHE)}
    (ROOT/(SPLIT+".build_report.json")).write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":main()
