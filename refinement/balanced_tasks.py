"""Train-only probes for sparse strata. The true actions are compiled from each executed snapshot.
No scripted action, identifier, result or error is ever fed to the alpha as an example.
"""
import json
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from common import data_digest
from curriculum import packed
from data import question
from qa_panel import forbidden,HeldoutIndex
from train_replay import train_case

AGG="aggregate_company_patents"
LIST="search_company_patents"
PAT="get_patent"
CO="search_company"
NEWS="search_portal_news"
PAPER="search_papers"
DOC="get_paper"
POINTER={CO:"/rows",AGG:"/year_counts",LIST:"/rows",NEWS:"/rows",PAT:"/metadata",
         PAPER:"/rows",DOC:"/row","get_portal_news":"/row"}


class Unavailable(Exception):
    pass


def need(v):
    if not v:raise Unavailable()


class Trace:
    def __init__(self,source):
        self.source=source
        self.jobs=[]
        self.outputs={}
        self.calls={}
        self.ids=set()

    def add(self,tool,args,goal,after=()):
        rid="r"+str(len(self.jobs)+1)
        assert all(k in self.outputs for k in after)
        key=(tool,packed(args))
        need(key not in self.ids)
        self.ids.add(key)
        value=self.source.fetch(tool,packed(args))
        need("error" not in value and value.get("found",True) and value.get("known_company_in_split",True))
        self.jobs.append({"id":rid,"goal":goal,"tool":tool,"after":list(after)})
        self.calls[rid]={"name":tool,"arguments":args}
        self.outputs[rid]=value
        return rid,value

    def row(self,q,design,parents):
        uid="TRAIN-BAL-"+data_digest([q,self.calls])[:22]
        messages=[self.source.system,{"role":"user","content":q}]
        done=[];pending=[s["id"] for s in self.jobs];ev=[]
        turn=0
        while True:
            ready=[j["id"] for j in self.jobs if j["id"] in pending and set(j["after"])<=set(done)]
            if pending and not ready:raise ValueError("cyclic train graph")
            note={"update":{"done":list(done),"remaining":list(pending),"execute":ready,"evidence":ev},
                  "tool_calls":[self.calls[k] for k in ready]}
            if not turn:note={"plan":self.jobs,**note}
            messages.append({"role":"assistant","content":packed(note)})
            if not pending:break
            outcomes=[];ev=[]
            for i,k in enumerate(ready):
                c=self.calls[k];name=c["name"];cid=f"t{turn}_{i}"
                outcomes.append({"tool":name,"call_id":cid,"arguments":c["arguments"],"output":self.outputs[k]})
                ev.append({"requirement":k,"call_id":cid,"pointer":POINTER[name]})
                done.append(k);pending.remove(k)
            messages.append({"role":"tool","tool_call_id":"t"+str(turn),"content":packed({"results":outcomes})})
            turn+=1
        row={"id":uid,"messages":messages,"supervised_message_indices":list(range(2,len(messages),2)),
             "masked_assistant_indices":[],"balanced_source":"composed_train","design":design,
             "source_train_ids":sorted(set(parents))}
        case=train_case(row)
        assert len(case["gold_calls"])==len(self.jobs) and not case["reference_without_call"]
        assert len(set(n["name"] for n in case["gold_calls"])-self.source.tools)==0
        return row


class Sources:
    def __init__(self,e,pool):
        assert e.backend.SPLIT=="train"
        held_ids,held=forbidden("original")
        self.held=HeldoutIndex(held)
        self.exclude=held_ids
        self.qs={question(row) for row in pool.values()}
        self.records={}
        self.system=None
        for u,row in sorted(pool.items()):
            if row.get("balanced_source") or not u.startswith("SCALE"):continue
            if not self.system:
                cat=json.loads(row["messages"][0]["content"].rsplit("[사용 가능한 MCP 도구]",1)[1])
                if len(cat)==8:
                    self.system=row["messages"][0]
                    self.tools={c["name"] for c in cat}
            for msg in row["messages"]:
                if msg["role"]!="tool":continue
                for obs in json.loads(msg["content"])["results"]:
                    if obs["tool"]!=PAT:continue
                    md=obs["output"].get("metadata") or {}
                    stock=md.get("stock_code");biz=md.get("business_number");pat=md.get("applicate_number")
                    if not all(isinstance(a,str) and a.isdigit() for a in (stock,biz,pat)):continue
                    if len(stock)==6 and len(biz)==10 and len(pat)==13:
                        self.records.setdefault(stock,(stock,biz,pat,u))
        self.bases=sorted(self.records.values(),key=lambda a:data_digest(["train",42,a[0]]))
        assert len(self.bases)>80 and self.system
        @lru_cache(maxsize=3000)
        def fetch(name,args):
            if e.backend.SPLIT!="train":raise ValueError("train split only")
            return e.clean(e.backend.TOOLS[name](**json.loads(args)))
        self.fetch=fetch

    def probe(self,design,idx):
        # The design chooses a task structure. Its actual error, location and eligibility come only from rollout.
        picks=sorted(self.bases,key=lambda a:data_digest(["balanced",42,design,idx,a[0]]))[:8]
        graph=Trace(self)
        family,level=design.split("-");level=int(level)
        if level==1:
            row=parallel(graph,picks,idx,family)
        elif family=="entity":
            row=compare(graph,picks,idx,level)
        else:
            row=follow(graph,picks,idx,family,level)
        uid=row["id"];q=question(row)
        need(uid not in self.exclude and q not in self.qs and not self.held.overlaps(q))
        self.qs.add(q)
        return row


def enroll(g,seed,level):
    stock,biz,pat,u=seed
    pre=[];text=""
    if level==3:
        first,a=g.add(PAT,{"applicate_number":pat},"지정 출원의 본문과 기업 식별정보 확인")
        need(a["metadata"]["stock_code"]==stock and a["metadata"]["business_number"]==biz)
        pre=[first]
        text=f"출원번호 {pat}의 기술적 문제·해결수단과 메타데이터를 읽고 거기 나온 사업자번호로"
    if level>=2:
        lead=a["metadata"]["business_number"] if level==3 else biz
        rid,co=g.add(CO,{"company_name":"","business_number":lead,"limit":10},
                     "사업자번호로 업종 및 종목코드 확인",pre)
        need(len(co["rows"])==1 and co["rows"][0]["stock_code"]==stock)
        text=(text or f"사업자번호 {biz}로")+" 기업명·업종을 확인하세요. 이 기업 조회 결과의 종목코드로"
        pre=[rid]
        stock=co["rows"][0]["stock_code"]
    else:
        text=f"종목코드 {stock} 기업의"
    return stock,pre,text


def agg(g,stock,y,pre):
    rid,a=g.add(AGG,{"stock_code":stock,"year_from":y,"year_to":2024},
                f"{y}~2024년 전체 출원번호 기준 연도별 건수 확인",pre)
    cnt={v["year"]:v["distinct_applications"] for v in a["year_counts"]}
    need(set(cnt)==set(range(y,2025)) and all(isinstance(v,int) for v in cnt.values()))
    return rid,cnt


def listing(g,stock,y,n,pre):
    return g.add(LIST,{"stock_code":stock,"date_from":f"{y}-01-01","date_to_exclusive":"2025-01-01",
                  "ipc_prefix":"","term":"","limit":n},"기간과 상한에 맞는 최신 특허 목록 및 표본 일치 수 확보",pre)


def parallel(g,picks,i,kind):
    k=3+i%2
    sel=picks[:k]
    codes="·".join(x[0] for x in sel)
    if kind=="filter":
        dates=("2021-04-01","2022-07-01","2021-10-01","2022-01-01")
        stops=(("2024-03-31","2024-04-01"),("2023-12-31","2024-01-01"),
               ("2024-06-30","2024-07-01"),("2024-09-30","2024-10-01"))
        titles=[]
        for j,(stock,_,_,_) in enumerate(sel):
            y=(j+i)%4;end,stop=stops[(i+3*j)%4];cap=1+(i+2*j)%4
            titles.append(f"{stock}은 {dates[y]}~{end}에 최대 {cap}건")
            g.add(LIST,{"stock_code":stock,"term":"","ipc_prefix":"","limit":cap,
               "date_from":dates[y],"date_to_exclusive":stop},f"{stock} 지정 기간의 최신 출원 표본 확인")
        q="투자 검토용으로 다음 종목코드별 특허 목록과 표본 일치 수를 확인해 주세요. "+", ".join(titles)+". 각 기간은 양 끝 날짜를 모두 포함하고 출원일·출원번호 역순입니다."
        if i%3!=2:
            for stock,*_ in (sel[0],sel[-1]):agg(g,stock,2022,[])
            q+=" 별도로 첫 기업과 마지막 기업은 2022~2024년 연간 전체 출원 수도 각각 확인해 주세요."
    else:
        n=3+i%2
        for stock,*_ in sel:agg(g,stock,2021+i%2,[])
        for stock,*_ in sel:listing(g,stock,2022,2,[])
        extra=picks[k:k+1+i%3]
        for _,_,pat,_ in extra:g.add(PAT,{"applicate_number":pat},f"별도 지정 출원 {pat}의 해결수단과 효과 확인")
        q=(f"종목코드 {codes}의 검토표를 준비합니다. 각 사의 {2021+i%2}~2024년 연도별 전체 출원 건수와 합계를 확인해 주세요. "
           f"별도 출원번호 {'·'.join(a[2] for a in extra)}의 기술적 해결수단과 효과도 문서별로 확인해 주세요. "
           "검토표에 넣을 표본은 앞의 모든 종목에 대해 각각 2022-01-01 이상 2025-01-01 미만 최신 출원 2건입니다. 목록과 표본 일치 수도 종목별로 부탁합니다.")
        sel=sel+extra
    return g.row(q,kind+"-1",[x[-1] for x in sel])


def compare(g,picks,i,d):
    sel=picks[:2+(i%3==0)]
    y=2021+(i//3)%2;values=[];ids=[];intro=[]
    for rec in sel:
        stock,pre,text=enroll(g,rec,d-1)
        intro.append(text)
        rid,counts=agg(g,stock,y,pre)
        ids.append(rid);values.append(counts)
    v=i%5
    funcs=[lambda x:x[2024]-x[y],lambda x:abs(x[2024]-x[y]),lambda x:sum(x.values()),
           lambda x:x[2024]-x[2023],lambda x:max(x.values())-min(x.values())]
    rules=[f"2024년 건수에서 {y}년 건수를 뺀 값",f"2024년과 {y}년 건수 차이의 절댓값",
           "조사 기간의 연간 건수 합계","2024년 건수에서 2023년 건수를 뺀 값","기간 내 최다 연도와 최소 연도의 건수 차이"]
    values=list(map(funcs[v],values));small=(i//2)%2
    j=values.index((min if small else max)(values))
    lead=["종목코드 ","사업자번호 ","출원번호 "][d-2]+"·".join(rec[d-2] for rec in sel)
    how=["각 종목","각 사업자번호로 기업명과 업종을 각각 확인하고 반환된 각 종목코드",
         "각 특허의 문제·해결수단과 사업자번호를 확인한 다음, 그 사업자번호별로 기업명과 업종을 조회하고 거기서 확인한 각 종목코드"][d-2]
    q=(f"{lead} 순으로 비교할게요. {how}에 대해 {y}~2024년의 연도별 전체 출원 수를 확인해 주세요. "
       f"{rules[v]}이 가장 {'작은' if small else '큰'} 기업 한 곳만 후속 검토합니다. 동률은 안내한 순서가 빠른 쪽을 택하세요. "
       f"선정 기업은 {y}-01-01 이상 2025-01-01 미만의 최신 출원 최대 3건과 표본 일치 수까지 확인해 주세요.")
    listing(g,sel[j][0],y,3,ids)
    return g.row(q,"entity-"+str(d),[r[-1] for r in sel])


def follow(g,picks,i,f,d):
    seed=picks[0];y=2021+int(i%4==3)
    if f=="filter":
        stock,pre,text=enroll(g,seed,d-1 if d<5 else 3)
        if d==5:
            # Stock-code membership and the first year of the filing window are both observed before aggregation.
            first,out=listing(g,stock,2021,3,pre)
            need(out["rows"])
            y=int(out["rows"][-1]["application_date"][:4])
            need(2021<=y<=2023)
            pre=[first]
            text+=" 2021-01-01 이상 2025-01-01 미만 최근 출원 최대 3건을 찾고 그중 마지막 항목의 출원 연도를 시작 연도로 삼아"
        rid,counts=agg(g,stock,y,pre)
        source="시작 연도" if d==5 else f"{y}년"
        part=f" {source}부터 2024년까지 전체 출원 건수를 연도별로 조회해 주세요." if d<5 else " 2024년까지 연도별 전체 출원 건수를 확인해 주세요."
        a=counts[2024];b=counts[y]
        check=[(a>b,"2024년 건수가 첫해보다 많으면"),(a<b,"2024년 건수가 첫해보다 작으면"),
               (sum(counts.values())>=10,"기간 중 총출원 수가 10건 이상이면"),
               (a>=counts[2023],"2024년 건수가 2023년 이상이면")][i%4]
        cond,expr=check
        cap1,cap2=((3,1) if (i//4)%2 else (1,3))
        period=("2025-11-01","2026-02-01") if cond else ("2026-02-01","2026-05-01")
        q=(text+part+f" {expr} 2025-11-01 이상 2026-02-01 미만의 포털 최신 기사 최대 {cap1}건, "
           f"그렇지 않으면 2026-02-01 이상 2026-05-01 미만의 포털 최신 기사 최대 {cap2}건을 조회해 주세요. "
           "해당 업체만 대상으로 하고 검색어 제한은 없습니다. 조건에 맞는 한 구간만 조회하세요.")
        g.add(NEWS,{"stock_code":stock,"term":"","date_from":period[0],"date_to_exclusive":period[1],
            "limit":cap1 if cond else cap2},"연간 건수를 비교해 해당 기간·상한으로 기업 기사 확인",[rid])
    else:
        start=d-1 if d<5 else 3
        stock,pre,text=enroll(g,seed,start)
        if d==5:
            rid,counts=agg(g,stock,2021,pre)
            y=2021 if counts[2024]>=counts[2023] else 2022
            text+=(" 2021~2024년의 전체 출원 수를 연도별로 확인하세요. 2024년 출원 수가 2023년 이상이면 2021-01-01, "
                  "감소했다면 2022-01-01을 시작일로 정하고, 이 시작일")
            pre=[rid]
        else:text+=f" {y}-01-01"
        n=3+i%2
        rid,lst=listing(g,stock,y,n,pre)
        rows=lst["rows"]
        need(len(rows)>=3)
        if f=="document":
            v=(i//2)%4
            if v==0:idx=[len(rows)-1];rule="반환 목록의 마지막 한 건"
            elif v==1:idx=[1];rule="목록 두 번째 한 건"
            elif v==2:
                idx=[min(range(len(rows)),key=lambda j:rows[j]["applicate_number"])]
                rule="출원번호가 숫자 기준 가장 작은 한 건"
            else:
                idx=[max(range(len(rows)),key=lambda j:len(rows[j]["ipc_codes"] or []))]
                rule="IPC 코드 개수가 가장 많은 한 건(동률이면 목록에서 위에 있는 건)"
        else:
            idx,rule=[([0,len(rows)-1],"목록의 첫 건과 마지막 건"),([1,2],"두 번째와 세 번째 건"),
                      (list(range(1,len(rows))),"첫 번째를 제외한 나머지 전부")][(i//2)%3]
        q=(text+f" 이상 2025-01-01 미만 최신 특허 최대 {n}건과 표본 일치 수를 확인해 주세요. "
           f"이 중 {rule}만 골라 각 출원의 기술적 문제·해결수단·주장 효과를 본문에서 발췌해 주세요.")
        for j in idx:
            target=rows[j]["applicate_number"]
            if start==3:need(target!=seed[2])
            g.add(PAT,{"applicate_number":target},"목록에서 요청한 순위의 특허 본문과 효과 확인",[rid])
    return g.row(q,f+"-"+str(d),[seed[-1]])
