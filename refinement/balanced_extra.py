"""Alternative train-only requests for independent branches, linked records and comparisons."""

from functools import lru_cache as _release_cache

@_release_cache(maxsize=1)
def _release_wording():
    import json
    import os
    from pathlib import Path
    local = Path(__file__).with_name('balanced_extra.py.wording.json')
    if local.is_file():
        return json.loads(local.read_bytes())
    package = os.environ.get("MCP_PRIVATE_DATA")
    if package:
        return json.loads((Path(package) / 'project/refinement/balanced_extra.py.wording.json').read_bytes())
    raise FileNotFoundError("Restore the private dataset or set MCP_PRIVATE_DATA to its checkout.")

from balanced_tasks import Trace,Unavailable,need,enroll,listing,agg,CO,PAT,LIST,NEWS,PAPER,DOC
from common import data_digest
from data import question


def probe(src,label,idx):
    method,num=label.split("-");d=int(num)
    bases=sorted(src.bases,key=lambda a:data_digest(["additional",42,label,idx,a[0]]))
    g=Trace(src)
    if method=="period":row=periods(g,bases,idx,d)
    elif method=="sibling":row=sibling(g,bases,idx,d)
    elif method=="rank":row=rank(g,bases,idx,d)
    elif method=="article":row=article(g,bases,idx,d)
    else:raise ValueError("Unknown train design")
    key=question(row)
    need(row["id"] not in src.exclude and key not in src.qs and not src.held.overlaps(key))
    src.qs.add(key)
    return row


def periods(g,bases,i,d):
    k=2+i%2;stocks=bases[:k]
    if d==1:
        intro="종목코드 "+"·".join(x[0] for x in stocks)+" 기업의"
        predecessors=[[] for x in stocks]
    elif d==2:
        intro="사업자번호 "+"·".join(x[1] for x in stocks)+"의 회사명·업종을 각각 확인하고 각 조회 결과에 나온 종목코드를 이용해"
        predecessors=[enroll(g,rec,2)[1] for rec in stocks]
    else:raise ValueError("bad period task")
    start=2021+(i//2)%2
    kind=(i//4)%3
    periods=[(yy,yy+1) for yy in range(start,start+3)]
    caps=[2,1,2] if kind==1 else [2]*3
    for seed,after in zip(stocks,predecessors):
        stock=seed[0]
        for j,(a,b) in enumerate(periods):
            g.add(LIST,{"stock_code":stock,"date_from":f"{a}-01-01","date_to_exclusive":f"{b}-01-01",
                "term":"","ipc_prefix":"","limit":caps[j]},f"{a}년 출원 표본과 해당 연도 표본 일치 수 확인",after)
    text=(f"{intro} 연도별 특허 표본을 대조하려 합니다. {start}년, {start+1}년, {start+2}년 각 연도에 대해 "
          "각 기업별로 해당 연도 1월 1일 이상 다음 해 1월 1일 미만 최신 출원 목록과 표본 내 일치 건수를 따로 확인해 주세요. "
          +("가운데 연도만 최대 1건, 첫해와 마지막 해는 연도마다 최대 2건입니다. " if kind==1 else "회사·연도 한 조합마다 최대 2건입니다. ")+
          "해당 연도에 반환된 특허가 없어도 나머지 연도와 다른 회사를 빠짐없이 조사해 주세요.")
    return g.row(text,"period-"+str(d),[r[-1] for r in stocks])


def sibling(g,bases,i,d):
    k=2+(d<=3 and i%3==0)
    chosen=[]
    for rec in bases[:80]:
        out=g.source.fetch(LIST,'{"stock_code":"'+rec[0]+'","date_from":"2021-01-01","date_to_exclusive":"2025-01-01","limit":3}')
        if len(out["rows"])>=3:chosen.append(rec)
        if len(chosen)==k:break
    need(len(chosen)==k)
    if d==2:
        intro="종목코드 "+"·".join(x[0] for x in chosen)+" 각 기업에 대해"
    else:
        intro="사업자번호 "+"·".join(x[1] for x in chosen)+"으로 각각 기업명과 업종을 확인하고 각 결과의 종목코드로"
    style=(i//2)%4
    ranks=[[0,2],[1,2],[0,1],[0,1,2]][style]
    phrase=["첫 번째와 세 번째","첫 번째를 제외한 나머지","앞의 두","세"][style]
    for rec in chosen:
        stock,after,_=enroll(g,rec,1 if d==2 else 2)
        if d==4:
            rid,cnt=agg(g,stock,2021,after)
            after=[rid]
            cap=3 if sum(cnt.values())>=3 else 1
            need(cap==3)
        rid,lst=listing(g,stock,2021,3,after)
        for pos in ranks:
            pat=lst["rows"][pos]["applicate_number"]
            g.add(PAT,{"applicate_number":pat},f"회사별 {pos+1}번째 출원 본문에서 해결수단 확인",[rid])
    extra=(" 각 사의 2021~2024년 연도별 출원 건수와 합계를 구하세요. 합계가 3건 이상인 기업에 한해" if d==4 else "")
    text=(f"{intro}{extra} 2021-01-01 이상 2025-01-01 미만 최신 출원 3건과 표본 일치 수를 회사별로 확보해 주세요. "
          f"회사마다 그 회사의 목록 중 {phrase} 건을 각각 상세 조회해 문서별 기술적 문제, 해결 수단 및 기대 효과를 뽑아 주세요. "
          "기업 간 순위는 합치지 말고 개별 목록의 반환 순서를 쓰세요.")
    return g.row(text,"sibling-"+str(d),[r[-1] for r in chosen])


def rank(g,bases,i,d):
    rec=bases[0];stock=rec[0]
    need(2<=d<=5)
    stock,after,intro=enroll(g,rec,min(3,d-1))
    if d==5:
        rid,vals=agg(g,stock,2021,after)
        need(sum(vals.values())>=2)
        intro+=" 2021~2024년의 연도별 전체 출원 건수와 합계를 확인하고 합계가 2건 이상이면"
        after=[rid]
    rid,lst=listing(g,stock,2021,4,after)
    rows=lst["rows"];need(len(rows)>=3)
    dates=[x["application_date"] for x in rows]
    ipc=[len(x["ipc_codes"] or []) for x in rows]
    registered=[x["reg_status"]=="등록" for x in rows]
    modes=[("IPC 코드가 가장 적은",ipc,False),("IPC 코드가 가장 많은",ipc,True),
           ("발명 제목의 글자 수(공백과 기호 포함)가 가장 짧은",[len(x["title"]) for x in rows],False),
           ("출원일이 가장 이른",dates,False),("등록 상태가 ‘등록’인",[int(x) for x in registered],True)]
    rule,values,big=modes[i%len(modes)]
    if i%len(modes)==4:need(any(registered))
    choice=(max if big else min)(values)
    tied=[k for k,v in enumerate(values) if v==choice]
    pos=tied[-1] if (i//len(modes))%2 else tied[0]
    tie="아래쪽" if (i//len(modes))%2 else "위쪽"
    pat=rows[pos]["applicate_number"]
    if d>=4:need(pat!=rec[2])
    g.add(PAT,{"applicate_number":pat},"비교 기준과 동률 순서에 부합하는 특허의 기술적 문제 및 해결수단 확인",[rid])
    text=(intro+" 2021-01-01 이상 2025-01-01 미만의 최신 출원 최대 4건과 표본 일치 수를 확보해 주세요. "
          f"반환된 목록에서 {rule} 특허 한 건을 고르세요. 여러 건이면 그중 목록의 가장 {tie} 항목을 택합니다. "
          "선택한 문서의 본문에서 기술적 문제·해결수단·효과를 뽑아 주세요.")
    return g.row(text,"rank-"+str(d),[rec[-1]])


def article(g,bases,i,d):
    rec=bases[0];need(2<=d<=5)
    stock,biz,pat,_=rec
    if d==2:
        t=g.source.fetch(PAT,'{"applicate_number":"'+pat+'"}')["metadata"]["invention_title"]
        intro=f"논문 검색어는 ‘{t}’입니다."
        before=[]
    else:
        if d>=4:
            stock,after,start=enroll(g,rec,d-3)
            rid,out=listing(g,stock,2021,2,after)
            need(out["rows"])
            pat=out["rows"][0]["applicate_number"]
            intro=start+" 2021-01-01 이상 2025-01-01 미만 최신 특허 최대 2건과 표본 일치 수를 구해 주세요. 첫 특허의"
            pre=[rid]
        else:
            pre=[];intro=f"출원번호 {pat}의"
        rid,out=g.add(PAT,{"applicate_number":pat},"특허 기술적 문제 및 해결수단, 공식 발명 제목 확보",pre)
        t=out["metadata"]["invention_title"]
        intro+=" 본문에서 문제와 해결수단을 읽고, 이 특허의 상세 메타데이터에 나온 발명 제목 전체를 그대로 논문 검색어로 쓰세요."
        before=[rid]
    need(t and len(t)<130)
    rid,out=g.add(PAPER,{"query":t,"year_from":2010,"year_to":2026,"min_citations":0,"limit":3},
                   "특허 제목의 OR 어휘 검색으로 논문 후보와 일치 수, 인용 수 및 연도 확인",before)
    results=out["rows"];need(len(results)==3)
    v=i%4;field="cited_by_distinct" if v<2 else "pubyear"
    need(all(str(x.get(field)).isdigit() for x in results))
    values=[int(x[field]) for x in results]
    rule=["피인용 수가 가장 적은","피인용 수가 가장 많은","발표 연도가 가장 이른","발표 연도가 가장 최근인"][v]
    target=(max if v%2 else min)(values)
    pos=max(j for j,x in enumerate(values) if x==target)
    g.add(DOC,{"cn":results[pos]["cn"]},"비교 규칙에 해당하는 논문 한 편의 소속, 키워드 및 캡처 초록 확인",[rid])
    text=(intro+(_release_wording()['wording_001'] + f'{rule}' + _release_wording()['wording_002']))
    return g.row(text,"article-"+str(d),[rec[-1]])
