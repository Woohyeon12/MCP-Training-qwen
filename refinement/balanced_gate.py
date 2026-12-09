"""Conditional work is requested only if verified train counts meet the stated business rule."""
from balanced_tasks import Trace,enroll,agg,listing,need,NEWS
from common import data_digest
from data import question


def rule(values,idx):
    years=sorted(values)
    first,last=values[years[0]],values[2024]
    changes=[values[b]-values[a] for a,b in zip(years,years[1:])]
    threshold=[2,3,5,10][(idx//6)%4]
    which=idx%6
    choices=[
        ("연간 건수가 바로 전년보다 줄어든 구간이 한 번이라도 있으면",min(changes)<0),
        (f"첫해와 마지막 해 건수의 차이가 절댓값으로 {threshold}건 이상이면",abs(last-first)>=threshold),
        ("기간 중 어느 한 해의 출원 건수가 기간 전체 합계의 절반을 초과하면",2*max(values.values())>sum(values.values())),
        ("첫해가 0건이 아니고 마지막 해에 첫해 대비 25% 이상 감소했다면",first>0 and 4*(first-last)>=first),
        ("최다 출원 연도의 건수가 조사 기간 연평균의 1.5배 이상이고 합계가 양수라면",
         sum(values.values())>0 and 2*len(years)*max(values.values())>=3*sum(values.values())),
        ("연속된 두 연도 사이에 출원이 감소한 횟수가 증가한 횟수보다 많으면(동률 구간 제외)",
         sum(x<0 for x in changes)>sum(x>0 for x in changes))]
    return choices[which]


def build(src,label,idx):
    typ,level=label.split("-");d=int(level)
    seeds=sorted(src.bases,key=lambda a:data_digest(["annual check",42,label,idx,a[0]]))
    n=1 if typ=="gate" else 2
    need(2<=d<=5 and (n==1 or d<5))
    chosen=[]
    for rec in seeds[:60]:
        trial=Trace(src)
        if d==5:
            stock,pre,_=enroll(trial,rec,3)
            _,v=listing(trial,stock,2021,3,pre)
            if not v["rows"]:continue
            y=int(v["rows"][-1]["application_date"][:4])
            if not (2021<=y<=2023):continue
        else:
            y=2021+(idx//3)%2
        _,counts=agg(trial,rec[0],y,[])
        clause,ok=rule(counts,idx)
        if ok:chosen.append((rec,y))
        if len(chosen)==n:break
    need(len(chosen)==n)
    g=Trace(src)
    targets=[];parts=[]
    for rec,y in chosen:
        stock,pre,intro=enroll(g,rec,min(3,d-1))
        if d==5:
            rid,obs=listing(g,stock,2021,3,pre)
            need(y==int(obs["rows"][-1]["application_date"][:4]))
            pre=[rid]
        rid,cnt=agg(g,stock,y,pre)
        phrase,yes=rule(cnt,idx)
        need(yes)
        targets.append((stock,rid))
        parts.append(intro)
    if n==1:intro=parts[0]
    elif d==2:intro="종목코드 "+"·".join(v[0][0] for v in chosen)+" 기업별로"
    elif d==3:intro=("사업자번호 "+"·".join(v[0][1] for v in chosen)+"의 법인명과 업종을 각각 확인하고, 각 결과의 종목코드로")
    else:intro=("출원번호 "+"·".join(v[0][2] for v in chosen)+
              "의 기술적 문제와 해결수단을 각각 확인한 뒤, 두 메타데이터의 사업자번호로 각 기업명과 업종을 조회하고 거기서 얻은 종목코드별로")
    if d==5:
        intro+=" 2021-01-01 이상 2025-01-01 미만 최신 특허 최대 3건과 표본 일치 수를 확인하세요. 이 목록의 마지막 출원 연도"
    else:intro+=f" {chosen[0][1]}년"
    text=(intro+"부터 2024년까지 연간 전체 출원 건수를 구해 주세요. "+
          ("두 회사에 조건을 독립적으로 적용하세요. " if n>1 else "")+phrase+
          " 해당 기업의 2025-11-01 이상 2026-11-01 미만 포털 뉴스 최신 2건과 일치 수를 검색어 제한 없이 조회하세요. "
          "기준에 해당하지 않는 기업은 뉴스 조회를 생략하세요.")
    for stock,rid in targets:
        g.add(NEWS,{"stock_code":stock,"term":"","date_from":"2025-11-01","date_to_exclusive":"2026-11-01","limit":2},
              "연도별 출원 조건이 성립하면 해당 회사의 최신 뉴스와 일치 수 확인",[rid])
    row=g.row(text,label,[r[-1] for r,y in chosen])
    key=question(row)
    need(row["id"] not in src.exclude and key not in src.qs and not src.held.overlaps(key))
    src.qs.add(key)
    return row
