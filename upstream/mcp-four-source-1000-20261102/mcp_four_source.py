"""Read-only MCP replay over the four captured database sources."""
import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from mcp.server.mcpserver import MCPServer

ROOT=Path(__file__).resolve().parent
SRC=ROOT/"source"
mcp=MCPServer("ktl-four-source-replay")
def load_jsonl(path):
    if not path.exists():return []
    rows=[]
    with path.open() as f:
        for line in f:
            try:rows.append(json.loads(line))
            except json.JSONDecodeError:continue
    return rows
@lru_cache(maxsize=1)
def read_data():
    patent=json.loads((SRC/"expanded_patent_company_snapshot.json").read_text())["tables"]
    company=[{k:x.get(k) for k in ("stock_code","business_number","company_name","industry","sector","market")} for x in patent["company"]]
    paper_rows=load_jsonl(SRC/"papers_db_hydrated_v4.jsonl")
    papers={r["cn"]:r for r in paper_rows if r.get("kind")=="paper"}
    news_rows=[]
    for p in sorted(SRC.glob("portal_news_shard*.jsonl")):news_rows.extend(load_jsonl(p))
    news=defaultdict(list);counts={}
    for row in news_rows:
        if row.get("kind")=="news":news[row["stock_code"]].append(row)
        elif row.get("kind")=="count":counts[row["stock_code"]]=row
    return company,patent,papers,news,counts
def toks(value):
    return set(re.findall(r"[가-힣]{2,}|[a-zA-Z0-9]{3,}",str(value or "").lower()))
def hits(query,record):
    terms=toks(query)
    if not terms:return 0
    body=str(record).lower()
    return sum(t in body for t in terms)
@mcp.tool()
def search_company(company_name:str="",business_number:str="",limit:int=10)->dict:
    """Find companies from em_stock_ai.company_info snapshot by exact business number or name."""
    company,_,_,_,_=read_data()
    found=[r for r in company if (not business_number or str(r.get("business_number"))==business_number) and (not company_name or company_name in str(r.get("company_name","")))]
    return {"source":"em_stock_ai.company_info","total_matched_in_snapshot":len(found),"rows":found[:max(1,min(limit,50))]}
@mcp.tool()
def search_company_patents(stock_code:str,term:str="",date_from:str="2021-01-01",date_to_exclusive:str="2025-01-01",ipc_prefix:str="",limit:int=20)->dict:
    """Search selected patent records linked to a company by exact business number."""
    _,p,_,_,_=read_data()
    rows=[]
    ipcs=defaultdict(list)
    for x in p["patent_ipc"]:ipcs[x["applicate_number"]].append(x["ipc_code"])
    for x in p["patent_metadata"]:
        if x["stock_code"]!=stock_code or not(date_from<=x["applicate_date"]<date_to_exclusive):continue
        codes=ipcs[x["applicate_number"]]
        if ipc_prefix and not any(c.startswith(ipc_prefix) for c in codes):continue
        if term and not hits(term,x["invention_title"]):continue
        rows.append({"applicate_number":x["applicate_number"],"title":x["invention_title"],"application_date":x["applicate_date"],"reg_status":x["reg_status"],"ipc_codes":codes[:10]})
    rows.sort(key=lambda x:(x["application_date"],x["applicate_number"]),reverse=True)
    return {"source":"patent_scraping","scope":"selected <=4 patent documents per company, 2021-2024","matched_selected_count":len(rows),"rows":rows[:max(1,min(limit,100))]}
@mcp.tool()
def aggregate_company_patents(stock_code:str,year_from:int=2021,year_to:int=2024)->dict:
    """Return full distinct-application counts by year for APT applicant company bridge."""
    _,p,_,_,_=read_data()
    rows=[{"year":x["application_year"],"distinct_applications":int(x["count"])} for x in p["annual_company_count"] if x["stock_code"]==stock_code and year_from<=x["application_year"]<=year_to]
    rows.sort(key=lambda x:x["year"])
    return {"source":"patent_scraping","filters":{"application_type":"10","relationship_type":"APT","date_from":f"{year_from}-01-01","date_to_exclusive":f"{year_to+1}-01-01"},"year_counts":rows,"total":sum(x["distinct_applications"] for x in rows)}
@mcp.tool()
def search_papers(query:str,year_from:int=2000,year_to:int=2026,min_citations:int=0,limit:int=15)->dict:
    """Search papers.papers and paper_abstract snapshot; citations from papers.citing."""
    _,_,papers,_,_=read_data()
    scored=[]
    for row in papers.values():
        year=row.get("pubyear")
        if not isinstance(year,int) or not(year_from<=year<=year_to):continue
        if int(row.get("cited_by_distinct") or 0)<min_citations:continue
        score=hits(query,str(row.get("title",""))+" "+str(row.get("keyword",""))+" "+str(row.get("abstract",""))[:600])
        if score:scored.append((score,row))
    scored.sort(key=lambda x:(x[0],int(x[1].get("cited_by_distinct") or 0)),reverse=True)
    return {"source":"papers","scope":"retrieved papers DB snapshot; not a full-corpus count","matched_snapshot_count":len(scored),"rows":[{"cn":r["cn"],"title":r["title"],"pubyear":r["pubyear"],"abstract":str(r.get("abstract") or "")[:900],"cited_by_distinct":int(r.get("cited_by_distinct") or 0),"doi":r.get("doi")} for _,r in scored[:max(1,min(limit,100))]]}
@mcp.tool()
def search_portal_news(stock_code:str,term:str="",date_from:str="2025-11-01",date_to_exclusive:str="2026-11-03",limit:int=20)->dict:
    """Search captured portal_news_scraper rows; full window count when filters match."""
    _,_,_,news,counts=read_data()
    rows=[]
    for r in news.get(stock_code,[]):
        date=str(r.get("date") or "")[:10]
        if not(date_from<=date<date_to_exclusive):continue
        if term and not hits(term,str(r.get("title",""))+" "+str(r.get("content",""))):continue
        rows.append(r)
    rows.sort(key=lambda x:str(x.get("date") or ""),reverse=True)
    base=counts.get(stock_code)
    full=(not term and date_from=="2025-11-01" and date_to_exclusive=="2026-11-03")
    return {"source":"portal_news_scraper.portal_news","matched_captured_count":len(rows),"full_window_count_distinct_url":base.get("count_distinct_url") if base and full else None,"full_count_scope":"company name exact in content, FTS prefilter, 2025-11-01 <= date < 2026-11-03" if base and full else None,"rows":[{"id":r["id"],"url_md5":r["url_md5"],"title":r["title"],"content":str(r.get("content") or "")[:1200],"date":r["date"],"url":r.get("url")} for r in rows[:max(1,min(limit,100))]]}
@mcp.tool()
def get_patent(applicate_number:str)->dict:
    """Fetch one selected patent document and technical text by exact application number."""
    _,p,_,_,_=read_data()
    row=next((x for x in p["patent_metadata"] if x["applicate_number"]==applicate_number),None)
    if row is None:return {"source":"patent_scraping","found":False}
    detail=next((x for x in p["patent_text"] if x["applicate_number"]==applicate_number),{})
    codes=[x["ipc_code"] for x in p["patent_ipc"] if x["applicate_number"]==applicate_number]
    return {"source":"patent_scraping","found":True,"metadata":row,"detail":{k:detail.get(k) for k in ("technical_field","problem","solution","effects")},"ipc_codes":codes}
@mcp.tool()
def get_paper(cn:str)->dict:
    """Fetch one papers DB row and distinct citing-source count by exact CN."""
    _,_,papers,_,_=read_data()
    row=papers.get(cn)
    return {"source":"papers.papers + papers.paper_abstract + papers.citing","found":row is not None,"row":row}
@mcp.tool()
def get_portal_news(url_md5:str)->dict:
    """Fetch one captured portal_news_scraper article by deduplicated URL hash."""
    _,_,_,news,_=read_data()
    row=next((x for group in news.values() for x in group if x.get("url_md5")==url_md5),None)
    return {"source":"portal_news_scraper.portal_news","found":row is not None,"row":row}
@mcp.tool()
def company_mcp(company_name:str="",stock_code:str="")->dict:
    """One company-source MCP call: identify the company and sector."""
    company,_,_,_,_=read_data()
    rows=[x for x in company if (not company_name or company_name in x["company_name"]) and (not stock_code or stock_code==x["stock_code"])]
    return {"source":"em_stock_ai.company_info","rows":rows[:10]}
@mcp.tool()
def patent_mcp(stock_code:str,applicate_number:str="")->dict:
    """One patent-source MCP call: full annual counts plus selected patent detail."""
    aggregate=aggregate_company_patents(stock_code)
    if applicate_number:docs=[get_patent(applicate_number)]
    else:
        selected=search_company_patents(stock_code,limit=4)["rows"]
        docs=[get_patent(x["applicate_number"]) for x in selected]
    return {"source":"patent_scraping","annual_counts":aggregate,"documents":docs}
@mcp.tool()
def papers_mcp(cn:str="",query:str="",year_from:int=2000,year_to:int=2026)->dict:
    """One paper-source MCP call: paper abstract and distinct citing-source count."""
    if cn:return get_paper(cn)
    return search_papers(query,year_from,year_to,limit=10)
@mcp.tool()
def portal_news_mcp(stock_code:str,url_md5:str="")->dict:
    """One news-source MCP call: article plus full-window deduplicated company count."""
    found=search_portal_news(stock_code,limit=25)
    article=get_portal_news(url_md5) if url_md5 else None
    return {"source":"portal_news_scraper.portal_news","company_count":found["full_window_count_distinct_url"],"count_scope":found["full_count_scope"],"article":article,"recent_articles":found["rows"] if not url_md5 else None}
if __name__=="__main__":mcp.run()
