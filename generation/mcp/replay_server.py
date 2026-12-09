"""Read-only MCP adapter for a company/document-disjoint benchmark."""
import os, sys, json, hashlib, copy
from pathlib import Path
from functools import lru_cache
from mcp.server.mcpserver import MCPServer
BASE=Path("/root/swh_works/mcp-four-source-1000-20261102")
sys.path.insert(0,str(BASE))
import mcp_four_source as original
SPLIT=os.environ.get("KTL_BENCHMARK_SPLIT","train")
if SPLIT not in ("train","val","test"):raise ValueError(SPLIT)
mcp=MCPServer("ktl-tool-policy-frozen-"+SPLIT)
def partition(kind,key):
    n=int(hashlib.sha256(("toolpolicy-v1:"+("paper:" if kind=="paper" else "news:" if kind=="news" else "")+str(key)).encode()).hexdigest(),16)%10
    return "val" if n==8 else "test" if n==9 else "train"
_raw_read=original.read_data
@lru_cache(maxsize=1)
def data():
    cs,p,ps,ns,counts=_raw_read()
    cs=[x for x in cs if partition("company",x["stock_code"])==SPLIT]
    codes={x["stock_code"] for x in cs}
    p={k:[x for x in v if "stock_code" not in x or x["stock_code"] in codes] for k,v in p.items()}
    ps={k:v for k,v in ps.items() if partition("paper",k)==SPLIT}
    ns={k:list({x["url_md5"]:x for x in v if partition("news",x["url_md5"])==SPLIT}.values()) for k,v in ns.items() if k in codes}
    counts={k:v for k,v in counts.items() if k in codes}
    return cs,p,ps,ns,counts
original.read_data=data
def known(code):
    return any(x["stock_code"]==code for x in data()[0])
def wrap(result,kind):
    result=copy.deepcopy(result)
    result["_scope"]={"benchmark_split":SPLIT,"source_mode":"frozen_database_snapshot_replay","source_domain":kind,
       "document_partitioned":True,"upstream_full_text_completeness":"not_certified",
       "paper_news_search":"OR lexical token matches, candidate retrieval is not proof of relevance",
       "patent_inventory":"selected at most 4 documents per company; not complete/latest patent inventory"}
    return result
@mcp.tool()
def search_company(company_name:str="",business_number:str="",limit:int=10)->dict:
    """Search company identity in the frozen split. Filters AND; name is substring. business_number is exact."""
    return wrap(original.search_company(company_name,business_number,limit),"company")
@mcp.tool()
def search_company_patents(stock_code:str,term:str="",date_from:str="2021-01-01",date_to_exclusive:str="2025-01-01",ipc_prefix:str="",limit:int=20)->dict:
    """Search selected company patents; date_from inclusive, date_to_exclusive exclusive. Ordered date then application number descending. At most 4 captured documents/company, not full patent count."""
    r=original.search_company_patents(stock_code,term,date_from,date_to_exclusive,ipc_prefix,limit)
    r["known_company_in_split"]=known(stock_code)
    return wrap(r,"patent")
@mcp.tool()
def aggregate_company_patents(stock_code:str,year_from:int=2021,year_to:int=2024)->dict:
    """Full captured DISTINCT application-number annual counts, APT applicant and type 10; years inclusive. Valid capture years 2021..2024. Unknown company gives null total, never zero."""
    if not 2021<=year_from<=year_to<=2024:raise ValueError("captured years must satisfy 2021 <= year_from <= year_to <= 2024")
    r=original.aggregate_company_patents(stock_code,year_from,year_to)
    r["known_company_in_split"]=known(stock_code)
    if not r["known_company_in_split"]:r["total"]=None
    r["count_scope"]="full source query captured at snapshot time; not the selected-document subset"
    return wrap(r,"patent")
@mcp.tool()
def search_papers(query:str,year_from:int=2000,year_to:int=2026,min_citations:int=0,limit:int=15)->dict:
    """OR lexical title/keyword/first 600 abstract characters search in split paper snapshot. Year bounds inclusive. Ranking token hits then distinct citing papers descending. Count is snapshot matches, not whole DB."""
    r=original.search_papers(query,year_from,year_to,min_citations,limit)
    r["citation_definition"]="COUNT(DISTINCT from_paper) where citing.to_paper = paper.cn; incoming citations"
    for x in r["rows"]:
        raw=data()[2][x["cn"]]
        x["_abstract_chars_captured"]=len(str(raw.get("abstract") or ""))
        x["_abstract_truncated_in_search"]=x["_abstract_chars_captured"]>900
    return wrap(r,"papers")
@mcp.tool()
def search_portal_news(stock_code:str,term:str="",date_from:str="2025-11-01",date_to_exclusive:str="2026-11-03",limit:int=20)->dict:
    """Search split-partitioned captured articles, ordered date descending; term uses OR lexical token match. Full-window count is separately captured company-name/FTS DISTINCT URL count only for empty term and exact default window. Dates start inclusive/end exclusive."""
    r=original.search_portal_news(stock_code,term,date_from,date_to_exclusive,limit)
    r["known_company_in_split"]=known(stock_code)
    r["count_scope_note"]="matched_captured_count counts partitioned captured documents. full_window_count_distinct_url, when present, counts the original full query before document partitioning; they are different populations."
    return wrap(r,"news")
@mcp.tool()
def get_patent(applicate_number:str)->dict:
    """Read one selected patent; chooses maximum (detail_created, detail_row_id) among captured versions. Public metadata omits private selection ranks. Text field clipping is disclosed."""
    _,p,_,_,_=data()
    metas=[x for x in p["patent_metadata"] if x["applicate_number"]==applicate_number]
    if not metas:return wrap({"source":"patent_scraping","found":False},"patent")
    meta={k:v for k,v in metas[0].items() if k not in ("selection_rank",)}
    versions=[x for x in p["patent_text"] if x["applicate_number"]==applicate_number]
    row=max(versions,key=lambda x:(str(x.get("detail_created","")),int(x.get("detail_row_id") or 0))) if versions else {}
    detail={}; field_meta={}
    for k,cap in (("technical_field",900),("problem",1200),("solution",2400),("effects",1200)):
        val=row.get(k); detail[k]=val[:cap] if isinstance(val,str) else val
        captured=len(val) if isinstance(val,str) else 0
        field_meta[k]={"captured_chars":captured,"source_chars":row.get(k+"_length"),"presented_chars":len(detail[k]) if isinstance(detail[k],str) else 0,"truncated_by_adapter":captured>cap,"source_sha256":row.get(k+"_sha256")}
    return wrap({"source":"patent_scraping","found":True,"metadata":meta,"detail":detail,
        "ipc_codes":list(dict.fromkeys(x["ipc_code"] for x in p["patent_ipc"] if x["applicate_number"]==applicate_number)),
        "version_policy":"max(detail_created, detail_row_id) within captured versions","captured_version_count":len(versions),
        "selected_version":{"detail_created":row.get("detail_created"),"detail_row_id":row.get("detail_row_id")},"field_metadata":field_meta},"patent")
@mcp.tool()
def get_paper(cn:str)->dict:
    """Read exact split paper CN and its captured abstract. Incoming citation count is COUNT(DISTINCT from_paper), not references made by this paper."""
    r=original.get_paper(cn)
    if r.get("row"):
        r["row"]=copy.deepcopy(r["row"])
        r["row"]["cited_by_distinct"]=int(r["row"].get("cited_by_distinct") or 0)
    return wrap(r,"papers")
@mcp.tool()
def get_portal_news(url_md5:str)->dict:
    """Read one split-partitioned captured article by URL MD5. Body is a captured excerpt; original full-text completeness is not certified."""
    return wrap(original.get_portal_news(url_md5),"news")
TOOLS={n:globals()[n] for n in ("search_company","search_company_patents","aggregate_company_patents","search_papers","search_portal_news","get_patent","get_paper","get_portal_news")}
if __name__=="__main__":mcp.run()
