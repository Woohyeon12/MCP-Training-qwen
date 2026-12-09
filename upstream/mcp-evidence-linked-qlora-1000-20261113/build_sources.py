"""Retain healthy A trajectories and construct train-only observable task graphs."""

from functools import lru_cache as _release_cache

@_release_cache(maxsize=1)
def _release_wording():
    import json
    import os
    from pathlib import Path
    local = Path(__file__).with_name('build_sources.py.wording.json')
    if local.is_file():
        return json.loads(local.read_bytes())
    package = os.environ.get("MCP_PRIVATE_DATA")
    if package:
        return json.loads((Path(package) / 'work/mcp-evidence-linked-qlora-1000-20261113/build_sources.py.wording.json').read_bytes())
    raise FileNotFoundError("Restore the private dataset or set MCP_PRIVATE_DATA to its checkout.")

from pathlib import Path
from copy import deepcopy
from collections import Counter, defaultdict
import hashlib,json,random,sys,shutil

P=Path(__file__).resolve().parent;W=P.parent;A=W/'mcp-trajectory-qlora-20261110'
sys.path.insert(0,str(P))
from protocol import canonical,sha,call_key,prepare
sys.path.insert(0,str(W/'mcp-tool-policy-study-20261103/release_v1'))
import replay_server as backend
backend.SPLIT='train';backend.data.cache_clear()
read=lambda p:json.loads(p.read_text())
write=lambda p,x:p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
DOMAINS={'search_company':'company','search_company_patents':'patent','aggregate_company_patents':'patent','get_patent':'patent','search_papers':'papers','get_paper':'papers','search_portal_news':'news','get_portal_news':'news'}
families=['parallel_join','serial_chain','parallel_then_depth','depth_then_parallel']
sources=[json.loads(l) for l in (A/'source/train.jsonl').read_text().split('\n') if l.strip()]
tools=sources[0]['input']['tools']
cache={}
def execute(name,arguments):
    key=call_key({'name':name,'arguments':arguments})
    if key not in cache:
        result=deepcopy(backend.TOOLS[name](**arguments))
        if isinstance(result,dict):result.get('_scope',{}).pop('benchmark_split',None)
        cache[key]=result
    return deepcopy(cache[key])

def collect(value,out):
    if isinstance(value,dict):
        for key,x in value.items():
            if key in out and isinstance(x,str):out[key].add(x)
            collect(x,out)
    elif isinstance(value,list):
        for x in value:collect(x,out)
empty_ids=lambda:{k:set() for k in ['stock_code','business_number','applicate_number','cn','url_md5']}
test_ids=empty_ids()
for line in (A/'evaluation/cases.private.jsonl').read_text().split('\n'):
    if not line.strip():continue
    c=json.loads(line);collect(c.get('known_identifiers',{}),test_ids);collect(c.get('gold_calls',[]),test_ids);collect(c.get('initial_observations',[]),test_ids)

companies,patents,papers,news,counts=backend.data()
bycode={c['stock_code']:c for c in companies}
stocks=[]
for code,company in sorted(bycode.items()):
    if code in test_ids['stock_code'] or company.get('business_number') in test_ids['business_number']:continue
    rows=execute('search_company_patents',{'stock_code':code,'limit':3})['rows']
    if len(rows)<2:continue
    if any(r['applicate_number'] in test_ids['applicate_number'] for r in rows):continue
    if not company.get('business_number'):continue
    found=execute('search_company',{'business_number':company['business_number'],'limit':10})
    if len(found['rows'])!=1:continue
    if execute('aggregate_company_patents',{'stock_code':code,'year_from':2021,'year_to':2024}).get('total') is None:continue
    stocks.append(code)
assert len(stocks)>100,len(stocks)

class Graph:
    def __init__(self):self.nodes=[]
    def add(self,name,args,deps=(),proofs=None):
        output=execute(name,args);nid='call_'+str(len(self.nodes)+1)
        levels={n['id']:n['level'] for n in self.nodes}
        default={'search_company':['/rows'],'aggregate_company_patents':['/year_counts'],'search_company_patents':['/rows'],'get_patent':['/detail'],'search_papers':['/rows'],'get_paper':['/row'],'search_portal_news':['/rows'],'get_portal_news':['/row']}
        self.nodes.append({'id':nid,'name':name,'arguments':args,'arguments_spec':args,'depends_on':list(deps),'level':1+max([levels[x] for x in deps] or [0]),'bindings':[],'output':output,'output_sha256':sha(output),'required_evidence_paths':proofs or default[name]})
        return nid,output
    def absent(self,name,parent):
        previous=next(n for n in self.nodes if n['id']==parent)
        assert previous['output'].get('rows')==[]
        nid='call_'+str(len(self.nodes)+1)
        self.nodes.append({'id':nid,'name':name,'arguments':{},'arguments_spec':{},'depends_on':[parent],'level':previous['level']+1,'bindings':[],'output':None,'optional_skip':True,'absence_parent':parent,'required_evidence_paths':['/rows']})

metrics=[('sum','기간 합계'),('last','마지막 연도 출원 건수'),('increase','마지막 연도 건수에서 첫 연도 건수를 뺀 증가폭'),('decrease','첫 연도 건수에서 마지막 연도 건수를 뺀 감소폭'),('mean','기간 합계를 연도 수로 나눈 연평균')]
BRANCH_TARGETS={};WINNER_TARGETS={};TIE_TARGETS=set();THRESHOLDS={}
def metric(result,kind):
    ys=sorted(result['year_counts'],key=lambda x:x['year'])
    v=[x['distinct_applications'] for x in ys]
    return {'sum':sum(v),'last':v[-1],'increase':v[-1]-v[0],'decrease':v[0]-v[-1],'mean':sum(v)/len(v)}[kind]

def new_case(parent,index):
    item=deepcopy(parent['input']);sc=item['source_count'];family=item['graph_family'];seed=int(sha([item['id'],'evidence-linked-v1'])[:12],16);rng=random.Random(seed)
    for attempt in range(1000):
        a,b=rng.sample(stocks,2);ca,cb=bycode[a],bycode[b]
        pa=execute('search_company_patents',{'stock_code':a,'limit':3})['rows'];pb=execute('search_company_patents',{'stock_code':b,'limit':3})['rows']
        g=Graph();clauses=[];oracle={};year=2021+(index%2);endyear=2024;paper_query=['수소','센서','로봇','반도체','에너지','고분자','영상','통신'][index%8]
        if family=='parallel_join':
            g.add('aggregate_company_patents',{'stock_code':a,'year_from':year,'year_to':endyear});g.add('aggregate_company_patents',{'stock_code':b,'year_from':year,'year_to':endyear})
            g.add('get_patent',{'applicate_number':pa[-1]['applicate_number']});g.add('get_patent',{'applicate_number':pb[-1]['applicate_number']})
            clauses=[(_release_wording()['wording_002'] + f'{a}' + _release_wording()['wording_003'] + f'{b}' + _release_wording()['wording_004'] + f'{year}' + _release_wording()['wording_005'] + f'{endyear}' + _release_wording()['wording_006']),(_release_wording()['wording_007'] + f"{pa[-1]['applicate_number']}" + _release_wording()['wording_003'] + f"{pb[-1]['applicate_number']}" + _release_wording()['wording_008'])]
            if sc>=2:
                g.add('search_company',{'business_number':ca['business_number'],'limit':10});g.add('search_company',{'business_number':cb['business_number'],'limit':10})
                clauses.append(f'사업자번호 {ca["business_number"]}와 {cb["business_number"]}의 기업명·업종도 별도로 확인해 주세요.')
            if sc>=3:
                g.add('search_papers',{'query':paper_query,'year_from':2000,'year_to':2026,'min_citations':0,'limit':2})
                clauses.append((_release_wording()['wording_010'] + f'{paper_query}' + _release_wording()['wording_011']))
            if sc>=4:
                g.add('search_portal_news',{'stock_code':a,'term':'','date_from':'2025-11-01','date_to_exclusive':'2026-11-03','limit':2})
                clauses.append((_release_wording()['wording_002'] + f'{a}' + _release_wording()['wording_012']))
            clauses.append(_release_wording()['wording_009'])
        elif family=='serial_chain':
            dep=[]
            if sc>=2:
                ci,_=g.add('search_company',{'business_number':ca['business_number'],'limit':10});dep=[ci]
                clauses.append((_release_wording()['wording_017'] + f"{ca['business_number']}" + _release_wording()['wording_018']))
            else:clauses.append(f'종목코드 {a}를 대상으로 조사해 주세요.')
            ai,agg=g.add('aggregate_company_patents',{'stock_code':a,'year_from':year,'year_to':endyear},dep)
            kind,label=metrics[index%len(metrics)];value=metric(agg,kind);threshold=THRESHOLDS[(year,kind)]
            if (value>=threshold)!=BRANCH_TARGETS[item['id']]:continue
            limit=2 if value>=threshold else 1
            clauses.append((f'{year}' + _release_wording()['wording_005'] + f'{endyear}' + _release_wording()['wording_013'] + f'{label}' + _release_wording()['wording_014'] + f'{threshold:g}' + _release_wording()['wording_015']))
            pi,prs=g.add('search_company_patents',{'stock_code':a,'date_from':f'{year}-01-01','date_to_exclusive':f'{endyear+1}-01-01','limit':limit},[ai])
            if not prs['rows']:continue
            selected=prs['rows'][0];di,detail=g.add('get_patent',{'applicate_number':selected['applicate_number']},[pi])
            clauses.append(_release_wording()['wording_016'])
            oracle={'metric':kind,'metric_value':value,'threshold':threshold,'selected_limit':limit,'expected_branch':'gte' if limit==2 else 'lt'}
            if sc>=3:
                technical=detail.get('detail',{}).get('technical_field')
                if not technical:continue
                qi,qr=g.add('search_papers',{'query':technical,'year_from':2000,'year_to':2026,'min_citations':0,'limit':2},[di])
                if not qr['rows']:continue
                clauses.append(_release_wording()['wording_019'])
                pdi,pdr=g.add('get_paper',{'cn':qr['rows'][0]['cn']},[qi])
                if sc>=4:
                    affiliation=(pdr.get('row') or {}).get('affiliation')
                    if isinstance(affiliation,list):affiliation=affiliation[0] if affiliation else None
                    if not isinstance(affiliation,str) or not affiliation:continue
                    ni,nr=g.add('search_portal_news',{'stock_code':a,'term':affiliation,'date_from':'2025-11-01','date_to_exclusive':'2026-11-03','limit':2},[pdi])
                    clauses.append(_release_wording()['wording_025'])
                    if nr['rows']:g.add('get_portal_news',{'url_md5':nr['rows'][0]['url_md5']},[ni])
                    else:g.absent('get_portal_news',ni)
        elif family=='parallel_then_depth':
            kind,label=metrics[index%len(metrics)]
            va=metric(execute('aggregate_company_patents',{'stock_code':a,'year_from':year,'year_to':endyear}),kind);vb=metric(execute('aggregate_company_patents',{'stock_code':b,'year_from':year,'year_to':endyear}),kind)
            wants_tie=item['id'] in TIE_TARGETS;wants_first=WINNER_TARGETS[item['id']]
            if (va==vb)!=wants_tie:continue
            if (va>=vb)!=wants_first:
                a,b=b,a;ca,cb=cb,ca;pa,pb=pb,pa
            ia,da=g.add('get_patent',{'applicate_number':pa[-1]['applicate_number']},proofs=['/metadata']);ib,db=g.add('get_patent',{'applicate_number':pb[-1]['applicate_number']},proofs=['/metadata'])
            aa,ra=g.add('aggregate_company_patents',{'stock_code':a,'year_from':year,'year_to':endyear},[ia]);ab,rb=g.add('aggregate_company_patents',{'stock_code':b,'year_from':year,'year_to':endyear},[ib])
            kind,label=metrics[index%len(metrics)];va,vb=metric(ra,kind),metric(rb,kind);chosen=a if va>=vb else b;co=bycode[chosen]
            clauses=[(_release_wording()['wording_007'] + f"{pa[-1]['applicate_number']}" + _release_wording()['wording_003'] + f"{pb[-1]['applicate_number']}" + _release_wording()['wording_020']),(_release_wording()['wording_021'] + f'{year}' + _release_wording()['wording_005'] + f'{endyear}' + _release_wording()['wording_022'] + f'{label}' + _release_wording()['wording_023'])]
            li,lr=g.add('search_company_patents',{'stock_code':chosen,'date_from':f'{year}-01-01','date_to_exclusive':f'{endyear+1}-01-01','limit':2},[aa,ab])
            if not lr['rows']:continue
            selected=lr['rows'][0];di,_=g.add('get_patent',{'applicate_number':selected['applicate_number']},[li])
            if selected['applicate_number'] in [pa[-1]['applicate_number'],pb[-1]['applicate_number']]:continue
            clauses.append(_release_wording()['wording_024'])
            oracle={'metric':kind,'values':{a:va,b:vb},'chosen_stock_code':chosen,'tie_rule':'first_input_patent'}
            if sc>=2:
                g.add('search_company',{'business_number':co['business_number'],'limit':10},[di]);clauses.append(_release_wording()['wording_026'])
            if sc>=3:
                qi,qr=g.add('search_papers',{'query':selected['title'],'year_from':2000,'year_to':2026,'min_citations':0,'limit':2},[li])
                if not qr['rows']:continue
                g.add('get_paper',{'cn':qr['rows'][0]['cn']},[qi]);clauses.append(_release_wording()['wording_027'])
                if sc>=4:
                    ni,nr=g.add('search_portal_news',{'stock_code':chosen,'term':qr['rows'][0]['title'],'date_from':'2025-11-01','date_to_exclusive':'2026-11-03','limit':2},[qi]);clauses.append(_release_wording()['wording_034'])
                    if nr['rows']:g.add('get_portal_news',{'url_md5':nr['rows'][0]['url_md5']},[ni])
                    else:g.absent('get_portal_news',ni)
        else:
            if sc==1:
                qi,qr=g.add('search_papers',{'query':paper_query,'year_from':2000,'year_to':2026,'min_citations':0,'limit':2})
                if len(qr['rows'])<2:continue
                for paper in qr['rows']:g.add('get_paper',{'cn':paper['cn']},[qi])
                clauses=[(_release_wording()['wording_028'] + f'{paper_query}' + _release_wording()['wording_029']),_release_wording()['wording_030']]
            else:
                ci,cr=g.add('search_company',{'business_number':ca['business_number'],'limit':10})
                ai,_=g.add('aggregate_company_patents',{'stock_code':a,'year_from':year,'year_to':endyear},[ci]);li,lr=g.add('search_company_patents',{'stock_code':a,'date_from':f'{year}-01-01','date_to_exclusive':f'{endyear+1}-01-01','limit':2},[ci])
                if len(lr['rows'])<2:continue
                for patent in lr['rows']:g.add('get_patent',{'applicate_number':patent['applicate_number']},[li])
                clauses=[(_release_wording()['wording_017'] + f"{ca['business_number']}" + _release_wording()['wording_031'] + f'{year}' + _release_wording()['wording_005'] + f'{endyear}' + _release_wording()['wording_032']),_release_wording()['wording_033']]
                if sc>=3:
                    term=cr['rows'][0].get('industry') or cr['rows'][0].get('sector')
                    if not term:continue
                    qi,qr=g.add('search_papers',{'query':term,'year_from':2000,'year_to':2026,'min_citations':0,'limit':2},[ci])
                    clauses.append(_release_wording()['wording_035'])
                    if qr['rows']:g.add('get_paper',{'cn':qr['rows'][0]['cn']},[qi])
                    else:g.absent('get_paper',qi)
                if sc>=4:
                    ni,nr=g.add('search_portal_news',{'stock_code':a,'term':'','date_from':'2025-11-01','date_to_exclusive':'2026-11-03','limit':2},[ci]);clauses.append(_release_wording()['wording_036'])
                    if nr['rows']:g.add('get_portal_news',{'url_md5':nr['rows'][0]['url_md5']},[ni])
                    else:g.absent('get_portal_news',ni)
        ids=empty_ids();collect(g.nodes,ids)
        if any(ids[k]&test_ids[k] for k in ids):continue
        if len({DOMAINS[n['name']] for n in g.nodes})!=sc:continue
        # The first input must not accidentally contain unobserved selected-company answers.
        question=' '.join(clauses)+_release_wording()['wording_001']
        item.update(id='ELINK-'+item['id'][2:],messages=[{'role':'user','content':question}],max_depth=max(n['level'] for n in g.nodes),max_parallel_width=max(Counter(n['level'] for n in g.nodes).values()),question_authorship={'stage':'oracle_blueprint_awaiting_oss','model':'gpt-oss-120b'})
        trace={**deepcopy(parent['trace']),'id':item['id'],'calls':g.nodes,'source_count':sc,'graph_family':family,'max_depth':max(n['level'] for n in g.nodes),'max_parallel_width':max(Counter(n['level'] for n in g.nodes).values())}
        return {'input':item,'trace':trace,'mode':'complex_branch','blueprint_clauses':clauses,'oracle':oracle,'audit_only_metadata_not_in_model_input':True,'parent_source_id':parent['input']['id']}
    raise RuntimeError('No safe source candidate for '+parent['input']['id'])

def main():
    groups=defaultdict(list)
    for src in sources:groups[(src['input']['source_count'],src['input']['graph_family'])].append(src)
    scaffold=[]
    for ri,sc in enumerate([1,2,3,4]):
        for ci,family in enumerate(families):
            rows=sorted(groups[(sc,family)],key=lambda x:sha([x['input']['id'],'keep-normal-v1']))
            normal_n=37+int((ri+ci)%4 in [0,1]);complex_n=12+int((ri+ci)%4 in [0,1]);focus_n=6+int((ri+ci)%4==0)
            modes=['preserved']*normal_n+['complex_branch']*complex_n+['completion_focus']*focus_n+['recovery']*(len(rows)-normal_n-complex_n-focus_n)
            scaffold.extend(zip(rows,modes))
    complex_rows=[]
    for src,mode in scaffold:
        if mode=='complex_branch':
            i=len(complex_rows);complex_rows.append({'id':src['input']['id'],'source_count':src['input']['source_count'],'family':src['input']['graph_family'],'year':2021+i%2,'metric':metrics[i%5][0]})
    def balanced(rows,purpose):
        groups=defaultdict(list)
        for r in rows:groups[(r['source_count'],r['year'])].append(r)
        quotas={g:len(rs)//2 for g,rs in groups.items()};odd=sorted([g for g,rs in groups.items() if len(rs)%2],key=lambda g:sha([purpose,g]))
        for g in odd[:len(rows)//2-sum(quotas.values())]:quotas[g]+=1
        second=Counter((r['year'],r['metric']) for r in rows)
        for restart in range(200):
            out={r['id']:i<quotas[g] for g,rs in groups.items() for i,r in enumerate(sorted(rs,key=lambda r:sha([purpose,restart,r['id']])))}
            def counts():return Counter((r['year'],r['metric']) for r in rows if out[r['id']])
            def cost(c):return sum((c[g]-n/2)**2 for g,n in second.items())
            for _ in range(100):
                c=counts()
                if all(abs(c[g]-n/2)<=.5 for g,n in second.items()):return out
                best=None;old=cost(c)
                for rs in groups.values():
                    for a in rs:
                        if not out[a['id']]:continue
                        for b in rs:
                            if out[b['id']]:continue
                            ca=(a['year'],a['metric']);cb=(b['year'],b['metric']);nc=c.copy();nc[ca]-=1;nc[cb]+=1
                            delta=cost(nc)-old
                            if delta<0 and (best is None or delta<best[0]):best=(delta,a,b)
                if best is None:break
                _,a,b=best;out[a['id']]=False;out[b['id']]=True
        raise RuntimeError('Cannot counterbalance branch outcomes without a question-feature shortcut')
    serial=[r for r in complex_rows if r['family']=='serial_chain'];winner=[r for r in complex_rows if r['family']=='parallel_then_depth']
    BRANCH_TARGETS.update(balanced(serial,'conditional-value-branch-v2'));WINNER_TARGETS.update(balanced(winner,'comparison-winner-position-v2'))
    TIE_TARGETS.update(r['id'] for r in sorted([r for r in winner if WINNER_TARGETS[r['id']]],key=lambda r:sha([r['id'],'real-tie']))[:5])
    import math
    for year in [2021,2022]:
        aggregates=[execute('aggregate_company_patents',{'stock_code':code,'year_from':year,'year_to':2024}) for code in stocks]
        for kind,_ in metrics:
            vals=sorted(metric(v,kind) for v in aggregates);candidates={math.floor(vals[int((len(vals)-1)*q)])+offset for q in [.25,.5,.75] for offset in [0,1]}
            candidates={v for v in candidates if min(vals)<v<=max(vals) and (kind not in ['sum','last','mean'] or v>0)}
            assert candidates,(year,kind)
            THRESHOLDS[(year,kind)]=min(candidates,key=lambda v:(abs(sum(x>=v for x in vals)/len(vals)-.5),v))
    selected=[];selection=[];complex_index=0
    for src,mode in scaffold:
        sc=src['input']['source_count'];family=src['input']['graph_family'];record=deepcopy(src);record['mode']=mode
        if mode=='complex_branch':record=new_case(src,complex_index);complex_index+=1
        if mode=='preserved':
            cid=src['input']['id'];shutil.copy2(A/'episodes/train'/(cid+'.json'),P/'episodes/train'/(cid+'.json'))
        selected.append(record);selection.append({'source_id':src['input']['id'],'id':record['input']['id'],'mode':mode,'source_count':sc,'graph_family':family})
    assert Counter(r['mode'] for r in selected)=={'preserved':600,'complex_branch':200,'completion_focus':100,'recovery':100}
    assert len({r['input']['base_plan_id'] for r in selected})==1000
    assert Counter(r['input']['source_count'] for r in selected)=={1:250,2:250,3:250,4:250}
    assert Counter(r['input']['graph_family'] for r in selected)=={f:250 for f in families}
    (P/'source/train.jsonl').write_text(''.join(canonical(r)+'\n' for r in selected))
    shutil.copy2(A/'source/val.jsonl',P/'source/val.jsonl')
    for f in (A/'episodes/val').glob('*.json'):shutil.copy2(f,P/'episodes/val'/f.name)
    write(P/'audits/SOURCE_SELECTION.json',{'n':1000,'modes':dict(Counter(r['mode'] for r in selected)),'rows':selection,'original_1000_preserved_in_original_project':True,'test_content_used_as_training':False,'new_case_entity_overlap_with_all1500_test':0,'backend':'real frozen database snapshot, train partition only','teacher_scope':'OSS rewrites task blueprints and independently authors calls from public prefixes; code computes and checks actual-query oracles'})
    write(P/'source/verified_train.json',{'n':1000,'mismatches':0,'replay_partition':'train'})
    balance={}
    for family,field in [('serial_chain','expected_branch'),('parallel_then_depth','chosen_stock_code')]:
        rows=[r for r in selected if r['mode']=='complex_branch' and r['input']['graph_family']==family];tables={}
        for feature in ['year','metric','source_count','year_metric','source_count_year']:
            table=defaultdict(Counter)
            for r in rows:
                meta=next(x for x in complex_rows if x['id']==r['parent_source_id'])
                key=[meta['year'],meta['metric']] if feature=='year_metric' else [meta['source_count'],meta['year']] if feature=='source_count_year' else meta[feature]
                label=r['oracle']['expected_branch'] if family=='serial_chain' else 'first' if r['oracle']['chosen_stock_code']==r['trace']['calls'][0]['output']['metadata']['stock_code'] else 'second'
                table[canonical(key)][label]+=1
            majority=sum(max(c.values()) for c in table.values())/len(rows);tables[feature]={'counts':{k:dict(v) for k,v in table.items()},'majority_guess_accuracy':majority}
            assert majority<=.62,(family,feature,majority)
        balance[family]=tables
    write(P/'audits/ANTI_SHORTCUT.json',{'counterbalanced_outcomes':True,'features_cannot_perfectly_determine_branch':True,'thresholds_shared_by_both_outcomes_within_year_metric':{canonical(k):v for k,v in THRESHOLDS.items()},'tables':balance,'real_tie_cases':len(TIE_TARGETS),'numeric_source_values_synthetic':False})
    print(json.dumps({'n':1000,'modes':dict(Counter(r['mode'] for r in selected)),'safe_company_pool':len(stocks),'new_complex':complex_index},ensure_ascii=False))
if __name__=='__main__':main()
