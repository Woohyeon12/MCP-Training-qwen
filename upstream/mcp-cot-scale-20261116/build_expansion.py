"""Build new train-only MCP graphs from the same frozen query backend."""

from functools import lru_cache as _release_cache

@_release_cache(maxsize=1)
def _release_wording():
    import json
    import os
    from pathlib import Path
    local = Path(__file__).with_name('build_expansion.py.wording.json')
    if local.is_file():
        return json.loads(local.read_bytes())
    package = os.environ.get("MCP_PRIVATE_DATA")
    if package:
        return json.loads((Path(package) / 'work/mcp-cot-scale-20261116/build_expansion.py.wording.json').read_bytes())
    raise FileNotFoundError("Restore the private dataset or set MCP_PRIVATE_DATA to its checkout.")

from pathlib import Path
from copy import deepcopy
from collections import Counter,defaultdict
import hashlib,importlib.util,json,math,random,sys,shutil
ROOT=Path(__file__).resolve().parent;W=ROOT.parent
P=W/'mcp-evidence-linked-qlora-1000-20261113';E=ROOT/'expansion'
read=lambda p:json.loads(p.read_text())
rows=lambda p:[json.loads(x) for x in p.read_text().split('\n') if x.strip()]
canonical=lambda x:json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
sha=lambda x:hashlib.sha256(canonical(x).encode()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2));tmp.replace(p)
def main():
    for folder in ['source','episodes/train','question_reviews','raw','checkpoints','failures','audits']:(E/folder).mkdir(parents=True,exist_ok=True)
    for helper in ['protocol.py','output_contracts.py','teacher_base.py','grounding.py']:
        shutil.copy2(P/helper,E/helper)
    author=(P/'author.py').read_text()
    old="P=Path(__file__).resolve().parent;W=P.parent;A=W/'mcp-trajectory-qlora-20261110'"
    assert old in author
    author=author.replace(old,"P=Path(__file__).resolve().parent;W=P.parent.parent;A=W/'mcp-trajectory-qlora-20261110'")
    # The existing accepted public plan/update protocol is retained. Deduplication follows validation.
    (E/'author.py').write_text(author)
    if (E/'SOURCE_READY.json').exists():print('Source already ready');return
    sys.path.insert(0,str(P));spec=importlib.util.spec_from_file_location('source_builder',P/'build_sources.py')
    base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    holdout=base.empty_ids()
    for row in rows(W/'mcp-trajectory-qlora-20261110/source/val.jsonl'):
        base.collect(row.get('trace',{}),holdout);base.collect(row.get('input',{}),holdout)
    for key in base.test_ids:base.test_ids[key]|=holdout[key]
    # Refilter companies after adding the validation identifiers.
    base.stocks=[code for code in base.stocks if code not in base.test_ids['stock_code'] and base.bycode[code]['business_number'] not in base.test_ids['business_number']]
    assert len(base.stocks)>50,len(base.stocks)
    for year in [2021,2022]:
        aggregates=[base.execute('aggregate_company_patents',{'stock_code':code,'year_from':year,'year_to':2024}) for code in base.stocks]
        for kind,_ in base.metrics:
            values=sorted(base.metric(v,kind) for v in aggregates)
            options={math.floor(values[int((len(values)-1)*q)])+offset for q in [.25,.5,.75] for offset in [0,1]}
            options={v for v in options if min(values)<v<=max(values) and (kind not in ['sum','last','mean'] or v>0)}
            assert options,(year,kind)
            base.THRESHOLDS[year,kind]=min(options,key=lambda v:(abs(sum(x>=v for x in values)/len(values)-.5),v))
    groups=defaultdict(list)
    for src in base.sources:groups[src['input']['source_count'],src['input']['graph_family']].append(src)
    scaffold=[]
    for ri,sc in enumerate([1,2,3,4]):
        for ci,family in enumerate(base.families):
            n=62+int((ri+ci)%4 in [0,1])
            templates=sorted(groups[sc,family],key=lambda r:sha(r['input']['id']))
            for j in range(n):
                template=deepcopy(templates[j%len(templates)])
                cid=f'SCALE26-{sc}-{ci}-{j:03d}'
                template['input'].update(id=cid,base_plan_id=cid)
                # Each cell cycles every year/metric combination and balances outcomes within it.
                metric_index=j%10
                scaffold.append({'template':template,'index':metric_index,'year':2021+metric_index%2,
                    'metric':base.metrics[metric_index%5][0],'target':(j//10)%2==0,'cid':cid})
    for entry in scaffold:
        cid=entry['cid'];base.BRANCH_TARGETS[cid]=entry['target'];base.WINNER_TARGETS[cid]=entry['target']
    existing=rows(P/'source/train.jsonl')
    def signature(row):return sha([row['input']['source_count'],row['input']['graph_family'],
        sorted((n['name'],canonical(n['arguments']),tuple(n['depends_on'])) for n in row['trace']['calls'] if not n.get('optional_skip'))])
    seen={signature(row) for row in existing};selected=[];audits=[]
    for i,entry in enumerate(scaffold):
        src=entry['template'];record=None
        for attempt in range(30):
            candidate=deepcopy(src)
            # Deterministically alter only the RNG seed if the actual graph duplicates another case.
            seed_id=entry['cid']+f'-v{attempt}'
            candidate['input']['id']=seed_id
            base.BRANCH_TARGETS[seed_id]=entry['target'];base.WINNER_TARGETS[seed_id]=entry['target']
            try:
                if candidate['input']['source_count']==1 and candidate['input']['graph_family']=='depth_then_parallel':
                    # Expand the old eight fixed paper-query variants with a genuine patent-list fan-out.
                    rng=random.Random(int(sha([seed_id,'patent-fanout'])[:12],16))
                    for _ in range(1000):
                        code=rng.choice(base.stocks);year=rng.choice([2021,2022,2023])
                        graph=base.Graph();head,result=graph.add('search_company_patents',{'stock_code':code,'date_from':f'{year}-01-01','date_to_exclusive':'2025-01-01','limit':2})
                        if len(result['rows'])<2:continue
                        for patent in result['rows']:graph.add('get_patent',{'applicate_number':patent['applicate_number']},[head])
                        ids=base.empty_ids();base.collect(graph.nodes,ids)
                        if any(ids[k]&base.test_ids[k] for k in ids):continue
                        break
                    else:raise RuntimeError('No safe patent fanout')
                    question=(_release_wording()['wording_001'] + f'{code}' + _release_wording()['wording_002'] + f'{year}' + _release_wording()['wording_003'])
                    item=deepcopy(candidate['input']);item.update(messages=[{'role':'user','content':question}],max_depth=2,max_parallel_width=2)
                    trace=deepcopy(candidate['trace']);trace.update(calls=graph.nodes,max_depth=2,max_parallel_width=2)
                    record={'input':item,'trace':trace,'mode':'complex_branch','blueprint_clauses':[question],
                        'oracle':{},'audit_only_metadata_not_in_model_input':True}
                else:record=base.new_case(candidate,entry['index'])
            except RuntimeError:
                if attempt==29:raise
                continue
            sig=signature(record)
            if sig not in seen:seen.add(sig);break
        else:raise RuntimeError('Cannot generate distinct graph '+entry['cid'])
        cid=entry['cid'];record['input'].update(id=cid,base_plan_id=cid)
        record['trace']['id']=cid;record['parent_source_id']=src['input']['id']
        record['generation_origin']={'method':'new actual-query graph; no duplicated episode','prompt_source':str(P/'author.py'),
            'additional_case_focus':'multi-source field binding, conditionals, dependencies and evidence-complete termination'}
        identifiers=base.empty_ids();base.collect(record['trace']['calls'],identifiers)
        assert not any(identifiers[k]&base.test_ids[k] for k in identifiers),(cid,'holdout identifier overlap')
        record['input'].pop('required_items',None)
        selected.append(record);audits.append({'id':cid,'graph_sha256':sig,'source_count':src['input']['source_count'],
            'graph_family':src['input']['graph_family'],'year':entry['year'],'metric':entry['metric'],'target':entry['target'],
            'holdout_identifier_overlap':0})
        if (i+1)%25==0:save(E/'SOURCE_PROGRESS.json',{'completed':i+1,'target':1000})
    assert len(selected)==1000
    assert Counter(r['input']['source_count'] for r in selected)=={1:250,2:250,3:250,4:250}
    assert Counter(r['input']['graph_family'] for r in selected)=={f:250 for f in base.families}
    (E/'source/train.jsonl').write_text(''.join(canonical(r)+'\n' for r in selected))
    save(E/'SOURCE_AUDIT.json',{'passed':True,'n':1000,'safe_company_pool':len(base.stocks),'new_unique_graphs':1000,
        'duplicate_graphs_with_current_1000':0,'holdout_identifier_overlap':0,'numeric_values_synthetic':False,
        'replay_backend':'frozen actual query backend, train partition','question_author':'OSS with original semantic critic',
        'new_cases_all_complex_branch':True,'scaling_interpretation':'Larger set also increases complex dependency coverage; not a pure sample-count-only intervention.',
        'thresholds':{canonical(k):v for k,v in base.THRESHOLDS.items()},'rows':audits})
    save(E/'SOURCE_READY.json',{'passed':True,'n':1000})
    print(json.dumps({'source_ready':1000,'safe_company_pool':len(base.stocks)},ensure_ascii=False))
if __name__=='__main__':main()
