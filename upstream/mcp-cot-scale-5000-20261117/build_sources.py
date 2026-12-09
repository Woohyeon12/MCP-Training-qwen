"""Build new train-only MCP graphs from the same frozen query backend."""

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
        return json.loads((Path(package) / 'work/mcp-cot-scale-5000-20261117/build_sources.py.wording.json').read_bytes())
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
    author=author.replace('127.0.0.1:8084','127.0.0.1:8099').replace("'gpt-oss-120b'","'ktl-v2-oss120'")
    (E/'author.py').write_text(author)
    teacher=(E/'teacher_base.py').read_text().replace('127.0.0.1:8084','127.0.0.1:8099').replace("'gpt-oss-120b'","'ktl-v2-oss120'")
    (E/'teacher_base.py').write_text(teacher)
    if (E/'SOURCE_READY.json').exists():print('Source already ready');return
    sys.path.insert(0,str(P));spec=importlib.util.spec_from_file_location('source_builder',P/'build_sources.py')
    base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    # Expand real search conditions before execution; never alter returned values.
    original_add=base.Graph.add
    base.SCALE_PAPER_FROM=2000;base.SCALE_MIN_CITATIONS=0
    def varied_add(self,name,arguments,*args,**kwargs):
        arguments=deepcopy(arguments)
        if name=='search_papers':
            arguments['year_from']=base.SCALE_PAPER_FROM
            arguments['min_citations']=base.SCALE_MIN_CITATIONS
        return original_add(self,name,arguments,*args,**kwargs)
    base.Graph.add=varied_add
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
    for cohort in range(3):
      for ri,sc in enumerate([1,2,3,4]):
        for ci,family in enumerate(base.families):
            n=62+int((ri+ci)%4 in [0,1])
            templates=sorted(groups[sc,family],key=lambda r:sha(r['input']['id']))
            for j in range(n):
                template=deepcopy(templates[j%len(templates)])
                cid=f'SCALE27-{cohort}-{sc}-{ci}-{j:03d}'
                template['input'].update(id=cid,base_plan_id=cid)
                metric_index=(j+cohort*10)%10
                scaffold.append({'template':template,'index':metric_index,'year':2021+metric_index%2,
                    'metric':base.metrics[metric_index%5][0],'target':((j//10)+cohort)%2==0,'cid':cid})
    for entry in scaffold:
        cid=entry['cid'];base.BRANCH_TARGETS[cid]=entry['target'];base.WINNER_TARGETS[cid]=entry['target']
    existing=rows(P/'source/train.jsonl')+rows(W/'mcp-cot-scale-20261116/expansion/source/train.jsonl')
    def signature(row):
        from protocol import call_key
        byid={n['id']:n for n in row['trace']['calls']}
        memo={}
        def node(key):
            if key not in memo:
                n=byid[key]
                memo[key]=sha([call_key(n),bool(n.get('optional_skip')),sorted(node(p)for p in n['depends_on'])])
            return memo[key]
        return sha(sorted(node(key)for key in byid))
    seen={signature(row) for row in existing};selected=[];audits=[]
    for i,entry in enumerate(scaffold):
        src=entry['template'];record=None
        for attempt in range(300):
            candidate=deepcopy(src)
            # Deterministically alter only the RNG seed if the actual graph duplicates another case.
            seed_id=entry['cid']+f'-v{attempt}'
            candidate['input']['id']=seed_id
            base.BRANCH_TARGETS[seed_id]=entry['target'];base.WINNER_TARGETS[seed_id]=entry['target']
            variant_rng=random.Random(int(sha([seed_id,'actual-query-conditions'])[:12],16))
            base.SCALE_PAPER_FROM=variant_rng.choice([2000,2010,2015,2018,2020,2021,2022,2023])
            base.SCALE_MIN_CITATIONS=variant_rng.choice([0,0,0,1,3,5])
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
                if attempt==299:raise
                continue
            def actual_conditions(text):
                return text.replace('2000~2026년',f'{base.SCALE_PAPER_FROM}~2026년').replace('피인용 0 이상',f'피인용 {base.SCALE_MIN_CITATIONS} 이상')
            for message in record['input']['messages']:
                if message['role']=='user':message['content']=actual_conditions(message['content'])
            record['blueprint_clauses']=[actual_conditions(x) for x in record.get('blueprint_clauses',[])]
            record['actual_search_condition_variant']={'paper_year_from':base.SCALE_PAPER_FROM,'min_citations':base.SCALE_MIN_CITATIONS,'actual_replay_before_storage':True}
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
        if (i+1)%25==0:save(E/'SOURCE_PROGRESS.json',{'completed':i+1,'target':3000})
    assert len(selected)==3000
    assert Counter(r['input']['source_count'] for r in selected)=={1:750,2:750,3:750,4:750}
    assert Counter(r['input']['graph_family'] for r in selected)=={f:750 for f in base.families}
    (E/'source/train.jsonl').write_text(''.join(canonical(r)+'\n' for r in selected))
    save(E/'SOURCE_AUDIT.json',{'passed':True,'n':3000,'safe_company_pool':len(base.stocks),'new_unique_graphs':3000,
        'duplicate_graphs_with_current_1000':0,'holdout_identifier_overlap':0,'numeric_values_synthetic':False,
        'replay_backend':'frozen actual query backend, train partition','question_author':'OSS with original semantic critic',
        'new_cases_all_complex_branch':True,'scaling_interpretation':'Larger set also increases complex dependency coverage; not a pure sample-count-only intervention.',
        'thresholds':{canonical(k):v for k,v in base.THRESHOLDS.items()},'rows':audits})
    save(E/'CANONICAL_GRAPH_UNIQUENESS.json',{'passed':True,'new_n':3000,'normalized_default_arguments':True,'graph_node_ids_ignored':True,'overlaps_with_existing_2000':0,'within_new_duplicates':0})
    save(E/'SOURCE_READY.json',{'passed':True,'n':3000})
    print(json.dumps({'source_ready':3000,'safe_company_pool':len(base.stocks)},ensure_ascii=False))
if __name__=='__main__':main()
