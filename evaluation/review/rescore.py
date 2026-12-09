"""Run from the KTL project root on CPU. The historical archives, prompts and model selection remain read-only."""
import os,sys,hashlib,gzip,json,tempfile,copy,datetime
from pathlib import Path
from collections import Counter
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['KTL_THREE_SHOT_RUN']='process_grpo'
os.environ.pop('KTL_GRPO_CHAIN',None)
D=Path(__file__).resolve().parent
PROJECT=D.parents[1]
sys.path[:0]=[str(PROJECT/s) for s in ('src','refinement','ops')]
import benchmark1500 as b
from common import ROOT,read,digest,data_digest
from score_replay import inputs
from policy_decisions import regrade
from sequential_data import initial_parent
from grade_v3 import assess,VERSION,deps,signature,turn
panel,prompts,parser,grade=inputs()
meta=read(D/'data/manifest.json')
assert b.CASE_SHA==meta['source_panel'] and len(panel)==1500
for file,sha in meta['files'].items():assert digest(D/'data'/file)==sha
old={c['id']:c for c in panel}
def stream(f):
    with open(D/'data'/f,encoding='utf8') as lines:yield from map(json.loads,lines)
cases={};modified={r['id']:r for r in read(D/'data/changes.json')}
for k,v in meta['original_digests'].items():
    assert v==data_digest({i:c[k] for i,c in old.items() if c['dataset']=='curated500'})
for c,p in zip(stream('test_private.jsonl'),stream('inference_inputs.jsonl'),strict=True):
    uid=c['id'];before=old[uid]
    assert uid==p['id'] and c['initial_messages']==p['messages'][1:] and c['initial_messages'][-1]['content']==c['question']
    assert c['initial_observations']==before['initial_observations'] and [g['output'] for g in c['gold_calls']]==[g['output'] for g in before['gold_calls']]
    assert (uid in modified)==any(c[k]!=before[k] for k in c)
    if uid in modified:
        change=modified[uid];assert change['original']==before['question'] and c['question']==change['revised']
    # Corrected messages are only used for the reference test. Saved predictions remain
    # bound to the original prompt hashes and are never called new-input inference.
    cases[uid]={**before,**c,'messages':[before['messages'][0],*c['initial_messages']]}
assert len(cases)==500 and len(modified)==39
cases.update({i:c for i,c in old.items() if c['dataset']=='generated1000'})
def write(path,obj):
    path=D/path
    temp=path.with_suffix(path.suffix+'.new')
    temp.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf8')
    temp.replace(path)
def schedule(case):
    ready={h['id'] for h in case.get('initial_observations',[])};remaining=list(case['gold_calls']);steps=[]
    while remaining:
        step=[g for g in remaining if set(deps(g))<=ready]
        assert step,('unreachable',case['id'])
        steps.append(step);ready.update(g['id'] for g in step)
        remaining=[g for g in remaining if g['id'] not in ready]
    return steps
def synthetic(case,steps):
    return dict(stopped=True,flags=[],execution_errors=[],actual_calls=[{**g,'id':f'policy_{n}_{j}'} for n,s in enumerate(steps) for j,g in enumerate(s)])
def check_gold():
    bad=[]
    for i,c in cases.items():
        score=assess(c,synthetic(c,schedule(c)),grade)
        if not score['passed']:bad.append([i,score['issues'][:2],score['missing']])
    if bad:raise RuntimeError(('rejected gold',len(bad),bad[:6]))
    return len(cases)
def validation():
    n=check_gold()
    from train_replay import load_engine
    tests=Counter();replayed=Counter();bad=[]
    with tempfile.TemporaryDirectory() as folder:
        eng=load_engine(Path(folder),save_episode_files=False)
        eng.backend.SPLIT='test';eng.backend.data.cache_clear()
        def try_trace(c,steps):
            it=iter(steps)
            def decide(ids):
                text=json.dumps({'tool_calls':[signature(g) for g in next(it,[])]},ensure_ascii=False)
                return dict(text=text,prompt_tokens=len(ids),completion_tokens=len(eng.TOK.encode(text,add_special_tokens=False)),finish_reason='stop')
            eng.generate=decide
            row=eng.evaluate(c)
            return row,assess(c,row,grade)
        for i,c in cases.items():
            if c['dataset']!='curated500':continue
            kind=i[8:13];steps=schedule(c);gs=c['gold_calls']
            for g in c['initial_observations']+gs:
                out=eng.clean(copy.deepcopy(eng.backend.TOOLS[g['name']](**g['arguments'])))
                assert data_digest(out)==data_digest(g['output']),(i,g['id'])
                replayed['history' if 'dependencies' not in g else 'gold']+=1
            z,ver=try_trace(c,steps)
            if not ver['strict']:bad.append([i,ver['issues'][:2],ver['missing'],z['flags']])
            replayed['questions']+=1
            def negative(label,steps,kind):
                original,v=try_trace(c,steps)
                assert original['policy_success'] and not v['passed'] and any(x['type']==kind for x in v['issues']),(i,label,v)
                tests[label]+=1
            if kind in ('D2-04','D3-04'):negative('duplicate_document',steps+[[gs[0]]],'duplicate')
            if kind=='T3-05':
                negative('reversed_conditional',[[gs[1]],[gs[0]]]+steps[2:],'dependency')
                negative('parallel_conditional',[[gs[0],gs[1]]]+steps[2:],'dependency')
            if kind=='L4-05':
                negative('company_before_confirmation',steps+[[dict(name='search_company_patents',arguments=dict(stock_code=gs[0]['output']['rows'][0]['stock_code'],limit=1))]],'forbidden')
            if kind=='L4-03':
                import re
                negative('internal_number_as_hash',[[dict(name='get_portal_news',arguments={'url_md5':re.search(r'ID (\d+)',c['question'])[1]})]],'forbidden')
            if i in modified and 'dependency' in modified[i]['types']:
                negative('winner_before_aggregation',schedule(old[i]),'dependency')
            if kind=='D2-04':
                assert try_trace(c,[list(reversed(gs))])[1]['passed']
                tests['valid_parallel_reorder']+=1
                negative('same_batch_duplicate',[[*gs,gs[0]]],'duplicate')
            if kind=='T1-01':
                extra=copy.deepcopy(gs[0]);extra['arguments']=grade.__globals__['normalize'](extra['name'],extra['arguments'])
                negative('normalized_duplicate',steps+[[extra]],'duplicate')
            if kind=='M2-01':
                # Confirming source identities before the aggregate step is legal.
                confirm=[dict(name='search_company',arguments={'company_name':g['output']['row']['company_name'],'limit':10}) for g in gs[:2]]
                assert try_trace(c,[steps[0],confirm,*steps[1:]])[1]['passed'],i
                tests['valid_source_confirmation']+=1
            if kind in ('L1-01','L2-01'):
                negative('unsupported_or_unconfirmed',[[dict(name='search_company',arguments={'company_name':'예시','limit':10})]],'forbidden')
            if kind=='H4-05':
                assert try_trace(c,[])[1]['passed']
                tests['valid_history_stop']+=1
            if kind=='L4-02':
                import re
                year=int(re.search(r'(\d{4})년',c['question'])[1])
                negative('unsupported_year_attempt',steps+[[dict(name='aggregate_company_patents',arguments=dict(stock_code=gs[0]['output']['metadata']['stock_code'],year_from=year,year_to=year))]],'forbidden')
            if kind=='L4-01':
                import re
                y=sorted(map(int,re.findall(r'(\d{4})년',c['question'])))
                negative('silent_date_swap',[[dict(name='search_papers',arguments=dict(query=re.search('“([^”]+)”',c['question'])[1],year_from=y[0],year_to=y[1],limit=15))]],'forbidden')
        assert not bad,(len(bad),bad[:6])
    assert replayed=={'gold':1270,'history':139,'questions':500},replayed
    val=dict(positive_gold=n,replayed=dict(replayed),controls=dict(tests),version=VERSION,scorer_sha=digest(D/'grade_v3.py'),data_sha=digest(D/'data/test_private.jsonl'))
    print(val,flush=True);write('validation.json',val)
def folders():
    yield 'alpha',Path(initial_parent()['trial'])/'policy1500'
    runs=ROOT/'runs'
    yield 'grpo_initial',runs/'alpha-process-grpo-100/round-10/trials/01/policy1500'
    for p in sorted((runs/'alpha-grpo-retry-10').glob('grpo-cycle-*/round-10/trials/01/policy1500')):
        yield 'grpo_retry_'+p.parents[3].name[-2:],p
    for p in sorted((runs/'alpha-grpo-decision').glob('round-01/trials/*/policy1500')):
        num=int(p.parent.name)
        if 1<=num<=3:yield 'grpo_'+('BCD'[num-1]),p
def load_rows(path):
    archive=path/'episodes.jsonl.gz';proof=path/'summary.json';pending=path/'pending'
    if archive.is_file() and proof.is_file():
        info=read(proof);sha=digest(archive)
        assert info['predictions_sha256']==sha and info['summary']['cases_sha256']==b.CASE_SHA
        with gzip.open(archive,'rt',encoding='utf8') as src:
            for c,row in zip(panel,map(json.loads,src),strict=True):
                assert row['id']==c['id']
                yield c,row
    else:
        # Never mix rows from an unfinished stratum with a complete score.
        for c in panel:
            if c['dataset']!='curated500':continue
            yield c,read(pending/(c['id']+'.json'))
def score_all():
    check_gold();reports=[];pending=[]
    for model,path in folders():
        full=(path/'episodes.jsonl.gz').is_file() and (path/'summary.json').is_file()
        if not full and not all((path/'pending'/(c['id']+'.json')).is_file() for c in panel if c['dataset']=='curated500'):
            pending.append({'model':model,'practical_files':len(list((path/'pending').glob('KTL-DIV-*.json')))})
            continue
        bind=read(path/'binding.json')
        assert bind['cases_sha256']==b.CASE_SHA and bind['evaluator_sha256']==b.EVAL_SHA
        if full:assert bind['adapter_sha256']==read(path/'summary.json')['adapter_sha256']
        out=[];counters={k:Counter() for k in b.GROUPS};raw_hash=hashlib.sha256()
        for source,z in load_rows(path):
            i=source['id'];c=cases[i]
            # Verify untouched source, model/adapter identity and first prompt before regrading.
            args=bind['model'],prompts[i],grade
            counters[b.group(source)].update(b.count_result(source,z,*args))
            raw_hash.update(data_digest(z).encode())
            row,parse_change=regrade(source,z,parser,grade)
            v2=b.count_result(source,row,*args)
            val=assess(c,row,grade)
            assert val['premature']==bool(v2['premature']),(model,i)
            calls=[dict(id=x['id'],turn=turn(x),**signature(x)) for x in row['actual_calls']]
            errs=[dict(round=e['round'],call=e['call'],error=str(e['error'])[:200]) for e in row['execution_errors']]
            out.append(dict(id=i,track=c['track'],question_changed=c['question']!=source['question'],gold_count=len(c['gold_calls']),
                old=bool(v2['correct']),old_strict=bool(v2['strict_correct']),new=val['passed'],new_strict=val['strict'],
                premature=val['premature'],flags=val['flags'],missing=val['missing'],issues=val['issues'],
                behavior_semantics=val['behavior_semantics'],calls=calls,execution_errors=errs,original_first_prompt_sha=prompts[i]))
        if full:
            assert {k:dict(v) for k,v in counters.items()}==read(path/'summary.json')['summary']['by_group']
        assert len({x['id'] for x in out})==(1500 if full else 500)
        assert sum(x['track']!='policy' for x in out)==500
        reports.append(dict(model=model,adapter_sha=bind['adapter_sha256'],source=str(path.relative_to(ROOT)),full=full,
              source_sha256=digest(path/'episodes.jsonl.gz') if full else None,verified_records_sha256=raw_hash.hexdigest(),items=out))
        print(model,len(out),sum(x['old'] for x in out if x['track']!='policy'),sum(x['new'] for x in out if x['track']!='policy'),flush=True)
    assert reports[0]['model']=='alpha' and len({q['model'] for q in reports})==len(reports)
    results=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),version=VERSION,original_sha=b.CASE_SHA,corrected_sha=digest(D/'data/test_private.jsonl'),
                 scorer_sha=digest(D/'grade_v3.py'),runner_sha=digest(Path(__file__)),models=reports,excluded_incomplete=pending)
    target=D/'scores.json.gz'
    with gzip.open(D/'scores.new.gz','wt',encoding='utf8',compresslevel=6) as w:json.dump(results,w,ensure_ascii=False,separators=(',',':'))
    (D/'scores.new.gz').replace(target);print(target.name,digest(target))
if __name__=='__main__':
    if '--validate' in sys.argv:validation()
    if '--score' in sys.argv:score_all()
