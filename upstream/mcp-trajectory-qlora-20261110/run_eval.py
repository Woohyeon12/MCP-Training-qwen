"""Closed-loop policy evaluation, with format validity reported separately."""
from pathlib import Path
from copy import deepcopy
import argparse,collections,concurrent.futures,datetime,hashlib,json,re,sys,time,urllib.request
ROOT=Path(__file__).resolve().parent;WORK=ROOT.parent
REL=WORK/'mcp-methodology-process-1000-20261109/planning_v2/release'
sys.path[:0]=[str(REL/'runtime'),str(WORK/'mcp-35b-9000-eval-20261106')]
from protocol import prepare as prepare_messages,validate_note,adapt_history,prompt_text
from interface import Interface,validate,clean

from policy_parse import parsed_calls,VERSION as PARSER_VERSION
from history_adapter import public_history
from evaluation_core import grade_policy,canonical
from transformers import AutoTokenizer
P=argparse.ArgumentParser();P.add_argument('--model',required=True);P.add_argument('--port',type=int,default=8022)
P.add_argument('--workers',type=int,default=8);P.add_argument('--dataset');P.add_argument('--limit',type=int,default=0)
P.add_argument('--max-new',type=int,default=3072);P.add_argument('--vllm',action='store_true');P.add_argument('--out')
P.add_argument('--response-cache',action='append',default=[])
A=P.parse_args();OUT=Path(A.out) if A.out else ROOT/'evaluation/results'/A.model;OUT.mkdir(parents=True,exist_ok=True)
TOK=AutoTokenizer.from_pretrained(WORK/'models/Qwen3.5-35B-A3B',local_files_only=True)
sys.path.insert(0,str(WORK/'mcp-tool-policy-study-20261103/release_v1'));import replay_server as backend
backend.SPLIT='test';backend.data.cache_clear()
CATALOG=json.loads((WORK/'mcp-tool-policy-study-20261103/release_v1/tool_catalog.json').read_text())
ID_KEYS=('stock_code','business_number','applicate_number','cn','url_md5')
def collect_ids(value,known):
    if isinstance(value,dict):
        for k,v in value.items():
            if k in ID_KEYS and isinstance(v,str):known[k].add(v)
            collect_ids(v,known)
    elif isinstance(value,list):
        for v in value:collect_ids(v,known)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,o):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(o,ensure_ascii=False,indent=2));t.replace(p)

def generate(ids):
    req={'prompt':ids,'max_tokens':A.max_new,'temperature':0,'top_p':1,'seed':42}
    if A.vllm:req['model']='ktl-method-eval'
    data=json.dumps(req).encode();route='/v1/completions' if A.vllm else '/generate'
    request=urllib.request.Request(f'http://127.0.0.1:{A.port}'+route,data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=7200) as response:r=json.load(response)
    if A.vllm:
        ch=r['choices'][0];return {'text':ch['text'],'completion_tokens':r['usage']['completion_tokens'],
            'finish_reason':ch['finish_reason'],'prompt_tokens':r['usage']['prompt_tokens']}
    return r

def evaluate(case):
    history=adapt_history(case['messages']);tools=case['tools'];catalog={t['name']:t for t in tools}
    api=None;private=case.get('private_interface')
    if private:api=Interface(private['pair_id'],'test',CATALOG)
    known={k:set() for k in ID_KEYS}
    for o in case.get('initial_observations',[]):collect_ids(o['output'],known);collect_ids(o['arguments'],known)
    for m in history:
        if m['role']=='tool':
            try:collect_ids(json.loads(m['content']),known)
            except ValueError:pass
    user='\n'.join(m.get('content','') for m in history if m['role']=='user')
    cached={}
    for cache_dir in A.response_cache:
        p=Path(cache_dir)/(case['id']+'.json')
        if p.exists():cached={d['prompt_sha256']:d for d in json.loads(p.read_text())['decisions']}
    decisions=[];actual=[];hard=[];errors=[];seen=collections.Counter();stopped=False;t=time.monotonic()
    for step in range(14):
        messages=prepare_messages(history,tools);text=prompt_text(TOK,messages)
        ids=TOK(text,add_special_tokens=False)['input_ids']
        if len(ids)+A.max_new>32768:hard.append('context_overflow_no_truncation');break
        prompt_sha=hashlib.sha256(text.encode()).hexdigest();prior=cached.get(prompt_sha)
        response={k:prior[k] for k in ('text','completion_tokens','finish_reason','prompt_tokens')} if prior else generate(ids)
        raw=response['text'];strict_error=None
        try:validate_note(raw,history)
        except Exception as e:strict_error=type(e).__name__+': '+str(e)
        try:calls=parsed_calls(raw,tools);parse_error=None
        except Exception as e:calls=None;parse_error=repr(e)
        decisions.append({**response,'raw':raw,'round':step,'prompt_sha256':prompt_sha,
            'parsed_calls':calls,'parse_error':parse_error,'strict_plan_error':strict_error,'reused_identical_prompt_response':bool(prior)})
        if parse_error:hard.append('output_parse_failure');break
        if not calls:
            if response['finish_reason']=='length':hard.append('incomplete_final_response')
            else:stopped=True
            break
        if len(actual)+len(calls)>24:hard.append('call_budget');break
        native=[];outputs=[];batch_known=deepcopy(known)
        # Record the complete parallel batch, then return each real read-only result.
        for i,c in enumerate(calls):
            tid=f'policy_{step}_{i}';native.append({'id':tid,'type':'function','function':c})
            decoded=None
            try:
                if c['name'] not in catalog:raise ValueError('unknown_tool')
                validate(c['arguments'],catalog[c['name']]['parameters'])
                name,args=api.decode(private['public_to_backend_alias'][c['name']],c['arguments']) if api else (c['name'],c['arguments'])
                for k,v in args.items():
                    if k in ID_KEYS and v not in (None,'') and str(v) not in batch_known[k] and not re.search(r'(?<![A-Za-z0-9])'+re.escape(str(v))+r'(?![A-Za-z0-9])',user):
                        hard.append('unobserved_identifier:'+k);raise ValueError('unobserved_identifier:'+k)
                key=canonical([name,args]);seen[key]+=1
                if seen[key]>2:hard.append('repeated_call_loop');raise ValueError('repeated_call_loop')
                output=clean(deepcopy(backend.TOOLS[name](**args)));decoded={'id':tid,'name':name,'arguments':args,'output':output}
                collect_ids(output,known);actual.append(decoded)
                public=api.wrap(output) if api else output
            except Exception as e:
                errors.append({'round':step,'call':c,'error':repr(e)});public={'error':str(e)}
            outputs.append({'role':'tool','tool_call_id':tid,'name':c['name'],'content':canonical(public)})
        history.append({'role':'assistant','content':raw})
        history.append({'role':'tool','tool_call_id':f't{step}','content':canonical({'results':[{'call_id':f't{step}_{i}','tool':c['name'],'arguments':c['arguments'],'output':json.loads(outputs[i]['content'])} for i,c in enumerate(calls)]})})
        if hard:break
    if not stopped and not hard:hard.append('round_budget')
    result={k:case.get(k) for k in ('id','dataset','parent_id','track','question','source_count','scenario_family','stage')}
    result.update(model=A.model,stopped=stopped,flags=hard,actual_calls=actual,decisions=decisions,
        execution_errors=errors,elapsed_seconds=time.monotonic()-t,finished_utc=now(),parser_version=PARSER_VERSION)
    result.update(grade_policy(case,result))
    result['strict_execution_success']=result['policy_success'] and not errors
    result['premature_finish']=stopped and bool(result['missing_gold_ids'])
    result['behavior_semantic_judgment_pending']=case['track']=='behavior'
    save(OUT/(case['id']+'.json'),result);return result

def summary(rows):
    groups={}
    for r in rows:
        for key in (r['dataset'],r['dataset']+':'+str(r['stage']),r['dataset']+':sources'+str(r['source_count'])):
            groups.setdefault(key,[]).append(r)
    out={}
    for k,rs in groups.items():
        ds=[d for r in rs for d in r['decisions']]
        out[k]={'n':len(rs),'evidence_policy_passed':sum(r['policy_success'] for r in rs),
            'evidence_policy_accuracy':sum(r['policy_success'] for r in rs)/len(rs),
            'premature_finish':sum(r['premature_finish'] for r in rs),'parse_failed_episodes':sum('output_parse_failure' in r['flags'] for r in rs),
            'strict_plan_valid_decisions':sum(d['strict_plan_error'] is None for d in ds),'decisions':len(ds),
            'generation_cap_hits':sum(d['finish_reason']=='length' for d in ds),
            'execution_errors':sum(len(r['execution_errors']) for r in rs),
            'off_reference_calls_need_review':sum(r['condition_review_pending'] for r in rs),
            'behavior_semantic_judgment_pending':sum(r['behavior_semantic_judgment_pending'] for r in rs)}
    return out
def main():
    path=ROOT/'evaluation/cases.private.jsonl';cases=[json.loads(l) for l in path.open()]
    if A.dataset:cases=[c for c in cases if c['dataset']==A.dataset]
    if A.limit:cases=cases[:A.limit]
    audit=json.loads((ROOT/'evaluation/cases_audit.json').read_text());assert hashlib.sha256(path.read_bytes()).hexdigest()==audit['sha256']
    save(OUT/'run_config.json',{'args':vars(A),'started_utc':now(),'cases_sha256':audit['sha256'],
        'parser_version':PARSER_VERSION,'parser_sha256':hashlib.sha256((ROOT/'policy_parse.py').read_bytes()).hexdigest(),
        'history_transport_adapter_sha256':hashlib.sha256((ROOT/'history_adapter.py').read_bytes()).hexdigest(),
        'evaluator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'train_inference_formatter':'trajectory protocol.prepare + protocol.prompt_text; model public notes retained in history',
        'context':32768,'truncation':False,'reference_not_in_model_prompt':True,
        'strict_plan_validity_separate_from_policy_success':True})
    done=[];pending=[]
    for c in cases:
        p=OUT/(c['id']+'.json')
        if p.exists():done.append(json.loads(p.read_text()))
        else:pending.append(c)
    t=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=A.workers) as pool:
        futures={pool.submit(evaluate,c):c for c in pending}
        for f in concurrent.futures.as_completed(futures):
            try:r=f.result()
            except BaseException as e:
                save(OUT/'fatal.json',{'id':futures[f]['id'],'error':repr(e),'utc':now()});raise
            done.append(r);progress={'stage':'evaluating','utc':now(),'completed':len(done),'target':len(cases),
                'elapsed_sec':time.monotonic()-t,'groups':summary(done)}
            save(OUT/'progress.json',progress);print(json.dumps({'completed':len(done),'target':len(cases),'last_id':r['id']}),flush=True)
    save(OUT/'summary.json',{'stage':'completed','utc':now(),'n':len(done),'groups':summary(done)})
if __name__=='__main__':main()

