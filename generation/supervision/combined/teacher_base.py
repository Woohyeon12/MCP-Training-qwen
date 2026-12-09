"""Teacher sees public prefixes only; checker never exposes reference actions."""
from pathlib import Path
from copy import deepcopy
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import argparse,json,re,time,urllib.request,hashlib,threading
from jsonschema import validate
from protocol import canonical,sha,prepare,append_step,pointer,tools_flat,call_key,SYSTEM,protocol_sha
from grounding import repair_proposal,VERSION as GROUNDING_VERSION
P=Path(__file__).resolve().parent
def now():return datetime.now(timezone.utc).isoformat()
def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(path)
def clean(value):
    value=deepcopy(value)
    if isinstance(value,dict):value.get('_scope',{}).pop('benchmark_split',None)
    return value
def check(obj,tools,history,first,plan,observed,previous_done,expected,nodes,executed):
    calls=obj['tool_calls'];assert isinstance(calls,list),'tool_calls must be array'
    if first:
        plan=obj['plan'];assert 1<=len(plan)<=16,'Plan must decompose all requested evidence goals'
        ids=[x['id'] for x in plan];assert len(ids)==len(set(ids))
        for x in plan:
            assert isinstance(x['goal'],str) and len(x['goal'])<=180
            assert re.search('[가-힣]',x['goal']),'Write goal in Korean; preserve original tool and field identifiers'
            assert set(x['after'])<=set(ids) and x['id'] not in x['after']
        public_user='\n'.join(m.get('content','') for m in history if m['role']=='user')
        if '회사 선택은 후보 순서와 관계없이 회사명이 정확히' in public_user:
            for x in plan:
                if x['tool'] in ('search_company_patents','aggregate_company_patents','search_portal_news'):
                    assert not re.search(r'첫.{0,5}(?:기업|회사|종목코드)',x['goal']),'사용자는 후보 순서가 아니라 정확히 일치하는 회사명을 선택하도록 요청했습니다. 계획 목표도 첫 후보/첫 코드가 아닌 해당 회사 선택으로 수정하세요. 미래 후보나 코드는 제공하지 않습니다.'
        edges={x['id']:set(x['after']) for x in plan};seen=set()
        for _ in range(len(plan)):
            ready={k for k,v in edges.items() if v<=seen};seen|=ready
        assert seen==set(ids),'Dependency cycle'
        def signatures(items,toolkey,depskey):
            byid={n['id']:n for n in items}
            def ancestors(k):
                out=set(byid[k][depskey])
                for dep in list(out):out|=ancestors(dep)
                return out
            return Counter(canonical([n[toolkey],sorted(byid[x][toolkey] for x in ancestors(n['id']))]) for n in items)
        target_inventory=Counter(n['name'] for n in nodes);actual_inventory=Counter(n['tool'] for n in plan)
        extras=actual_inventory-target_inventory
        extra_nodes={tool:[n['id'] for n in plan if n['tool']==tool] for tool in extras}
        notes=[]
        if 'search_company' in extras:notes.append('사용자가 이미 종목코드를 주었고 기업 정보 자체를 요청하지 않았다면 기업 검색 노드를 삭제하고 그 종목코드로 바로 조회하세요.')
        if 'get_patent' in extras:notes.append('특허 목록에 발명 제목·출원번호·IPC·등록상태가 있습니다. 목록의 제목을 연결하는 데 별도 상세 조회는 필요하지 않습니다. 상세가 명시적으로 요청된 대상만 상세 노드로 만드세요.')
        if 'get_paper' in extras:notes.append('검색 상한과 상세 대상 수는 다릅니다. 첫 논문/첫 후보만 상세 요청됐으면 그 한 편만 계획하세요. 소속·본문 상세가 요청되지 않은 논문을 추가로 읽지 마세요.')
        if 'search_portal_news' in extras:notes.append('같은 뉴스 검색 응답에서 목록·스냅샷 일치 수·조건부 전체기간 URL 집계를 함께 얻습니다. 동일 조건의 건수/목록을 별도 검색 노드로 분리하지 마세요.')
        if 'aggregate_company_patents' in extras:notes.append('표본 전체 일치 수는 특허 목록의 matched_selected_count이며 연간 전체 출원 집계가 아닙니다. 연간 집계를 요청하지 않았다면 집계 노드를 삭제하세요.')
        assert target_inventory==actual_inventory, '계획의 자료 조회 작업 종류·개수가 요청의 검증된 요구와 다릅니다. 검증된 전체 작업의 도구 종류별 개수='+canonical(dict(target_inventory))+'; 부족='+canonical(dict(target_inventory-actual_inventory))+'; 과다='+canonical(dict(extras))+'; 과다 도구의 현재 작업ID='+canonical(extra_nodes)+'. 목록에 없는 도구 종류는 0회이므로 해당 노드를 완전히 삭제하세요. 정답 인수값이나 미래 응답은 제공하지 않습니다. '+' '.join(notes)+' 과다 노드를 제거/병합하고 하위 after 참조도 정리하세요. 같은 응답의 여러 필드는 한 자료확보 목표에 묶으세요.'
        actual_shape=signatures(plan,'tool','after');required_shape=signatures(nodes,'name','depends_on')
        if actual_shape!=required_shape:
            hint=[{'tool_type':json.loads(k)[0],'ancestor_tool_types':json.loads(k)[1],'tasks':v} for k,v in required_shape.items()]
            raise ValueError('계획의 의존 구조가 자료 연결 요구와 다릅니다. 검수 보조정보는 도구 종류의 의존 형태뿐이며 정답 인수나 미래 결과가 아닙니다: '+canonical(hint)+'. 이 관계를 현재 계획의 작업ID after에 반영하세요. 이미 주어진 입력은 독립 조회하고 ID나 제목을 다른 조회에서 받아야 하는 작업만 대기시키세요. 목록의 제목은 상세를 읽기 전에도 사용할 수 있습니다.')
    else:assert 'plan' not in obj,'Do not repeat initial plan'
    ids={x['id'] for x in plan};u=obj['update'];done=set(u['done']);pending=set(u['remaining'])
    assert done|pending==ids and not done&pending,'done/remaining must partition original requirements'
    assert previous_done<=done,'Previously completed requirement disappeared'
    assert done<=set(executed),'Mark a requirement complete only after its mapped tool call has actually returned'
    if first:assert not done and not u['evidence'],'No tool result has been observed yet'
    for e in u['evidence']:
        assert e['requirement'] in ids,'Evidence references unknown requirement'
        assert e['call_id'] in observed,'Evidence uses unobserved call'
        # Earlier observations may support argument selection or a partially
        # satisfied pending goal. Completion itself is independently tied to
        # that goal's actually returned call, not to its prose citations.
        try:pointer(observed[e['call_id']],e['pointer'])
        except (KeyError,IndexError,ValueError,TypeError):raise ValueError('Evidence pointer must resolve inside the observed output root. Use /rows/0/... rather than /output/rows/0/... and inspect actual keys.')
    prior_evidence=[]
    for m in history:
        if m['role']=='assistant':
            try:prior_evidence+=json.loads(m.get('content') or '').get('update',{}).get('evidence',[])
            except (ValueError,AttributeError):pass
    if done:assert done<={e['requirement'] for e in u['evidence']+prior_evidence},'Each completed requirement needs current or previously verified evidence'
    if expected:assert pending and calls,'User evidence collection is not yet complete; reconsider pending work'
    else:assert not calls and not pending,'Evidence collection completed; stop without unnecessary calls'
    assert len(u['execute'])==len(calls) and len(set(u['execute']))==len(calls),'execute must map each call to a distinct pending requirement'
    byid={n['id']:n for n in plan}
    for rid,c in zip(u['execute'],calls):
        assert rid in pending and byid[rid]['tool']==c['name'],'Call must match the pending plan node tool'
        assert set(byid[rid]['after'])<=done,'A required predecessor has not returned yet'
    schemas={t['name']:t.get('parameters',t.get('input_schema')) for t in tools_flat(tools)}
    for c in calls:
        assert set(c)=={'name','arguments'} and c['name'] in schemas,'Unknown tool or invalid call fields'
        validate(c['arguments'],schemas[c['name']])
        assert set(c['arguments'])<=set(schemas[c['name']].get('properties',{})),'Unsupported argument field'
    # Reference stays solely inside checker, not in teacher prompts or error text.
    if Counter(map(call_key,calls))!=Counter(map(call_key,expected)):
        missing=Counter(c['name'] for c in expected)-Counter(c['name'] for c in calls)
        extra=Counter(c['name'] for c in calls)-Counter(c['name'] for c in expected)
        fields={}
        for c in calls:
            same=[e for e in expected if e['name']==c['name']]
            if same:
                pa=json.loads(call_key(c))[1];diffs=[]
                for e in same:
                    ga=json.loads(call_key(e))[1];diffs.append([k for k in set(ga)|set(pa) if ga.get(k)!=pa.get(k)])
                if min(diffs,key=len):fields.setdefault(c['name'],[]).extend(min(diffs,key=len))
        raise ValueError('검증 피드백: 누락된 독립 준비 도구 종류='+canonical(dict(missing))+'; 불필요한 도구 종류='+canonical(dict(extra))+'; 조건이 다른 인수명='+canonical(fields)+'. 정답 인수값은 제공하지 않습니다. 질문과 관측에서 해당 필드의 값을 직접 찾으세요. 준비된 독립 작업을 모두 호출하세요. 목록의 matched_selected_count가 표본 일치 수이며 전체 연간 집계와 다릅니다.')
    return plan,done
def teacher(messages,seed,plan,observed,tools):
    arr=lambda item:{'type':'array','items':item}
    rid={'type':'string'} if plan is None else {'type':'string','enum':[n['id'] for n in plan]}
    evidence={'type':'object','properties':{'requirement':rid,'call_id':{'type':'string','enum':list(observed) or ['NO_OBSERVATIONS_YET']},'pointer':{'type':'string'}},'required':['requirement','call_id','pointer'],'additionalProperties':False}
    update={'type':'object','properties':{'done':arr(rid),'remaining':arr(rid),'execute':arr(rid),'evidence':arr(evidence)},'required':['done','remaining','execute','evidence'],'additionalProperties':False}
    alternatives=[]
    for t in tools_flat(tools):
        parameters=deepcopy(t.get('parameters',t.get('input_schema')));parameters['additionalProperties']=False
        # Required keys prevent grammar property-order constraints from silently
        # skipping optional limits/filters when the model emits query first.
        parameters['required']=list(parameters.get('properties',{}))
        alternatives.append({'type':'object','properties':{'name':{'type':'string','const':t['name']},'arguments':parameters},'required':['name','arguments'],'additionalProperties':False})
    call={'anyOf':alternatives}
    props={}
    if plan is None:
        props['plan']=arr({'type':'object','properties':{'id':{'type':'string'},'goal':{'type':'string'},'tool':{'type':'string','enum':[t['name'] for t in tools_flat(tools)]},'after':arr({'type':'string'})},'required':['id','goal','tool','after'],'additionalProperties':False})
    props.update(update=update,tool_calls=arr(call));schema={'type':'object','properties':props,'required':list(props),'additionalProperties':False}
    request={'model':'ktl-v2-oss120','messages':messages,'temperature':.35,'top_p':.95,
        'reasoning_effort':'low','max_tokens':4096,'seed':seed,'response_format':{'type':'json_schema','json_schema':{'name':'public_execution_note','schema':schema,'strict':True}}}
    req=urllib.request.Request('http://127.0.0.1:8099/v1/chat/completions',data=json.dumps(request).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as response:res=json.load(response)
    return request,res
def process(record,split,attempts):
    item=record['input'];cid=item['id'];dest=P/'episodes'/split/(cid+'.json');fingerprint=sha(record)
    if dest.exists():
        r=json.loads(dest.read_text());assert r['source_sha256']==fingerprint
        if r.get('protocol_sha256')==protocol_sha() and r.get('annotation_repair_version')==GROUNDING_VERSION:return r
        archive=P/'episodes/archive'/split;archive.mkdir(parents=True,exist_ok=True)
        dest.rename(archive/(cid+'.'+str(time.time_ns())+'.json'))
    tools=tools_flat(item['tools']);history=[m for m in item['messages'] if m['role']!='system']
    nodes=record['trace']['calls'];levels=sorted({n['level'] for n in nodes});plan=None;observed={};done=set();steps=[];executed={};source_observed={}
    exclusions=P/'initial_exclusions'/split/(cid+'.json')
    excluded=set(json.loads(exclusions.read_text()).get('receipts',[])) if exclusions.exists() else set()
    for step,level in enumerate(levels+[None]):
        gold=[] if level is None else [n for n in nodes if n['level']==level]
        expected=[{'name':n['name'],'arguments':n['arguments']} for n in gold]
        public=prepare(history,tools);errors=[];accepted=None;previous_candidate=None
        prefix=sha({'messages':public,'stage':'initial' if step==0 else 'update'})
        previous_attempts=list((P/'receipts'/split).glob(cid+f'.step{step}.attempt*.json')) if (P/'receipts'/split).exists() else []
        first_attempt=1+max([int(re.search(r'attempt(\d+)',p.name)[1]) for p in previous_attempts] or [0])
        # Reuse a checked prior candidate if its public prefix is byte-equivalent.
        for path in previous_attempts:
            if step==0 and str(path.relative_to(P)) in excluded:continue
            prior=json.loads(path.read_text())
            if prior.get('prefix_sha256')!=prefix:continue
            try:
                raw_obj=json.loads(prior['response']['choices'][0]['message']['content'])
                obj,repairs=repair_proposal(raw_obj,nodes,gold,plan,observed,source_observed,executed,history)
                newplan,newdone=check(obj,tools,history,step==0,plan,observed,done,expected,nodes,executed)
                accepted=(obj,newplan,newdone,str(path.relative_to(P)),repairs);break
            except Exception:pass
        if accepted is None:
            for attempt in range(first_attempt,first_attempt+attempts):
                messages=deepcopy(public)
                if errors:
                    messages.append({'role':'user','content':'[검증 피드백: 미래 결과나 정답 호출은 제공하지 않음]\n'+canonical({'issues':errors[-3:],'failed_candidate_not_observed_evidence':previous_candidate})+'\n실패한 후보에서 지적된 부분을 수정하세요. 이전 후보는 도구 관측이 아닙니다. 앞의 실제 사용자 요구를 바꾸지 말고 JSON 전체를 다시 작성하세요.'})
                try:
                    request,response=teacher(messages,int(hashlib.sha256((cid+str(step)+str(attempt)).encode()).hexdigest()[:8],16)%2147483647,plan,observed,tools)
                    receipt=P/'receipts'/split/f'{cid}.step{step}.attempt{attempt}.json'
                    save(receipt,{'at_utc':now(),'prefix_sha256':prefix,'reference_actions_in_request':False,'future_results_in_request':False,'request':request,'response':response})
                    assert response['model']=='ktl-v2-oss120'
                    assert response['choices'][0]['finish_reason']!='length','Teacher output limit reached'
                    raw=response['choices'][0]['message']['content'];raw=re.sub(r'^```(?:json)?\s*|\s*```$','',raw.strip());raw_obj=json.loads(raw)
                    obj,repairs=repair_proposal(raw_obj,nodes,gold,plan,observed,source_observed,executed,history);previous_candidate=obj
                    newplan,newdone=check(obj,tools,history,step==0,plan,observed,done,expected,nodes,executed)
                    accepted=(obj,newplan,newdone,str(receipt.relative_to(P)),repairs);break
                except Exception as e:errors.append(str(e)[:4000])
        if accepted is None:
            fail={'id':cid,'split':split,'failed':True,'step':step,'errors':errors,'prefix_sha256':prefix}
            if step>0 and steps:
                excluded.add(steps[0]['teacher_receipt']);save(exclusions,{'receipts':sorted(excluded),'reason':'Replan after a later unresolved decision; do not lock a flawed early plan forever'})
            save(P/'failures'/split/(cid+'.json'),fail);return fail
        obj,plan,done,receipt,repairs=accepted;calls=obj['tool_calls'];lookup={call_key({'name':n['name'],'arguments':n['arguments']}):n for n in gold}
        outputs=[clean(lookup[call_key(c)]['output']) for c in calls]
        for i,o in enumerate(outputs):
            observed[f't{step}_{i}']=o;executed.setdefault(obj['update']['execute'][i],[]).append(f't{step}_{i}')
            n=lookup[call_key(calls[i])];source_observed[n['id']]={'output':o,'public_call_id':f't{step}_{i}','tool':calls[i]['name'],'arguments':calls[i]['arguments']}
        ordered=({'plan':obj['plan']} if step==0 else {})
        ordered.update(update=obj['update'],tool_calls=obj['tool_calls'])
        obj=ordered;raw=json.dumps(obj,ensure_ascii=False,separators=(',',':'))
        steps.append({'step':step,'public_prefix_sha256':prefix,'target':obj,'teacher_receipt':receipt,
            'reference_batch_verified':True,'outputs':outputs,'mechanical_repairs':repairs})
        append_step(history,raw,calls,outputs,step)
    result={'id':cid,'split':split,'source_sha256':fingerprint,'base_plan_id':item['base_plan_id'],
      'graph_family':item['graph_family'],'source_count':item['source_count'],'profile_id':item['profile_id'],
      'tools':tools,'messages':prepare(history,tools),'steps':steps,'teacher':'ktl-v2-oss120','protocol_sha256':protocol_sha(),
      'annotation_repair_version':GROUNDING_VERSION,
      'reference_actions_in_author_request':False,'future_results_in_author_request':False,
      'checker_feedback_can_name_missing_extra_tool_types':True,'checker_feedback_never_includes_reference_argument_values':True,
      'checker_feedback_can_include_abstract_dependency_tool_types':True,
      'teacher_first_proposal_independent_of_reference_actions':True,'public_method_format':'initial_plan_then_observed_progress_v1'}
    save(dest,result);return result
def main():
    a=argparse.ArgumentParser();a.add_argument('--split',default='train');a.add_argument('--workers',type=int,default=32);a.add_argument('--attempts',type=int,default=5);a.add_argument('--pilot',action='store_true');a.add_argument('--limit',type=int);args=a.parse_args()
    rows=[json.loads(l) for l in (P/f'source/{args.split}.jsonl').open()]
    assert json.loads((P/f'source/verified_{args.split}.json').read_text())['mismatches']==0
    if args.pilot:
        seen=set();pilot=[]
        for r in rows:
            key=(r['input']['graph_family'],r['input']['source_count'])
            if key not in seen:seen.add(key);pilot.append(r)
        rows=pilot
    if args.limit:rows=rows[:args.limit]
    start=time.monotonic();done=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(process,r,args.split,args.attempts):r for r in rows}
        for f in as_completed(futures):
            try:r=f.result()
            except BaseException as e:r={'id':futures[f]['input']['id'],'failed':True,'error':repr(e)}
            done.append(r);status={'utc':now(),'split':args.split,'pilot':args.pilot,'completed':len(done),'target':len(rows),
              'passed':sum(not x.get('failed') for x in done),'failed':sum(bool(x.get('failed')) for x in done),'elapsed_sec':time.monotonic()-start}
            save(P/'generation'/f'{args.split}{"_pilot" if args.pilot else ""}_progress.json',status)
            print(json.dumps(status),flush=True)
    save(P/'generation'/f'{args.split}{"_pilot" if args.pilot else ""}_result.json',{'status':status,'failed':[r for r in done if r.get('failed')]})
    return 1 if any(r.get('failed') for r in done) else 0
if __name__=='__main__':raise SystemExit(main())
