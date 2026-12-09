"""OSS authors public-prefix-only decisions; gold replay and field coverage are external."""

from functools import lru_cache as _release_cache

@_release_cache(maxsize=1)
def _release_wording():
    import json
    import os
    from pathlib import Path
    local = Path(__file__).with_name('author.py.wording.json')
    if local.is_file():
        return json.loads(local.read_bytes())
    package = os.environ.get("MCP_PRIVATE_DATA")
    if package:
        return json.loads((Path(package) / 'work/mcp-cot-scale-5000-20261117/expansion/author.py.wording.json').read_bytes())
    raise FileNotFoundError("Restore the private dataset or set MCP_PRIVATE_DATA to its checkout.")

from pathlib import Path
from copy import deepcopy
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import argparse,hashlib,importlib.util,json,re,sys,time,urllib.request,threading
import itertools
P=Path(__file__).resolve().parent;W=P.parent.parent;A=W/'mcp-trajectory-qlora-20261110'
sys.path.insert(0,str(P))
from protocol import canonical,sha,prepare,append_step,call_key,pointer,tools_flat,protocol_sha
import teacher_base as base
RECOVERY_MODULE=None
RECOVERY_LOCK=threading.Lock()
QUERY_POOL={}
RUN_ID=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')

AUTHOR_NOTE='''주석 작성 보조 지침(학습 입력에는 포함되지 않음): 질문의 모든 산출물을 실제 도구 필드에 연결하세요. 계산·비교·대상 선택은 이미 받은 값으로 판단하고, 준비된 다음 조회까지 같은 응답에 이어서 담으세요. 비교만 남았다고 tool_calls=[]를 출력하지 마세요. 검색어의 출처(입력 기사 제목·특허 제목·첫 논문 제목)를 구분하고 선행 결과를 받아야 하는 호출은 기다리세요. 목록 식별자 확보와 상세 필드 확보를 구분하세요. 계획은 자료 조회 단위로 간결하게 쓰고 이후 반복하지 마세요. 완료한 작업의 evidence는 그 작업에 실제로 반환된 결과의 필요한 필드를 가리키세요. 필요한 필드가 이미 있으면 불필요한 조회를 추가하지 말고, 모두 충족됐으면 종료하세요. 장문의 생각·반성문이나 새 출력 필드는 쓰지 마세요.'''
def now():return datetime.now(timezone.utc).isoformat()

def normalize_public_arguments(obj,history):
    changes=[];question='\n'.join(m.get('content','') for m in history if m['role']=='user')
    patterns={'search_company':r'회사 검색은 (\d+)개','search_company_patents':r'특허 목록은 (\d+)건','search_papers':r'논문 검색은 (\d+)편','search_portal_news':r'뉴스 목록은 (\d+)건'}
    for i,c in enumerate(obj['tool_calls']):
        values=re.findall(patterns[c['name']],question) if c['name'] in patterns else []
        if len(set(values))==1 and c['arguments'].get('limit')!=int(values[0]):
            changes.append({'path':f'/tool_calls/{i}/arguments/limit','before':c['arguments'].get('limit'),'after':int(values[0]),'rule':'copy explicit per-tool limit from actual user question'});c['arguments']['limit']=int(values[0])
        if c['name']=='search_portal_news' and 'affiliation이 배열이면 첫 항목' in question:
            found=[r for m in history if m['role']=='tool' for r in json.loads(m['content'])['results'] if r['tool']=='get_paper']
            if len(found)==1:
                value=(found[0]['output'].get('row') or {}).get('affiliation')
                if isinstance(value,list):value=value[0] if value else None
                if isinstance(value,str) and value and c['arguments'].get('term')!=value:
                    changes.append({'path':f'/tool_calls/{i}/arguments/term','before':c['arguments'].get('term'),'after':value,'rule':'copy exact first affiliation from already observed paper detail','call_id':found[0]['call_id']});c['arguments']['term']=value
    return changes

def normalize_topology(obj,nodes):
    if 'plan' not in obj:return None
    plan=obj['plan']
    if Counter(x['tool'] for x in plan)!=Counter(x['name'] for x in nodes):return None
    initial={call_key(n):n['id'] for n in nodes if not n['depends_on'] and not n.get('optional_skip')};anchors={}
    for rid,c in zip(obj['update']['execute'],obj['tool_calls']):
        if call_key(c) in initial:anchors[rid]=initial[call_key(c)]
    kinds=sorted({n['name'] for n in nodes});choices=[]
    for kind in kinds:
        ps=[p['id'] for p in plan if p['tool']==kind];ns=[n['id'] for n in nodes if n['name']==kind]
        choices.append([dict(zip(ps,perm)) for perm in itertools.permutations(ns) if all(r not in anchors or anchors[r]==n for r,n in zip(ps,perm))])
    by_source={n['id']:n for n in nodes};best=None;graphs={}
    for parts in itertools.product(*choices):
        mapping={k:v for part in parts for k,v in part.items()};inverse={v:k for k,v in mapping.items()}
        after={p['id']:sorted(inverse[x] for x in by_source[mapping[p['id']]]['depends_on']) for p in plan}
        cost=sum(len(set(p['after'])^set(after[p['id']])) for p in plan)
        if best is None or cost<best:best=cost;graphs={canonical(after):(after,mapping)}
        elif cost==best:graphs.setdefault(canonical(after),(after,mapping))
    if best in (None,0) or len(graphs)!=1:return None
    after,mapping=next(iter(graphs.values()));before={p['id']:p['after'] for p in plan}
    for p in plan:p['after']=after[p['id']]
    return {'before':before,'after':after,'method':'Unique minimum-edit tool topology from verified requirement graph, anchored to proposed literal input calls; no future argument or result values copied','source_mapping':mapping}
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)
def model_json(messages,schema,name,seed,max_tokens=3072):
    request={'model':'ktl-v2-oss120','messages':messages,'temperature':0.25,'reasoning_effort':'low','max_tokens':max_tokens,'seed':seed,'response_format':{'type':'json_schema','json_schema':{'name':name,'schema':schema,'strict':True}}}
    req=urllib.request.Request('http://127.0.0.1:8099/v1/chat/completions',data=json.dumps(request,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=900) as f:response=json.load(f)
    assert response['choices'][0]['finish_reason']!='length','Author generation limit reached'
    raw=response['choices'][0]['message']['content'];obj=json.loads(re.sub(r'^```(?:json)?\s*|\s*```$','',raw.strip()))
    return obj,{'request':request,'response':response}

def author_question(record):
    cid=record['input']['id'];dest=P/'question_reviews'/(cid+'.json')
    if dest.exists():
        saved=json.loads(dest.read_text());assert saved['blueprint']==record['input']['messages'][0]['content'];return saved['question']
    blueprint=record['input']['messages'][0]['content'];issues=[]
    schema={'type':'object','properties':{'question':{'type':'string'}},'required':['question'],'additionalProperties':False}
    review_schema={'type':'object','properties':{'passed':{'type':'boolean'},'issues':{'type':'array','items':{'type':'string'}}},'required':['passed','issues'],'additionalProperties':False}
    for attempt in range(3):
        messages=[{'role':'system','content':_release_wording()['wording_009']},{'role':'user','content':canonical({'requirements':blueprint,'previous_issues':issues})}]
        question,receipt=model_json(messages,schema,'task_question',int(sha([cid,'q',attempt])[:8],16)%2147483647,2200)
        q=question['question']
        if not 80<len(q)<min(2200,1.35*len(blueprint)):
            issues=['명세의 전체 요구를 담은 80~2200자 사용자 요청문을 작성하세요.'];save(P/'raw'/f'{cid}.question.{attempt}.json',receipt);continue
        if re.search(r'수 없|현재 환경|이용하셔|접근하셔|실시간|KIPRIS|KIPO|KISTI|Scopus|KRX',q):
            issues=['답변·거절·외부기관 안내를 작성하지 말고 사용자의 요청 질문만 작성하세요. 명세에 없는 실시간 조회나 기관을 추가하지 마세요.'];save(P/'raw'/f'{cid}.question.{attempt}.json',receipt);continue
        literals=set(re.findall(r'\d+',blueprint))
        missing=[x for x in literals if x not in q]
        if missing:issues=['요구 명세의 숫자·식별자 표기를 누락함'];save(P/'raw'/f'{cid}.question.{attempt}.json',receipt);continue
        critic,_receipt=model_json([{'role':'system','content':'질문과 요구 명세의 의미 일치만 검수하세요. 동의어·문장 재배치는 허용합니다. 대상, 기간 경계, 상한, 비교 기준, 동률, 원천 제목의 출처, 조건부 조회, 필요한 상세 필드가 누락되거나 추가됐으면 passed=false입니다. 요청하지 않은 조회나 정답을 새로 요구하지 마세요.'},{'role':'user','content':canonical({'requirements':blueprint,'question':q})}],review_schema,'question_semantic_check',int(sha([cid,'review',attempt])[:8],16)%2147483647,1600)
        save(P/'raw'/f'{cid}.question.{attempt}.json',receipt);save(P/'raw'/f'{cid}.question_review.{attempt}.json',_receipt)
        if critic['passed']:
            save(dest,{'question':q,'review':critic,'attempt':attempt,'blueprint':blueprint,'author_model':'ktl-v2-oss120'});return q
        issues=critic['issues']
    save(dest,{'question':blueprint,'review':{'passed':True,'method':'exact requirement assembly; unsafe OSS wording rejected'},'attempt':3,'blueprint':blueprint,'author_model':None,'rejected_oss_issues':issues})
    return blueprint

def proof_paths(node):
    if node.get('required_evidence_paths'):return node['required_evidence_paths']
    return {'search_company':['/rows'],'aggregate_company_patents':['/year_counts'],'search_company_patents':['/rows'],'get_patent':['/detail'],'search_papers':['/rows'],'get_paper':['/row'],'search_portal_news':['/rows'],'get_portal_news':['/row']}[node['name']]
def covers(path,needed):return path==needed or needed.startswith(path.rstrip('/')+'/')
def check_proof(obj,history,executed,node_by_call):
    evidence=list(obj['update']['evidence'])
    for m in history:
        if m['role']=='assistant':
            try:evidence+=json.loads(m['content']).get('update',{}).get('evidence',[])
            except (ValueError,TypeError):pass
    for rid in obj['update']['done']:
        evidence_for=[e for e in evidence if e['requirement']==rid and e['call_id'] in executed.get(rid,[])]
        required={p for cid in executed.get(rid,[]) for p in proof_paths(node_by_call[cid])}
        if not all(any(covers(e['pointer'],p) for e in evidence_for) for p in required):
            raise ValueError('완료 근거가 그 작업에서 실제 반환된 필요한 산출물 필드를 가리키지 않습니다. 작업 '+rid+'의 관측된 결과에서 '+','.join(sorted(required))+'를 확인하세요. 식별자만으로 상세 요구를 완료 처리하지 마세요.')

def normalize_proofs(obj,executed,node_by_call,observed):
    original=deepcopy(obj['update']['evidence']);done=set(obj['update']['done'])
    evidence=[e for e in original if e['requirement'] not in done]
    for rid in obj['update']['done']:
        assert executed.get(rid),'Completion requires a correctly returned tool result or an observed empty-candidate branch'
        cid=executed[rid][-1]
        for p in proof_paths(node_by_call[cid]):
            pointer(observed[cid],p)
            evidence.append({'requirement':rid,'call_id':cid,'pointer':p})
    obj['update']['evidence']=evidence
    return {'before':original,'after':evidence,'method':'Code links each completed plan ID only to its actually returned correct call and required output container; no action or argument is changed'} if original!=evidence else None

def normalize_returned_state(obj,plan,executed):
    if plan is None:return None
    u=obj['update'];before={'done':u['done'],'remaining':u['remaining']}
    u['done']=[p['id'] for p in plan if executed.get(p['id'])]
    u['remaining']=[p['id'] for p in plan if not executed.get(p['id'])]
    after={'done':u['done'],'remaining':u['remaining']}
    return {'before':before,'after':deepcopy(after),'method':'Actual correctly returned calls, including conditional absence only after an observed empty candidate result'} if before!=after else None

def compiled_step(record,plan,gold,executed,node_by_call,history,observed):
    """Fallback labels are explicitly code-authored; every nondefault value must be public."""
    nodes=record['trace']['calls'];source={n['id']:n for n in nodes};was_initial=plan is None
    labels={'search_company':_release_wording()['wording_001'],'aggregate_company_patents':_release_wording()['wording_002'],'search_company_patents':_release_wording()['wording_003'],'get_patent':_release_wording()['wording_004'],'search_papers':_release_wording()['wording_005'],'get_paper':_release_wording()['wording_006'],'search_portal_news':_release_wording()['wording_007'],'get_portal_news':_release_wording()['wording_008']}
    if was_initial:
        mapping={f'r{i+1}':n['id'] for i,n in enumerate(nodes)};inv={v:k for k,v in mapping.items()}
        plan=[{'id':inv[n['id']],'goal':labels[n['name']],'tool':n['name'],'after':[inv[x] for x in n['depends_on']]} for n in nodes]
    else:
        anchors={rid:node_by_call[cids[0]]['id'] for rid,cids in executed.items() if cids and not node_by_call[cids[0]].get('optional_skip')}
        # Empty branches share the search observation, not a fabricated detail result.
        anchors={rid:nid for rid,nid in anchors.items() if next(p for p in plan if p['id']==rid)['tool']==source[nid]['name']}
        kinds=sorted({n['name'] for n in nodes});choices=[]
        for kind in kinds:
            ps=[p['id'] for p in plan if p['tool']==kind];ns=[n['id'] for n in nodes if n['name']==kind];assert len(ps)==len(ns)
            choices.append([dict(zip(ps,perm)) for perm in itertools.permutations(ns) if all(r not in anchors or anchors[r]==n for r,n in zip(ps,perm))])
        pb={p['id']:p for p in plan}
        def ancestors(by,k,field):
            out=set(by[k][field])
            for x in list(out):out|=ancestors(by,x,field)
            return out
        mapping=None
        for parts in itertools.product(*choices):
            candidate={k:v for part in parts for k,v in part.items()}
            if all({candidate[x] for x in ancestors(pb,p['id'],'after')}==ancestors(source,candidate[p['id']],'depends_on') for p in plan):mapping=candidate;break
        assert mapping is not None,'Cannot safely map the verified requirements to the public plan'
        inv={v:k for k,v in mapping.items()}
    question='\n'.join(m['content'] for m in history if m['role']=='user');question=question.replace('\u2011','-').replace('\u2013','-')
    facts=[]
    def collect(value,cid,path=''):
        if isinstance(value,dict):
            for k,v in value.items():collect(v,cid,path+'/'+str(k))
        elif isinstance(value,list):
            for i,v in enumerate(value):collect(v,cid,path+'/'+str(i))
        elif isinstance(value,(str,int,float)):facts.append((value,cid,path))
    for cid,value in observed.items():collect(value,cid)
    quantitative_checks=[];oracle=record.get('oracle',{})
    if oracle.get('metric'):
        def metric(value,kind):
            ys=sorted(value['year_counts'],key=lambda x:x['year']);v=[x['distinct_applications'] for x in ys]
            return {'sum':sum(v),'last':v[-1],'increase':v[-1]-v[0],'decrease':v[0]-v[-1],'mean':sum(v)/len(v)}[kind]
        agg=[(cid,node_by_call[cid],value) for cid,value in observed.items() if node_by_call[cid]['name']=='aggregate_company_patents']
        if any(n['name']=='search_company_patents' for n in gold):
            if 'selected_limit' in oracle:
                assert len(agg)==1;value=metric(agg[0][2],oracle['metric']);limit=2 if value>=oracle['threshold'] else 1
                assert str(oracle['threshold']) in question or f"{oracle['threshold']:g}" in question
                assert all(n['arguments']['limit']==limit for n in gold if n['name']=='search_company_patents')
                quantitative_checks.append({'observed_call':agg[0][0],'metric':oracle['metric'],'computed':value,'threshold_in_question':oracle['threshold'],'selected_limit':limit})
            elif 'chosen_stock_code' in oracle:
                order={n['id']:i for i,n in enumerate(nodes)};agg.sort(key=lambda x:order[x[1]['id']]);assert len(agg)==2
                vals=[metric(x[2],oracle['metric']) for x in agg];chosen=agg[0 if vals[0]>=vals[1] else 1][1]['arguments']['stock_code']
                assert all(n['arguments']['stock_code']==chosen for n in gold if n['name']=='search_company_patents')
                quantitative_checks.append({'observed_calls':[x[0] for x in agg],'metric':oracle['metric'],'computed_values':vals,'selected_stock_code':chosen,'tie_rule':'first input'})
    from protocol import DEFAULTS
    proofs=[];calls=[];execute=[]
    for n in gold:
        c={'name':n['name'],'arguments':deepcopy(n['arguments'])}
        for key,value in c['arguments'].items():
            if value in ('',None) or DEFAULTS.get(c['name'],{}).get(key,object())==value:
                proofs.append({'tool':c['name'],'field':key,'method':'documented default or empty optional filter'});continue
            typed={'stock_code':'stock_code','business_number':'business_number','cn':'cn','applicate_number':'applicate_number','url_md5':'url_md5'}
            matches=[(cid,path) for v,cid,path in facts if v==value and (key not in typed or path.endswith('/'+typed[key]))]
            if matches:proofs.append({'tool':c['name'],'field':key,'method':'exact already observed value','observations':matches[:2]})
            else:
                if c['name']=='search_company_patents' and key in ['date_from','date_to_exclusive']:
                    ranges=re.findall(r'(20\d{2})(?:년)?\s*(?:~|부터)\s*(20\d{2})(?:년)?\s*(?:까지)?[^.]{0,35}출원\s*집계',question)
                    derived={f'{int(lo) if key=="date_from" else int(hi)+1}-01-01' for lo,hi in ranges}
                    if value in derived:
                        proofs.append({'tool':c['name'],'field':key,'method':'Inclusive calendar-year patent range in actual question converted to January 1 inclusive / next January 1 exclusive','question_year_ranges':ranges});continue
                assert str(value) in question,('Nonpublic fallback argument',record['input']['id'],c['name'],key,value)
                proofs.append({'tool':c['name'],'field':key,'method':'literal in actual user question'})
        rid=inv[n['id']];assert not executed.get(rid),'Fallback must not repeat completed work';execute.append(rid);calls.append(c)
    obj=({'plan':plan} if was_initial else {})|{'update':{'done':[],'remaining':[],'execute':execute,'evidence':[]},'tool_calls':calls}
    obj['update']['done']=[p['id'] for p in plan if executed.get(p['id'])];obj['update']['remaining']=[p['id'] for p in plan if not executed.get(p['id'])]
    normalization=normalize_proofs(obj,executed,node_by_call,observed)
    return obj,plan,normalization,{'author':'verified code; rejected OSS proposals are not labels','public_argument_proofs':proofs,'quantitative_checks':quantitative_checks,'source_mapping':mapping,'no_future_output_used':True}

def propose(public,plan,observed,tools,cid,step,attempt,errors):
    messages=deepcopy(public);messages[0]['content']+='\n\n'+AUTHOR_NOTE
    if errors:messages.append({'role':'user','content':'작성 검증 피드백(정답 인수나 미래 결과는 미제공): '+canonical(errors[-3:])+' 이전 후보는 실제 도구 관측이 아닙니다. 지적된 조건·준비 작업·누락된 병렬 형제 조회를 원래 질문과 실제 관측에 대조하여 전체 JSON을 수정하세요.'})
    request,response=base.teacher(messages,int(sha([RUN_ID,cid,step,attempt])[:8],16)%2147483647,plan,observed,tools)
    receipt=P/'raw'/RUN_ID/f'{cid}.step{step}.attempt{attempt}.json';save(receipt,{'prefix_sha256':sha(public),'at_utc':now(),'request':request,'response':response,'author_only_note_not_in_training_input':True})
    assert response['choices'][0]['finish_reason']!='length','Teacher output limit reached'
    return json.loads(response['choices'][0]['message']['content']),str(receipt.relative_to(P))

def full_episode(record,attempts=2):
    item=record['input'];cid=item['id'];dest=P/'episodes/train'/(cid+'.json')
    if dest.exists():
        saved=json.loads(dest.read_text());assert saved['source_sha256']==sha(record)
        if record['mode']=='complex_branch':assert next(m['content'] for m in saved['messages'] if m['role']=='user')==json.loads((P/'question_reviews'/(cid+'.json')).read_text())['question']
        return saved
    tools=tools_flat(item['tools']);history=[deepcopy(m) for m in item['messages'] if m['role']!='system']
    if record['mode']=='complex_branch':history[0]['content']=author_question(record)
    nodes=record['trace']['calls'];levels=sorted({n['level'] for n in nodes if not n.get('optional_skip')});plan=None;observed={};done=set();executed={};node_by_call={};steps=[];source_observed={};resolved_absences=set()
    checkpoint=P/'checkpoints'/(cid+'.json')
    if checkpoint.exists():
        cp=json.loads(checkpoint.read_text());assert cp['source_sha256']==sha(record)
        history=cp['history'];plan=cp['plan'];observed=cp['observed'];done=set(cp['done']);executed=cp['executed'];node_by_call=cp['node_by_call'];steps=cp['steps'];source_observed=cp['source_observed'];resolved_absences=set(cp['resolved_absences'])
    for step,level in enumerate(levels+[None]):
        if step<len(steps):continue
        if plan:
            for n in nodes:
                if n.get('optional_skip') and n['id'] not in resolved_absences and n['absence_parent'] in source_observed:
                    parent_call_id=source_observed[n['absence_parent']]
                    assert observed[parent_call_id]['rows']==[]
                    matches=[p for p in plan if p['tool']==n['name'] and not executed.get(p['id'])]
                    assert len(matches)==1,(item['id'],'Ambiguous conditional absence task')
                    executed[matches[0]['id']]=[parent_call_id]
                    resolved_absences.add(n['id'])
        gold=[] if level is None else [n for n in nodes if n['level']==level and not n.get('optional_skip')]
        expected=[{'name':n['name'],'arguments':n['arguments']} for n in gold];public=prepare(history,tools);errors=[]
        accepted=None
        for attempt in range(attempts):
            obj=None
            try:
                obj,receipt=propose(public,plan,observed,tools,cid,step,attempt,errors)
                public_changes=normalize_public_arguments(obj,history)
                topology_change=normalize_topology(obj,nodes) if step==0 else None
                state_change=normalize_returned_state(obj,plan,executed)
                normalization=normalize_proofs(obj,executed,node_by_call,observed)
                newplan,newdone=base.check(obj,tools,history,step==0,plan,observed,done,expected,nodes,executed)
                check_proof(obj,history,executed,node_by_call)
                if re.search(r'KIPRIS|KIPO|KISTI|Scopus|KRX',canonical(obj.get('plan',[]))):raise ValueError('계획에 관측되지 않은 외부 기관·데이터베이스명을 추가하지 마세요.')
                accepted=obj,newplan,newdone,receipt,normalization,public_changes,topology_change,state_change,None;break
            except Exception as e:errors.append({'issue':str(e)[:5000],'failed_candidate_not_observed_evidence':obj})
        if accepted is None:
            save(P/'failures'/(cid+'.json'),{'id':cid,'step':step,'errors':errors})
            obj,newplan,normalization,authorship=compiled_step(record,plan,gold,executed,node_by_call,history,observed)
            newplan,newdone=base.check(obj,tools,history,step==0,plan,observed,done,expected,nodes,executed);check_proof(obj,history,executed,node_by_call)
            accepted=obj,newplan,newdone,None,normalization,[],None,None,authorship
        obj,plan,done,receipt,normalization,public_changes,topology_change,state_change,authorship=accepted;calls=obj['tool_calls'];lookup={call_key(n):n for n in gold};outputs=[base.clean(lookup[call_key(c)]['output']) for c in calls]
        for i,(call,output) in enumerate(zip(calls,outputs)):
            pcid=f't{step}_{i}';observed[pcid]=output;executed.setdefault(obj['update']['execute'][i],[]).append(pcid);node_by_call[pcid]=lookup[call_key(call)];source_observed[lookup[call_key(call)]['id']]=pcid
        obj=({'plan':obj['plan']} if step==0 else {})|{'update':obj['update'],'tool_calls':calls}
        steps.append({'step':step,'target':obj,'outputs':outputs,'reference_batch_verified':True,'teacher_receipt':receipt,'evidence_normalization':normalization,'public_argument_normalization':public_changes,'topology_normalization':topology_change,'returned_state_normalization':state_change,'code_authored_fallback':authorship})
        append_step(history,json.dumps(obj,ensure_ascii=False,separators=(',',':')),calls,outputs,step)
        save(checkpoint,{'source_sha256':sha(record),'history':history,'plan':plan,'observed':observed,'done':sorted(done),'executed':executed,'node_by_call':node_by_call,'steps':steps,'source_observed':source_observed,'resolved_absences':sorted(resolved_absences)})
    ep={'id':cid,'base_plan_id':item['base_plan_id'],'split':'train','mode':record['mode'],'source_count':item['source_count'],'graph_family':item['graph_family'],'source_sha256':sha(record),'messages':prepare(history,tools),'steps':steps,'teacher':'ktl-v2-oss120','protocol_sha256':protocol_sha(),'masked_assistant_indices':[],'audit_requirements':nodes,'source_oracle':record.get('oracle',{}),'reference_actions_in_author_request':False,'future_results_in_author_request':False}
    save(dest,ep);return ep

def recovery_episode(record):
    cid=record['input']['id'];dest=P/'episodes/train'/(cid+'.json')
    if dest.exists():return json.loads(dest.read_text())
    global RECOVERY_MODULE
    with RECOVERY_LOCK:
        if RECOVERY_MODULE is None:
            spec=importlib.util.spec_from_file_location('recovery_builder',P/'recovery_dependency.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);RECOVERY_MODULE=module
        module=RECOVERY_MODULE
    old=json.loads((A/'episodes/train'/(cid+'.json')).read_text())
    opts=module.mutation_options(old,record,QUERY_POOL);assert opts
    eligible=[o for o in opts if o['stage']>0] or opts
    kinds=sorted({o['kind'] for o in eligible});kind=kinds[int(sha([cid,'different-errors'])[:6],16)%len(kinds)]
    eligible=sorted([o for o in eligible if o['kind']==kind],key=lambda o:sha([cid,o]));option=eligible[int(sha([cid,'variant'])[:6],16)%len(eligible)]
    ep=module.construct(old,option);ep['id']=cid;ep['mode']='recovery';ep['source_sha256']=sha(record);ep['graph_family']=record['input']['graph_family'];ep['source_count']=record['input']['source_count']
    repair_index=ep['recovery']['repair_message_index'];public=deepcopy(ep['messages'][:repair_index]);plan=json.loads(next(m['content'] for m in public if m['role']=='assistant'))['plan'];observed={}
    for m in public:
        if m['role']=='tool':
            for v in json.loads(m['content'])['results']:observed[v['call_id']]=v['output']
    expected=json.loads(ep['messages'][repair_index]['content']);expected['update'].pop('review',None)
    errors=[];accepted=None
    for attempt in range(8):
        obj=None
        try:
            obj,receipt=propose(public,plan,observed,tools_flat(record['input']['tools']),cid,'recovery',attempt,errors)
            assert set(obj)=={'update','tool_calls'},'Keep original update/tool_calls format'
            if Counter(map(call_key,obj['tool_calls']))!=Counter(map(call_key,expected['tool_calls'])):
                differences={}
                for call in obj['tool_calls']:
                    peers=[c for c in expected['tool_calls'] if c['name']==call['name']]
                    if peers:
                        ds=[sorted(k for k in set(call['arguments'])|set(peer['arguments']) if json.loads(call_key(call))[1].get(k)!=json.loads(call_key(peer))[1].get(k)) for peer in peers]
                        differences[call['name']]=min(ds,key=len)
                raise ValueError('현재 조건을 충족하지 않은 작업만 보완 조회하세요. 조건이 다른 인수명='+canonical(differences)+'; 필요한 도구 종류='+canonical(dict(Counter(c['name'] for c in expected['tool_calls'])))+' 정답 인수값은 주어지지 않으므로 질문과 실제 관측에서 찾으세요.')
            assert set(obj['update']['done'])==set(expected['update']['done']),'잘못된 조건의 조회는 완료로 표시하지 마세요. 실제 조건을 충족한 이전 작업과 정상 반환된 병렬 형제 작업만 done에 포함하세요.'
            assert set(obj['update']['remaining'])==set(expected['update']['remaining'])
            bykey={call_key(c):rid for c,rid in zip(obj['tool_calls'],obj['update']['execute'])}
            assert all(bykey[call_key(c)]==rid for c,rid in zip(expected['tool_calls'],expected['update']['execute'])),'execute의 작업ID와 실제 호출 도구가 대응해야 합니다.'
            for e in obj['update']['evidence']:
                assert e['call_id'] in observed;pointer(observed[e['call_id']],e['pointer'])
            # Normalize independent sibling order only; never change a proposed argument.
            obj['tool_calls']=expected['tool_calls'];obj['update']['execute']=expected['update']['execute'];accepted=obj,receipt;break
        except Exception as e:errors.append({'issue':str(e)[:3000],'failed_candidate_not_observed_evidence':obj})
    if accepted is None:
        accepted=expected,None
        ep['recovery']['code_authored_correction']={'reason':'Independent OSS attempts rejected; no rejected output is a positive label','errors':errors,'method':'Original independently verified OSS normal actions applied to the missing or wrong-condition stage; actual frozen query result checks required before training'}
    obj,receipt=accepted;ep['messages'][repair_index]['content']=canonical(obj)
    for m in ep['messages']:
        if m['role']=='assistant':
            v=json.loads(m['content']);v.get('update',{}).pop('review',None);m['content']=canonical(v)
    ep['steps']=[{'step':j,'target':json.loads(m['content']),'message_index':i,'supervised':i not in ep['masked_assistant_indices'],'reference_batch_verified':i not in ep['masked_assistant_indices']} for j,(i,m) in enumerate((i,m) for i,m in enumerate(ep['messages']) if m['role']=='assistant')]
    ep['recovery']['teacher']='Original OSS normal actions + code-authored verified correction' if receipt is None else 'OSS independently proposed correction from visible wrong-condition history; code checks against actual replay';ep['recovery']['teacher_receipt']=receipt
    ep['recovery']['normalization']='Independent sibling order and canonical default arguments only; proposed values must already be equivalent to the verified correction'
    ep['audit_requirements']=record['trace']['calls'];save(dest,ep);return ep

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=24);p.add_argument('--pilot',action='store_true');p.add_argument('--retry',action='store_true');args=p.parse_args()
    records=[json.loads(l) for l in (P/'source/train.jsonl').read_text().split('\n') if l.strip()];records=[r for r in records if r['mode']!='preserved']
    for r in records:
        for n in r['trace']['calls']:
            for key in ['query','term','company_name']:
                if n['arguments'].get(key):QUERY_POOL.setdefault((n['name'],key),[]).append(n['arguments'][key])
    if args.pilot:
        wanted=[];seen=set()
        for r in records:
            key=(r['mode'],r['input']['source_count'],r['input']['graph_family'])
            if key not in seen:seen.add(key);wanted.append(r)
        records=wanted
    start=time.monotonic();results=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(recovery_episode if r['mode']=='recovery' else full_episode,r):r for r in records}
        for f in as_completed(pending):
            r=pending[f]
            try:ep=f.result();item={'id':r['input']['id'],'mode':r['mode'],'passed':True}
            except BaseException as e:item={'id':r['input']['id'],'mode':r['mode'],'passed':False,'error':repr(e)}
            results.append(item);progress={'stage':'authoring','pilot':args.pilot,'completed':len(results),'target':len(records),'passed':sum(x['passed'] for x in results),'failed':sum(not x['passed'] for x in results),'elapsed_seconds':round(time.monotonic()-start,1),'latest':item}
            save(P/('PILOT_PROGRESS.json' if args.pilot else 'AUTHOR_PROGRESS.json'),progress);print(json.dumps(progress,ensure_ascii=False),flush=True)
    save(P/('PILOT_RESULT.json' if args.pilot else 'AUTHOR_RESULT.json'),{'results':results,'progress':progress})
    return int(any(not r['passed'] for r in results))
if __name__=='__main__':raise SystemExit(main())
