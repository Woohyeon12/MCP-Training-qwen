"""Auditable annotation repairs: topology from source references; values from prior observations only."""
from collections import Counter,defaultdict
from copy import deepcopy
import re,json
from protocol import canonical,pointer
VERSION='verified_topology_observed_binding_and_state_v1'
def repair_proposal(proposal,nodes,expected_nodes,plan,observed,source_observed,executed,history):
    obj=deepcopy(proposal);repairs=[]
    def change(container,key,value,path,rule):
        if container.get(key)!=value:
            repairs.append({'path':path,'before':deepcopy(container.get(key)),'after':deepcopy(value),'rule':rule})
            container[key]=value
    if 'plan' in obj:
        p=obj['plan'];bytool=defaultdict(list);source_bytool=defaultdict(list);source_byid={n['id']:n for n in nodes}
        for n in p:bytool[n['tool']].append(n)
        for n in nodes:source_bytool[n['name']].append(n)
        if Counter(n['tool'] for n in p)==Counter(n['name'] for n in nodes):
            # A unique operation, or equivalent leaf operations with identical
            # parent operation types, can be bound without semantic guessing.
            for i,n in enumerate(p):
                patterns={tuple(sorted(source_byid[d]['name'] for d in x['depends_on'])) for x in source_bytool[n['tool']]}
                if len(patterns)!=1:continue
                parents=next(iter(patterns))
                if not all(len(bytool[t])==1 for t in parents):continue
                needed=[bytool[t][0]['id'] for t in parents]
                # Preserve valid redundant transitive dependencies. Repair only
                # when the original ancestor operation multiset differs.
                pb={x['id']:x for x in p}
                def ancestor_ids(k,vis=None):
                    vis=set() if vis is None else set(vis)
                    if k in vis:raise ValueError('cycle')
                    vis.add(k);out=set(pb[k]['after'])
                    for d in list(out):out|=ancestor_ids(d,vis)
                    return out
                sb=source_byid
                def source_anc(k):
                    out=set(sb[k]['depends_on'])
                    for d in list(out):out|=source_anc(d)
                    return out
                try:
                    current=sorted(pb[d]['tool'] for d in ancestor_ids(n['id']))
                    allowed=[sorted(sb[d]['name'] for d in source_anc(x['id'])) for x in source_bytool[n['tool']]]
                    correct=current in allowed
                except (KeyError,ValueError,TypeError):correct=False
                if not correct:change(n,'after',needed,f'/plan/{i}/after','unambiguous_argument_reference_topology')
        plan=p
    if not plan or 'update' not in obj or not isinstance(obj.get('tool_calls'),list):return obj,repairs
    byid={n['id']:n for n in plan};u=obj['update'];known_done={k for k,v in executed.items() if v and all(cid in observed for cid in v)}
    # Each goal denotes one successful evidence-acquisition operation. Null or
    # missing fields mean availability was checked, never full content certified.
    done=[n['id'] for n in plan if n['id'] in known_done];remaining=[n['id'] for n in plan if n['id'] not in known_done]
    if set(u.get('done',[]))!=set(done) or len(u.get('done',[]))!=len(done):change(u,'done',done,'/update/done','actual_returned_goal_calls')
    if set(u.get('remaining',[]))!=set(remaining) or len(u.get('remaining',[]))!=len(remaining):change(u,'remaining',remaining,'/update/remaining','plan_ids_minus_observed_completed_goals')
    calls=obj['tool_calls'];execute=u.get('execute',[])
    valid_execute=len(execute)==len(calls) and len(set(execute))==len(calls)
    if valid_execute:
        valid_execute=all(rid in remaining and byid[rid]['tool']==c['name'] and set(byid[rid]['after'])<=known_done for rid,c in zip(execute,calls))
    if not valid_execute:
        choices=[[rid for rid in remaining if byid[rid]['tool']==c['name'] and set(byid[rid]['after'])<=known_done] for c in calls]
        if all(len(x)==1 for x in choices) and len({x[0] for x in choices})==len(calls):
            change(u,'execute',[x[0] for x in choices],'/update/execute','unique_ready_goal_tool_binding')
    expected_bytool=defaultdict(list)
    for n in expected_nodes:expected_bytool[n['name']].append(n)
    public_user='\n'.join(m.get('content','') for m in history if m['role']=='user')
    quoted=[]
    for pattern in [r'‘([^’]+)’',r'"([^"]+)"',r"'([^']+)'",r'「([^」]+)」']:
        quoted.extend(re.findall(pattern,public_user))
    for i,c in enumerate(calls):
        # Only a verbatim, unambiguous public per-tool limit statement may be
        # copied. Never recover a missing numeric condition from the gold trace.
        limit_patterns={'search_company':r'회사 검색은 (\d+)개',
                        'search_company_patents':r'특허 목록은 (\d+)건',
                        'search_papers':r'논문 검색은 (\d+)편',
                        'search_portal_news':r'뉴스 목록은 (\d+)건'}
        if c['name'] in limit_patterns:
            matches_public=re.findall(limit_patterns[c['name']],public_user)
            if not matches_public and c['name']=='search_company_patents':
                literal=re.search(r'앞서 회사 조회로 확인한 기업의 종목코드(?:의 특허 표본에서|에 해당하는 특허 샘플 중).{0,180}?(?:상위|최대)\s*(\d+)건',public_user)
                if literal:matches_public=[literal.group(1)]
            if len(set(matches_public))==1:
                change(c['arguments'],'limit',int(matches_public[0]),f'/tool_calls/{i}/arguments/limit','copy_explicit_public_per_tool_limit')
        matches=expected_bytool[c['name']]
        if len(matches)>1 and i<len(u.get('execute',[])):
            goal=byid.get(u['execute'][i],{}).get('goal','')
            ordinal=1 if re.search(r'두\s*번째|둘째|2\s*(?:번째|번)',goal) else 0 if re.search(r'첫\s*(?:번째|째)?|1\s*(?:번째|번)',goal) else None
            if ordinal is not None:
                matches=[n for n in matches if any(isinstance(v,dict) and '$ref' in v and f'/rows/{ordinal}/' in v['$ref']['pointer'] for v in n['arguments_spec'].values())]
        if len(matches)!=1:continue
        n=matches[0]
        for arg,spec in n['arguments_spec'].items():
            if not(isinstance(spec,dict) and '$ref' in spec):
                if arg in ('query','company_name') and isinstance(spec,str):
                    literals=[q for q in quoted if q==spec]
                    if literals:change(c['arguments'],arg,literals[0],f'/tool_calls/{i}/arguments/{arg}','copy_exact_quoted_user_input')
                    elif arg=='company_name' and spec:
                        found=re.search(r'(?<![A-Za-z0-9가-힣])'+re.escape(spec)+r'(?=$|[\s의에을를은는와과로,.;·])',public_user)
                        if found:change(c['arguments'],arg,found.group(0),f'/tool_calls/{i}/arguments/{arg}','copy_public_company_literal_excluding_korean_particle')
                    elif arg=='query' and len(spec)>=12:
                        found=re.search(re.escape(spec),public_user)
                        if found:change(c['arguments'],arg,found.group(0),f'/tool_calls/{i}/arguments/{arg}','copy_exact_long_query_from_user_input')
                continue
            ref=spec['$ref']
            if ref['call_id'] not in source_observed:continue
            # Crucially resolve only from a provider already returned in this
            # exact public prefix, never from nodes[*].output or gold arguments.
            provider=source_observed[ref['call_id']]
            value=deepcopy(pointer(provider['output'],ref['pointer']))
            change(c['arguments'],arg,value,f'/tool_calls/{i}/arguments/{arg}','copy_previously_observed_reference:'+provider['public_call_id']+':'+ref['pointer'])
    evidence=u.get('evidence',[])
    for i,e in enumerate(evidence):
        if e.get('call_id') not in observed:continue
        out=observed[e['call_id']];path=e.get('pointer','')
        if path.startswith('/output/'):
            try:pointer(out,path[len('/output'):])
            except Exception:pass
            else:change(e,'pointer',path[len('/output'):],f'/update/evidence/{i}/pointer','remove_verified_output_wrapper_prefix')
        provider=next((v for v in source_observed.values() if v['public_call_id']==e.get('call_id')),None)
        if provider and provider['tool']=='search_company' and re.match(r'^/rows/\d+(?:/|$)',e.get('pointer','')):
            name=provider['arguments'].get('company_name');exact=[j for j,r in enumerate(out.get('rows',[])) if r.get('company_name')==name]
            if len(exact)==1:
                corrected=re.sub(r'^/rows/\d+',f'/rows/{exact[0]}',e['pointer'])
                try:pointer(out,corrected)
                except Exception:pass
                else:change(e,'pointer',corrected,f'/update/evidence/{i}/pointer','unique_observed_company_name_exact_match')
    # Evidence updates may be incremental: keep prior verified references in
    # history rather than require every old pointer to be repeated each turn.
    prior=[]
    for m in history:
        if m['role']=='assistant':
            try:prior+=json.loads(m.get('content') or '').get('update',{}).get('evidence',[])
            except (ValueError,AttributeError):pass
    covered={e.get('requirement') for e in evidence+prior if e.get('call_id') in executed.get(e.get('requirement'),[]) and e.get('call_id') in observed}
    for rid in done:
        if rid in covered:continue
        owners=executed.get(rid,[])
        if len(owners)==1 and owners[0] in observed:
            e={'requirement':rid,'call_id':owners[0],'pointer':''}
            evidence.append(e);repairs.append({'path':'/update/evidence/-','before':None,'after':e,'rule':'returned_goal_call_whole_output_reference'})
    u['evidence']=evidence
    return obj,repairs
