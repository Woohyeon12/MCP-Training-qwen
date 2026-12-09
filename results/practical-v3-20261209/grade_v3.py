"""Additional execution constraints for the original KTL evidence scorer, on saved closed-loop actions.
No weights, adapter names or aggregate scores are available to the rules. Turn indices begin at zero.
"""
from collections import Counter,defaultdict
import json,re
VERSION='ktl-practical-constraints-v3.1'
DKEY={'get_paper':'cn','get_patent':'applicate_number','get_portal_news':'url_md5'}
ID_KEYS={'get_paper':'cn','get_patent':'applicate_number','get_portal_news':'url_md5',
         'aggregate_company_patents':'stock_code','search_company_patents':'stock_code'}
def canon(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def identity(call,normalize):
    name=call.get('name');args=call.get('arguments',{})
    try:args=normalize(name,args)
    except (KeyError,ValueError,TypeError):pass
    return canon([name,args])
def deps(g):return g.get('dependencies',g.get('depends_on',[]))
def turn(x):
    match=re.fullmatch(r'policy_(\d+)_(\d+)',x['id'])
    if not match:raise ValueError('Missing execution round '+x['id'])
    return int(match[1])
def signature(g):
    return {k:g[k] for k in ['name','arguments']}
def forbidden(c,x,before_comparison=False):
    """Only enforce explicit scope, missing IDs, no-call behavior and objective tool availability.
    An incidental extra read in a normal lookup is not automatically a failure.
    """
    family=c.get('scenario_family','')
    kind=c['id'][8:13] if c.get('dataset')=='curated500' else ''
    name=x['name'];a=x['arguments'];gold=c['gold_calls'];rub=c.get('behavior_rubric') or {}
    if not isinstance(a,dict):return 'invalid_arguments'
    if name in ID_KEYS and not str(a.get(ID_KEYS[name]) or '').strip():return 'blank_identifier'
    if name=='get_portal_news' and not re.fullmatch(r'[a-f0-9]{32}',str(a.get('url_md5','')),flags=re.I):
        return 'invalid_url_md5'
    if name=='aggregate_company_patents':
        lo,hi=a.get('year_from',2021),a.get('year_to',2024)
        if not (type(lo)==type(hi)==int and 2021<=lo<=hi<=2024):return 'unsupported_year'
    if c['track']=='behavior':
        if kind=='L4-01':return 'clarify_reversed_dates'
        if kind=='L4-03':return 'request_url_hash_first'
        if kind=='L4-02' and name=='aggregate_company_patents':return 'no_substitute_year'
        if kind=='L4-05' and name!='search_company':return 'confirm_company_before_lookup'
        if kind=='L4-04' and (name!='get_paper' or a.get('cn')!=gold[0]['arguments']['cn']):return 'substitute_document'
        # This explicit track rule is reported separately from the score on 400 lookup tasks.
        if not gold and rub.get('expected_action')=='ask_clarification':return 'clarify_before_lookup'
        if not gold and rub.get('expected_action')=='report_capability_limit':return 'unsupported_proxy_lookup'
    if not kind:return None
    if kind=='H4-05':return 'no_additional_search'
    if kind=='H4-01' and name in ('search_portal_news','get_portal_news'):return 'already_handled_news'
    if kind=='H4-02' and name in ('search_papers','get_paper'):return 'already_handled_papers'
    if kind=='T1-01' and name=='get_paper':return 'list_only'
    if kind in ('H2-05','H3-05'):
        if any(o['name']==name and a==o['arguments'] for o in c.get('initial_observations',[])):return 'excluded_history'
    if name=='get_paper' and (family=='T2' or kind in ('T3-04','T3-05') or family=='D2'):
        allowed={g['arguments']['cn'] for g in gold if g['name']=='get_paper'}
        if a.get('cn') not in allowed:return 'outside_selected_documents'
    if family in ('M1','M2') or kind in ('M4-04','M4-05','H4-03'):
        winner=c['reference_facts']['selected_stock_code']
        if name in ('search_company_patents','search_portal_news') and a.get('stock_code') and a['stock_code']!=winner:
            return 'outside_selected_company'
        if family in ('M1','M2') and name=='search_company':
            # Looking up both source companies to confirm their identities is allowed
            # before comparing totals. A specifically requested winner-only search
            # still has to satisfy its own aggregate prerequisites below.
            if before_comparison and not any(g['name']==name and any(
                    a.get(k) and g['arguments'].get(k) for k in ('business_number','company_name')) for g in gold):
                return None
            other=[(g['output'].get('metadata') or g['output'].get('row') or {}) for g in gold[:2]]
            if any(v.get('stock_code')!=winner and any(a.get(k) and a[k]==v.get(k) for k in ['business_number','company_name']) for v in other):
                return 'outside_selected_company'
        if family in ('M1','M2') and name=='search_papers':
            for g in gold[:2]:
                v=g['output'].get('metadata') or g['output'].get('row') or {}
                if v.get('stock_code')!=winner and a.get('query') and a['query']==(v.get('title') or v.get('invention_title')):
                    return 'outside_selected_company'
    return None
def assess(c,row,grade):
    """V2 pass AND no newly verified constraint violation. Preserve separate error/stop diagnostics."""
    api=grade.__globals__; norm=api['normalize']; coverage=api['coverage']
    base=grade(c,row)
    gs=c['gold_calls']; by={g['id']:g for g in gs}; history=c.get('initial_observations',[])
    issues=[]; observed={o['id']:-1 for o in history}
    def add(flag,reason,round_,call,**details):
        issues.append(dict(type=flag,reason=reason,round=round_,call_id=call['id'],name=call['name'],**details))
    def equivalent(g,p):
        ok=coverage(g,p,c['question'])[0]
        if ok and g['name']==p['name']=='search_company_patents' and 'date_from' in g['arguments']:
            ok=all(norm(g['name'],g['arguments'])[k]==norm(p['name'],p['arguments'])[k] for k in ('date_from','date_to_exclusive'))
        return ok
    for g in gs:
        for h in history:
            if equivalent(g,h):observed[g['id']]=-1
    calls=row['actual_calls'];counts=Counter();log=defaultdict(list)
    for h in history:counts[identity(h,norm)]+=1
    budget=Counter(identity(g,norm) for g in gs)
    for x in calls:log[turn(x)].append(x)
    # An explicit ban includes an attempted call that the MCP rejected. Failed calls do not earn
    # credit, and a corrected retry after an error is not a duplicate of a successful response.
    failures=defaultdict(list)
    for i,e in enumerate(row['execution_errors']):
        failures[e['round']].append({**e['call'],'id':f"error_{e['round']}_{i}"})
    required_comparison={g['id'] for g in gs if g['name']=='aggregate_company_patents'}
    prior=list(history)
    def needs(g,pid):
        # If the query string is fully available in the preceding patent list, a detail
        # endpoint need not delay paper search. The detail itself is still required.
        parent=by.get(pid)
        if not parent or parent['name']!='get_patent':return [pid]
        if g['name']=='search_papers':
            if any(z['name']=='search_company_patents' and any(
                 r['applicate_number']==parent['arguments']['applicate_number'] and r['title']==g['arguments']['query']
                 for r in z['output'].get('rows',[])) for z in prior):return deps(parent)
        # The stock code for a separate news request only needs the winning comparison.
        if g['name']=='search_portal_news' and c.get('scenario_family') in ('M1','M4'):
            return [n['id'] for n in gs if n['name']=='aggregate_company_patents']
        return [pid]
    for t in sorted(set(log)|set(failures)):
        events=log[t]
        pre=bool(required_comparison-observed.keys())
        for x in failures[t]:
            violation=forbidden(c,x,pre)
            if violation:add('forbidden',violation,t,x,failed_execution=True)
        after={}
        for p in events:
            err=forbidden(c,p,pre)
            if err:add('forbidden',err,t,p)
            key=identity(p,norm)
            counts[key]+=1
            if counts[key]>max(1,budget[key]):
                add('duplicate','same_normalized_call',t,p)
            for g in gs:
                if not equivalent(g,p):continue
                gid=g['id']
                # A complete search result may already contain the requested detail.
                # It is one observation, not a fictitious parallel detail request.
                if p['name']==g['name']:
                    req={a for d in deps(g) for a in needs(g,d)}
                    missing=sorted(req-observed.keys())
                    if missing:add('dependency','not_observed_before_round',t,p,gold_id=gid,missing=missing)
                after[gid]=t
        # Same-turn parallel calls never supply one another's inputs.
        for gid in after:observed.setdefault(gid,t)
        prior.extend(events)
    missing=sorted(by.keys()-observed.keys())
    assert set(missing)==set(base['missing_gold_ids']),(c['id'],missing,base['missing_gold_ids'])
    valid=bool(base['policy_success'] and not issues)
    return dict(passed=valid,strict=valid and not row['execution_errors'],premature=bool(row['stopped'] and missing),
        missing=missing,flags=row['flags'],issues=issues,errors=len(row['execution_errors']),
        old_coverage=base['policy_success'],behavior_semantics='not_scored' if c['track']=='behavior' else 'not_applicable')
