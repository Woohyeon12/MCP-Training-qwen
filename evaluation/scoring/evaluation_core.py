"""Frozen, model-independent evidence coverage and observed-ID checks."""
import copy,json,re
from benchmark_common import normalize,parse,parse_strict,collect_ids,canonical,sha,SCHEMAS

legacy_parse=parse
def parse(raw):
    """Recognize complete native call JSON, including unambiguous parameters alias."""
    def aliases(value):
        if isinstance(value,list):return [aliases(x) for x in value]
        if not isinstance(value,dict):return value
        value={k:aliases(v) for k,v in value.items()}
        if 'name' not in value:
            for field in ('tool','tool_name','function'):
                if isinstance(value.get(field),str):
                    value['name']=value.pop(field);break
        if isinstance(value.get('name'),str) and 'parameters' in value and 'arguments' not in value:
            value['arguments']=value.pop('parameters')
        if isinstance(value.get('name'),str) and 'args' in value and 'arguments' not in value:
            value['arguments']=value.pop('args')
        return value
    decoder=json.JSONDecoder();pos=0;pieces=[]
    while pos<len(raw):
        starts=[i for i in (raw.find('{',pos),raw.find('[',pos)) if i>=0]
        if not starts:pieces.append(raw[pos:]);break
        start=min(starts)
        try:value,end=decoder.raw_decode(raw[start:])
        except ValueError:pieces.append(raw[pos:start+1]);pos=start+1;continue
        pieces.append(raw[pos:start]);pieces.append(json.dumps(aliases(value),ensure_ascii=False));pos=start+end
    raw=''.join(pieces)
    prior,error=legacy_parse(raw)
    if prior or '<tool_call' in raw or '<function=' in raw:return prior,error
    decoder=json.JSONDecoder();pos=0;found=[]
    while pos<len(raw):
        starts=[i for i in (raw.find('{',pos),raw.find('[',pos)) if i>=0]
        if not starts:break
        start=min(starts)
        try:value,end=decoder.raw_decode(raw[start:]);pos=start+end
        except ValueError:pos=start+1;continue
        items=value if isinstance(value,list) else [value]
        for item in items:
            if not isinstance(item,dict):continue
            fn=item.get('function',item)
            if not isinstance(fn,dict) or 'name' not in fn or 'arguments' not in fn:continue
            try:
                args=fn['arguments']
                if isinstance(args,str):args=json.loads(args)
                normalize(fn['name'],args)
                found.append({'name':fn['name'],'arguments':args})
            except Exception as e:return None,'embedded tool-call schema error: '+str(e)
    if found:return found,None
    if '"name"' in raw and '"arguments"' in raw and prior==[]:
        return None,'incomplete embedded native tool-call JSON'
    return prior,error

ID_KEYS=('stock_code','applicate_number','cn','url_md5')

def observed_initial(case):
    known={k:set() for k in ID_KEYS}
    user_text='\n'.join(m.get('content','') for m in case['messages'] if m['role']=='user')
    for k,values in case.get('known_identifiers',{}).items():
        if k in ID_KEYS:
            for v in values:
                assert str(v) in json.dumps(case['messages'],ensure_ascii=False)
                known[k].add(str(v))
    for m in case['messages']:
        if m['role']=='tool':
            collect_ids(json.loads(m['content']),known)
        elif m['role']=='assistant':
            for call in m.get('tool_calls',[]):
                args=call.get('function',call).get('arguments',{})
                if isinstance(args,str):args=json.loads(args)
                collect_ids(args,known)
    # Gold IDs may be used ONLY to recognize literals already supplied by the user;
    # neither the ID list nor any private metadata is passed to inference.
    for call in case['gold_calls']:
        for k,v in call['arguments'].items():
            if k in ID_KEYS and re.search(r'(?<![A-Za-z0-9])'+re.escape(str(v))+r'(?![A-Za-z0-9])',user_text):
                known[k].add(str(v))
    return known,user_text

def id_violations(pred,known,user_text):
    errors=[]
    for p in pred:
        for k,v in p['arguments'].items():
            if k in ID_KEYS and v not in known.get(k,set()):
                errors.append('unobserved_identifier:'+k+':'+str(v))
    return errors

def without_scope_partition(output):
    out=copy.deepcopy(output)
    out.get('_scope',{}).pop('benchmark_split',None)
    return out

def coverage(g,p,question=''):
    """Core filters must match; pagination and complete-text endpoint equivalence are free."""
    if g['name']==p['name']:
        name=g['name'];ga=normalize(name,g['arguments']);pa=normalize(name,p['arguments'])
        limit=ga.pop('limit',None);pa.pop('limit',None)
        if ga==pa:
            if limit is None:return True,'normalized_arguments'
            key={'search_company':'stock_code','search_company_patents':'applicate_number',
                 'search_papers':'cn','search_portal_news':'url_md5'}[name]
            target=[r[key] for r in g['output'].get('rows',[])]
            actual=[r[key] for r in p['output'].get('rows',[])]
            if all(x in actual for x in target):return True,'filters_and_required_returned_documents'
        # Preserve the previous protocol's explicit exception only for an unspecified
        # latest-patent lower date. Explicitly supplied dates are never relaxed.
        if name=='search_company_patents' and 'date_from' not in g['arguments']:
            ga.pop('date_from',None);pa.pop('date_from',None)
            target=[r['applicate_number'] for r in g['output'].get('rows',[])]
            actual=[r['applicate_number'] for r in p['output'].get('rows',[])]
            if ga==pa and target and actual[:len(target)]==target:
                return True,'unspecified_start_date_same_latest_documents'
    pairs=[('get_paper','search_papers','cn','abstract','_abstract_truncated_in_search'),
           ('get_portal_news','search_portal_news','url_md5','content','_content_truncated_in_search')]
    for detail,search,key,text,trunc in pairs:
        if g['name']!=detail or p['name']!=search:continue
        target=g['output'].get('row',{})
        for row in p['output'].get('rows',[]):
            if row.get(key)!=g['arguments'][key] or not row.get(text) or row.get(trunc):continue
            if row.get(text)!=target.get(text):continue
            # Required missing metadata cannot be inferred from a search snippet.
            extra=[]
            if detail=='get_paper':
                if re.search(r'DOI|doi',question):extra.append('doi')
                if re.search(r'소속|기관 정보|affiliation',question):extra.append('affiliation')
            if all(k in row and row[k]==target.get(k) for k in extra):
                return True,'same_document_complete_captured_text_already_available'
    return False,None

def grade_policy(case,result):
    available=case.get('initial_observations',[])+result['actual_calls']
    audit=[];covered=set()
    for g in case['gold_calls']:
        for p in available:
            ok,why=coverage(g,p,case['question'])
            if ok:
                covered.add(g['id']);audit.append({'gold_id':g['id'],'actual_id':p['id'],'reason':why});break
    missing=sorted({g['id'] for g in case['gold_calls']}-covered)
    extra=[p['id'] for p in result['actual_calls'] if not any(
        coverage(g,p,case['question'])[0] for g in case['gold_calls']+case.get('initial_observations',[]))]
    return {'policy_success':bool(result['stopped'] and not result['flags'] and not missing),
        'required_calls':len(case['gold_calls']),'covered_calls':len(covered),
        'missing_gold_ids':missing,'equivalence_audit':audit,
        'retrieval_coverage':len(covered)/len(case['gold_calls']) if case['gold_calls'] else 1.0,
        'off_reference_call_ids':extra,
        'condition_review_pending':bool(extra and result['stopped'] and not result['flags'] and not missing)}
