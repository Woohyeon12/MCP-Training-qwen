"""Validate observable trajectories and supervise only explicitly correct turns."""
from pathlib import Path
from collections import Counter
from copy import deepcopy
import hashlib,json,sys
import numpy as np
from transformers import AutoTokenizer
from protocol import canonical,sha,prepare,prompt_text,pointer,call_key
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'mcp-tool-policy-study-20261103/release_v1'))
import replay_server as backend
backend.SPLIT='train';backend.data.cache_clear()

P=Path(__file__).resolve().parent;W=P.parent;A=W/'mcp-trajectory-qlora-20261110';D=P/'data'
read=lambda p:json.loads(p.read_text())
fsha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
compact=lambda x:json.dumps(x,ensure_ascii=False,separators=(',',':'))
IDS=['stock_code','business_number','applicate_number','cn','url_md5']
REPLAY_CACHE={}

def clean(value):
    value=deepcopy(value)
    if isinstance(value,dict):value.get('_scope',{}).pop('benchmark_split',None)
    return value

def actual_replay(call):
    key=(backend.SPLIT,call_key(call))
    if key not in REPLAY_CACHE:REPLAY_CACHE[key]=sha(clean(backend.TOOLS[call['name']](**call['arguments'])))
    return REPLAY_CACHE[key]

def graph_binding(plan,nodes,candidates,cid):
    source={n['id']:n for n in nodes}
    assert len(plan)==len(source),(cid,'Plan requirement inventory mismatch')
    def ancestors(by,key,field):
        out=set(by[key][field])
        for parent in list(out):out|=ancestors(by,parent,field)
        return out
    pa={rid:ancestors(plan,rid,'after') for rid in plan};sa={nid:ancestors(source,nid,'depends_on') for nid in source}
    assert set(candidates)==set(plan),(cid,'A plan goal has no actual returned source',set(plan)-set(candidates))
    ids=sorted(plan,key=lambda r:len(candidates[r]));mapping={};used=set()
    def search(i):
        if i==len(ids):return True
        rid=ids[i]
        for nid in sorted(candidates[rid]-used):
            if source[nid]['name']!=plan[rid]['tool']:continue
            if any((other in pa[rid])!=(target in sa[nid]) or (rid in pa[other])!=(nid in sa[target]) for other,target in mapping.items()):continue
            mapping[rid]=nid;used.add(nid)
            if search(i+1):return True
            used.remove(nid);mapping.pop(rid)
        return False
    assert search(0),(cid,'Actual per-goal sources do not match the planned dependency graph',candidates)
    return mapping

def gather(value,known):
    if isinstance(value,dict):
        for key,x in value.items():
            if key in known and isinstance(x,str):known[key].add(x)
            gather(x,known)
    elif isinstance(value,list):
        for x in value:gather(x,known)

def validate(ep,src):
    messages=deepcopy(ep['messages']);masked=set(ep.get('masked_assistant_indices',[]));mode=src.get('mode','validation_original')
    metadata_removed=[]
    for i,m in enumerate(messages):
        if m['role']=='tool':
            value=json.loads(m['content']);changed=False
            for r in value['results']:
                if 'benchmark_split' in r['output'].get('_scope',{}):r['output']=clean(r['output']);changed=True
            if changed:
                assert mode!='preserved','Preserved original unexpectedly contains private split metadata'
                m['content']=canonical(value);metadata_removed.append(i)
    if mode in ['complex_branch','completion_focus','recovery']:assert ep['source_sha256']==sha(src)
    if mode=='complex_branch':assert next(m['content'] for m in messages if m['role']=='user')==read(P/'question_reviews'/(ep['id']+'.json'))['question']
    if mode=='preserved':assert messages==read(A/'episodes/train'/(ep['id']+'.json'))['messages'],'Preserved normal conversation changed'
    if mode=='recovery':assert len(masked)==1 and ep['recovery']['masked_error_message_index'] in masked
    else:assert not masked
    nodes=src['trace']['calls'];oracle={call_key(n):n for n in nodes if not n.get('optional_skip')};needed=set(oracle);covered=set();observed={};correct={};by_source={};candidates={};resolved_absences=set();known={k:set() for k in IDS};plan=None;pending=None;roles=[];assistant_indices=[];last=None;normalizations=[]
    question='\n'.join(m.get('content','') for m in messages if m['role']=='user')
    for mi,m in enumerate(messages):
        if m['role']=='assistant':
            obj=json.loads(m['content']);assistant_indices.append(mi)
            assert set(obj) in ({'plan','update','tool_calls'},{'update','tool_calls'}),('Unexpected output fields',ep['id'],mi)
            ordered=({'plan':obj['plan']} if 'plan' in obj else {})|{'update':obj['update'],'tool_calls':obj['tool_calls']}
            text=compact(ordered)
            if text!=m['content'] and mode!='preserved':normalizations.append(mi);m['content']=text
            if 'plan' in obj:
                assert plan is None;plan={p['id']:p for p in obj['plan']};assert len(plan)==len(obj['plan'])
            assert plan is not None
            if mi not in masked:
                u=obj['update'];assert set(u)=={'done','remaining','execute','evidence'}
                done=set(u['done']);remaining=set(u['remaining']);assert done|remaining==set(plan) and not done&remaining
                # An optional detail is resolved only after an actually empty candidate list.
                for n in nodes:
                    if n.get('optional_skip') and n['id'] not in resolved_absences and n['absence_parent'] in by_source:
                        cid=by_source[n['absence_parent']];assert observed[cid]['rows']==[]
                        ready=[rid for rid,p in plan.items() if p['tool']==n['name'] and not correct.get(rid)]
                        assert len(ready)==1,(ep['id'],'Ambiguous conditional-absence plan binding')
                        rid=ready[0];correct.setdefault(rid,set()).add(cid);candidates[rid]={n['id']};resolved_absences.add(n['id'])
                assert done<=set(correct),('Premature done',ep['id'],mi,done-set(correct))
                assert len(u['execute'])==len(obj['tool_calls'])
                for rid,c in zip(u['execute'],obj['tool_calls']):
                    assert rid in remaining and plan[rid]['tool']==c['name']
                    assert set(plan[rid]['after'])<=done,('Unreturned dependency',ep['id'],mi,rid)
                    assert call_key(c) in needed,('Wrong positive call',ep['id'],mi,c)
                    for key in IDS:
                        value=c['arguments'].get(key)
                        if value:assert value in known[key] or value in question,('Unobserved argument',ep['id'],mi,key,value)
                for e in u['evidence']:
                    assert e['call_id'] in observed;pointer(observed[e['call_id']],e['pointer'])
                if not obj['tool_calls']:assert not remaining and needed<=covered,('Premature terminal label',ep['id'],mi,needed-covered)
            pending=obj;pending_is_masked=mi in masked;last=obj;roles.append((mi,mi not in masked))
        elif m['role']=='tool':
            assert pending is not None
            results=json.loads(m['content'])['results'];assert len(results)==len(pending['tool_calls'])
            for rid,result,call in zip(pending['update']['execute'],results,pending['tool_calls']):
                assert result['tool']==call['name'] and call_key({'name':result['tool'],'arguments':result['arguments']})==call_key(call)
                cid=result['call_id'];assert cid not in observed;observed[cid]=result['output'];gather(result['output'],known)
                key=call_key(call)
                assert actual_replay(call)==sha(result['output']),('Actual frozen MCP replay changed',ep['id'],cid)
                if key in oracle:
                    assert sha(result['output'])==sha(clean(oracle[key]['output'])),('Replay output changed',ep['id'],cid)
                    covered.add(key);correct.setdefault(rid,set()).add(cid);by_source[oracle[key]['id']]=cid
                    options={n['id'] for n in nodes if not n.get('optional_skip') and call_key(n)==key}
                    candidates[rid]=candidates.get(rid,options)&options
                else:
                    assert pending_is_masked,('Unexpected non-reference positive tool result',ep['id'],cid)
                    actual=deepcopy(backend.TOOLS[call['name']](**call['arguments']))
                    if isinstance(actual,dict):actual.get('_scope',{}).pop('benchmark_split',None)
                    assert sha(actual)==sha(result['output']),('Injected wrong-call result must also be an actual frozen lookup',ep['id'],cid)
            pending=None
    assert last is not None and not last['tool_calls'] and not last['update']['remaining'] and needed<=covered
    mapping=graph_binding(plan,nodes,candidates,ep['id'])
    assert masked<set(assistant_indices)
    assert messages[0]['content']==prepare(messages[1:],src['input']['tools'])[0]['content'],'Execution prompt changed'
    return messages,[i for i,train in roles if train],masked,normalizations,known,metadata_removed,mapping

def main():
    tok=AutoTokenizer.from_pretrained(W/'models/Qwen3.5-35B-A3B',local_files_only=True)
    report={'max_length':32768,'unit':'one complete episode; correct assistant turns only','prompt_and_tool_results_masked':True,'wrong_assistant_turns_masked':True,'truncated':0,'dropped':0,'test_used_in_training':False,'splits':{}}
    audits=[];identities={};all_indices={};preserved=masked_count=0
    for split,n in [('train',1000),('val',100)]:
        backend.SPLIT=split;backend.data.cache_clear()
        rows=[json.loads(l) for l in (P/'source'/(split+'.jsonl')).read_text().split('\n') if l.strip()];assert len(rows)==n
        assert len({r['input']['id'] for r in rows})==n
        entries=[];offset=0;supervised=call_tokens=turns=0;identities[split]={k:set() for k in IDS};modes=Counter();graphs=Counter();counts=Counter();batch_counts=Counter();portable=[]
        with (D/(split+'.i32')).open('wb') as file:
            for src in rows:
                cid=src['input']['id'];ep=read(P/'episodes'/split/(cid+'.json'));assert ep['id']==cid
                messages,train_indices,masked,normalized,known,metadata_removed,mapping=validate(ep,src)
                if split=='train' and src['mode']=='preserved':preserved+=1
                text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=False,enable_thinking=False)
                ranges=[];bad_ranges=[];call_ranges=[]
                for i,m in enumerate(messages):
                    if m['role']!='assistant':continue
                    prefix=prompt_text(tok,messages[:i]);complete=tok.apply_chat_template(messages[:i+1],tokenize=False,add_generation_prompt=False,enable_thinking=False)
                    assert complete.startswith(prefix) and text.startswith(complete)
                    bounds=(len(prefix),len(complete))
                    if i in train_indices:
                        ranges.append(bounds);start=m['content'].rfind('"tool_calls"');assert start>=0
                        call_ranges.append((len(prefix)+start,len(prefix)+len(m['content'])))
                        batch_counts[len(json.loads(m['content'])['tool_calls'])]+=1
                    else:assert i in masked;bad_ranges.append(bounds)
                enc=tok(text,add_special_tokens=False,return_offsets_mapping=True);ids=enc['input_ids'];assert len(ids)<=32768,('Full episode over context; no clipping',cid,len(ids))
                def spans_for(rs):
                    result=[]
                    for a,b in rs:
                        ix=[j for j,(x,y) in enumerate(enc['offset_mapping']) if y>a and x<b];assert ix
                        result.append([min(ix),max(ix)+1])
                    return result
                spans=spans_for(ranges);bad_spans=spans_for(bad_ranges)
                labels=np.full(len(ids),-100,dtype=np.int32)
                for a,b in spans:labels[a:b]=ids[a:b];assert tok.eos_token_id in ids[a:b]
                for a,b in bad_spans:assert np.all(labels[a:b]==-100),'Wrong assistant tokens were supervised'
                ct=sum(any(y>a and x<b for a,b in call_ranges) for x,y in enc['offset_mapping'])
                for i in train_indices:
                    target_tokens=len(tok(messages[i]['content'],add_special_tokens=False)['input_ids']);assert target_tokens<=3072,('Positive target exceeds unchanged inference cap',cid,i,target_tokens)
                np.asarray(ids,dtype='<i4').tofile(file)
                count=sum(b-a for a,b in spans);mode=src.get('mode','validation_original');modes[mode]+=1;graphs[ep['graph_family']]+=1;counts[ep['source_count']]+=1
                entries.append({'id':cid,'offset':offset,'length':len(ids),'label_spans':spans,'masked_token_spans':bad_spans,'masked_assistant_indices':sorted(masked),'supervised_message_indices':train_indices,'completion_tokens':count,'assistant_turns':len(spans),'all_assistant_turns':sum(m['role']=='assistant' for m in messages),'tool_call_tokens':ct,'graph_family':ep['graph_family'],'source_count':ep['source_count'],'mode':mode})
                portable.append({'id':cid,'messages':messages,'supervised_message_indices':train_indices,'masked_assistant_indices':sorted(masked),'mode':mode})
                audits.append({'id':cid,'split':split,'mode':mode,'passed':True,'masked_error_turns':len(masked),'field_order_normalized_indices':normalized,'private_split_metadata_removed_tool_indices':metadata_removed,'actual_requirement_source_mapping':mapping,'tokens':len(ids),'supervised_turns':len(spans)})
                for key,values in known.items():identities[split][key]|=values
                offset+=len(ids);supervised+=count;call_tokens+=ct;turns+=len(spans);masked_count+=len(masked)
        (D/(split+'.index.json')).write_text(json.dumps(entries,ensure_ascii=False))
        (P/'delivery'/(split+'.messages.jsonl')).write_text(''.join(compact(r)+'\n' for r in portable))
        lengths=sorted(e['length'] for e in entries)
        report['splits'][split]={'n':n,'source_sha256':fsha(P/'source'/(split+'.jsonl')),'tokens_sha256':fsha(D/(split+'.i32')),'index_sha256':fsha(D/(split+'.index.json')),'tokens':offset,'completion_tokens':supervised,'tool_call_tokens':call_tokens,'tool_call_fraction':call_tokens/supervised,'assistant_turns':turns,'max_tokens':max(lengths),'p95':lengths[int(.95*(len(lengths)-1))],'graph_family':dict(graphs),'source_count':dict(counts),'modes':dict(modes),'calls_per_batch':dict(batch_counts)}
        all_indices[split]=entries
    test_ids={k:set() for k in IDS}
    for line in (A/'evaluation/cases.private.jsonl').read_text().split('\n'):
        if line.strip():gather(json.loads(line),test_ids)
    report['train_val_id_overlaps']={k:len(identities['train'][k]&identities['val'][k]) for k in IDS}
    report['train_test_id_overlaps']={k:len(identities['train'][k]&test_ids[k]) for k in IDS}
    assert not any(report['train_val_id_overlaps'].values()) and not any(report['train_test_id_overlaps'].values())
    assert preserved==600 and masked_count==100,(preserved,masked_count)
    report['preserved_normal_conversations']=preserved;report['masked_wrong_assistant_turns']=masked_count
    report['independent_actual_query_replays']=len(REPLAY_CACHE);report['per_goal_actual_dependency_binding_checked']=True
    (D/'READY.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (P/'DATA_AUDIT.json').write_text(json.dumps({'passed':True,'train_n':1000,'validation_n':100,'all_output_fields_and_system_prompt_preserved':True,'wrong_turns_all_excluded_from_loss':True,'all_positive_calls_have_observed_ids':True,'all_terminal_labels_cover_actual_required_calls':True,'rows':audits},ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='splits'}));print(json.dumps(report['splits'],ensure_ascii=False))
if __name__=='__main__':main()
