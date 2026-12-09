"""Construct paired observable failure/recovery trajectories without teaching the error."""
from pathlib import Path
from copy import deepcopy
from collections import Counter
from datetime import datetime,timedelta,timezone
import hashlib,json,re,sys
P=Path(__file__).resolve().parent;W=P.parent;A=W/'mcp-trajectory-qlora-20261110';C=W/'mcp-trajectory-recovery2k-20261111'
sys.path.insert(0,str(A))
from protocol import pointer,call_key,validate_note,protocol_sha
sys.path.insert(0,str(W/'mcp-tool-policy-study-20261103/release_v1'))
import replay_server as backend
backend.SPLIT='train';backend.data.cache_clear()
from jsonschema import validate
def read(p):return json.loads(p.read_text())
def compact(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def sha(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def fsha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def status(stage,**kw):
 f=C/'build_status.json';t=f.with_suffix('.tmp');t.write_text(json.dumps({'stage':stage,'utc':datetime.now(timezone.utc).isoformat(),**kw},ensure_ascii=False,indent=2));t.replace(f)
cache={}
def execute(call):
 key=call_key(call)
 if key not in cache:
  value=deepcopy(backend.TOOLS[call['name']](**call['arguments']))
  if isinstance(value,dict):value.get('_scope',{}).pop('benchmark_split',None)
  cache[key]=value
 return deepcopy(cache[key])
def collect_ids(v,known):
 if isinstance(v,dict):
  for k,x in v.items():
   if k in known and isinstance(x,str):known[k].add(x)
   collect_ids(x,known)
 elif isinstance(v,list):
  for x in v:collect_ids(x,known)
def change_ids(value,mapping):
 if isinstance(value,dict):return {k:(mapping.get(v,v) if k in ('call_id','tool_call_id') and isinstance(v,str) else change_ids(v,mapping)) for k,v in value.items()}
 if isinstance(value,list):return [change_ids(v,mapping) for v in value]
 return value
def tool_message(round_id,calls,outputs):
 return {'role':'tool','tool_call_id':'t'+str(round_id),'content':compact({'results':[{'call_id':f't{round_id}_{i}','tool':call['name'],'arguments':deepcopy(call['arguments']),'output':deepcopy(out)} for i,(call,out) in enumerate(zip(calls,outputs))]})}
def short_facts(result):
 o=result['output'];out={}
 if isinstance(o,dict):
  for k in ('found','total','matched_selected_count','matched_snapshot_count','returned_count'):
   if k in o:out[k]=o[k]
  if isinstance(o.get('rows'),list):out['returned_rows']=len(o['rows'])
  for root in ('row','metadata'):
   x=o.get(root)
   if isinstance(x,dict):
    for k in ('stock_code','applicate_number','cn','url_md5','pubyear'):
     if k in x:out[root+'.'+k]=x[k]
    if 'abstract' in x:out['abstract']=None if x['abstract'] is None else '제공 '+str(len(str(x['abstract'])))+'자'
 return out
def mutation_options(old,source,query_pool):
 opts=[];known={k:set() for k in ('stock_code','business_number','applicate_number','cn','url_md5')}
 all_requested={call_key(call) for step in old['steps'] for call in step['target']['tool_calls']}
 assistants=[i for i,m in enumerate(old['messages']) if m['role']=='assistant'];tool_batches=[json.loads(m['content'])['results'] for m in old['messages'] if m['role']=='tool']
 assert len(tool_batches)==len(old['steps'])-1
 for j,step in enumerate(old['steps'][:-1]):
  if j:
   for call in tool_batches[j-1]:collect_ids(call['output'],known);collect_ids(call['arguments'],known)
  target=step['target'];calls=target['tool_calls']
  if len(calls)>1:opts.append({'kind':'omitted_parallel_requirement','stage':j,'withheld':[int(sha([old['id'],j])[:8],16)%len(calls)]})
  for i,call in enumerate(calls):
   a=call['arguments'];changes=[]
   for key in ('year_from','year_to'):
    if isinstance(a.get(key),int):
     value=a[key]+1 if key=='year_from' else a[key]-1
     lo=value if key=='year_from' else a.get('year_from',2000);hi=value if key=='year_to' else a.get('year_to',2026)
     if lo<=hi and (call['name']!='aggregate_company_patents' or 2021<=lo<=hi<=2024):changes.append(('wrong_year_range',key,value))
   for key in ('date_from','date_to_exclusive'):
    if a.get(key):
     value=(datetime.fromisoformat(a[key])+timedelta(days=1 if key=='date_from' else -1)).date().isoformat()
     lo=value if key=='date_from' else a.get('date_from','1900-01-01');hi=value if key=='date_to_exclusive' else a.get('date_to_exclusive','2100-01-01')
     if lo<hi:changes.append(('wrong_date_boundary',key,value))
   if isinstance(a.get('min_citations'),int):changes.append(('wrong_citation_filter','min_citations',a['min_citations']+5))
   original_rows=tool_batches[j][i]['output'].get('rows')
   if isinstance(a.get('limit'),int) and a['limit']>1 and isinstance(original_rows,list) and len(original_rows)>1:changes.append(('too_small_return_limit','limit',1))
   for key in ('company_name','query','term'):
    if key in a:
     others=[x for x in query_pool.get((call['name'],key),[]) if x and x!=a[key]]
     if others:changes.append(('wrong_query_context',key,others[int(sha([old['id'],j,i,key])[:8],16)%len(others)]))
   for key in ('applicate_number','cn','url_md5'):
    if key in a:
     others=sorted(known[key]-{a[key]})
     if others:changes.append(('wrong_observed_candidate',key,others[0]))
   for kind,key,value in changes:
    wrong=deepcopy(call);wrong['arguments'][key]=value
    assert call_key(wrong)!=call_key(call)
    if call_key(wrong) in all_requested:continue
    opts.append({'kind':kind,'stage':j,'index':i,'field':key,'wrong_call':wrong})
 return opts
def choose_option(old,opts):
 # Omission examples require a nonempty successful sibling batch. Serial paths use parameter/candidate mistakes.
 parallel=[o for o in opts if o['kind']=='omitted_parallel_requirement']
 bucket=int(sha(old['id'])[:8],16)
 if parallel and bucket%2==0:return parallel[bucket%len(parallel)]
 groups={}
 for o in opts:
  if o['kind']!='omitted_parallel_requirement':groups.setdefault(o['kind'],[]).append(o)
 assert groups,old['id']
 names=sorted(groups);chosen=groups[names[bucket%len(names)]];return chosen[(bucket//7)%len(chosen)]
def construct(old,option):
 messages=old['messages'];targets=[deepcopy(s['target']) for s in old['steps']]
 assistants=[i for i,m in enumerate(messages) if m['role']=='assistant'];tool_msgs=[m for m in messages if m['role']=='tool']
 assert len(assistants)==len(targets) and len(tool_msgs)==len(targets)-1
 original_results=[json.loads(m['content'])['results'] for m in tool_msgs]
 j=option['stage'];base=targets[j];calls=base['tool_calls'];rids=base['update']['execute']
 if option['kind']=='omitted_parallel_requirement':
  withheld=option['withheld'];performed=[i for i in range(len(calls)) if i not in withheld]
  wrong_calls=[deepcopy(calls[i]) for i in performed];wrong_rids=[rids[i] for i in performed]
  wrong_outputs=[deepcopy(original_results[j][i]['output']) for i in performed]
  recovery_indices=withheld
 else:
  performed=[];recovery_indices=list(range(len(calls)));wrong_calls=[option['wrong_call']];wrong_rids=[rids[option['index']]]
  wrong_outputs=[execute(wrong_calls[0])]
 mapping={}
 for k,batch in enumerate(original_results):
  for i,result in enumerate(batch):
   if k<j:new=f't{k}_{i}'
   elif k>j:new=f't{k+1}_{i}'
   elif i in performed:new=f't{j}_{performed.index(i)}'
   else:new=f't{j+1}_{recovery_indices.index(i)}'
   mapping[result['call_id']]=new
 out=deepcopy(messages[:assistants[j]]);masked_index=len(out)
 bad=deepcopy(base);bad['tool_calls']=deepcopy(wrong_calls);bad['update']['execute']=list(wrong_rids)
 out.append({'role':'assistant','content':compact(bad)});out.append(tool_message(j,wrong_calls,wrong_outputs))
 repair=change_ids(deepcopy(base),mapping);repair.pop('plan',None)
 if performed:
  done=set(repair['update']['done'])|set(wrong_rids)
  ids=[x['id'] for x in targets[0]['plan']]
  repair['update']['done']=[x for x in ids if x in done];repair['update']['remaining']=[x for x in ids if x not in done]
  repair['update']['execute']=[rids[i] for i in recovery_indices];repair['tool_calls']=[deepcopy(calls[i]) for i in recovery_indices]
  repair['update']['evidence'] += [{'requirement':rid,'call_id':f't{j}_{pos}','pointer':''} for pos,rid in enumerate(wrong_rids)]
 affected=[rids[i] for i in option.get('withheld',[option.get('index',0)])]
 review={'finding':'필요한 조회 결과가 누락됨' if performed else '반환 결과의 조회 조건이 사용자 요구와 다름','affected_requirements':affected,'unmet':list(repair['update']['remaining']),'decision':'보완조회'}
 if performed:review['already_observed_requirements']=wrong_rids
 else:
  key=option['field'];review['argument_check']={'field':key,'observed':wrong_calls[0]['arguments'][key],'required':calls[option['index']]['arguments'][key]};review['observed_result']=short_facts(json.loads(out[-1]['content'])['results'][0])
 repair['update']['review']=review
 out.append({'role':'assistant','content':compact(repair)})
 correct_results=[original_results[j][i] for i in recovery_indices]
 out.append(tool_message(j+1,repair['tool_calls'],[deepcopy(x['output']) for x in correct_results]))
 for k in range(j+1,len(targets)):
  target=change_ids(targets[k],mapping);out.append({'role':'assistant','content':compact(target)})
  if k<len(original_results):
   results=original_results[k];out.append(tool_message(k+1,target['tool_calls'],[deepcopy(x['output']) for x in results]))
 final=json.loads(out[-1]['content']);assert not final['tool_calls']
 observed={r['call_id']:r for m in out if m['role']=='tool' for r in json.loads(m['content'])['results']}
 goal_result={}
 for k,t in enumerate(targets[:-1]):
  for rid,result in zip(t['update']['execute'],original_results[k]):goal_result[rid]=mapping[result['call_id']]
 final['update']['review']={'checks':[{'requirement':rid,'call_id':goal_result[rid],'observed':short_facts(observed[goal_result[rid]])} for rid in final['update']['done']],'unmet':[],'decision':'보완 결과 확인 후 종료'}
 out[-1]['content']=compact(final)
 r=deepcopy(old);r['id']=old['id']+'__recovery';r['normal_source_id']=old['id'];r['messages']=out;r['masked_assistant_indices']=[masked_index]
 r['recovery']={'version':'paired_observable_error_recovery_v2','mode':option['kind'],'injected_round':j,'masked_error_message_index':masked_index,'repair_message_index':masked_index+2,'original_episode_sha256':sha(old),'original_control_root':str(A),'extra_steps':1,'teacher':'Original OSS method notes retained; intervention and factual review are code-authored from visible observations.','original_call_id_map':mapping,'injection':option}
 r['steps']=[]
 for i,m in enumerate(out):
  if m['role']=='assistant':r['steps'].append({'step':len(r['steps']),'target':json.loads(m['content']),'message_index':i,'supervised':i not in r['masked_assistant_indices']})
 return r
def audit_episode(r,normal):
 plan=normal['steps'][0]['target']['plan'];nodes={n['id']:n for n in plan};gold={}
 original_results=[json.loads(m['content'])['results'] for m in normal['messages'] if m['role']=='tool']
 for t,batch in zip(normal['steps'][:-1],original_results):
  for rid,call in zip(t['target']['update']['execute'],batch):gold[rid]={'name':call['tool'],'arguments':call['arguments'],'output':call['output']}
 assert set(gold)==set(nodes)
 known={k:set() for k in ('stock_code','business_number','applicate_number','cn','url_md5')};user='\n'.join(m.get('content','') for m in r['messages'] if m['role']=='user')
 done=set();observed={};pending=[];counts=Counter();turns=0;bad=set(r['masked_assistant_indices']);schemas={t['name']:t['parameters'] for t in r['tools']}
 for i,m in enumerate(r['messages']):
  if m['role']=='assistant':
   target=json.loads(m['content']);validate_note(m['content'],r['messages'][:i]);u=target['update'];calls=target['tool_calls'];turns+=1
   if i not in bad:
    assert set(u['done'])==done,(r['id'],i,'Done claims unsupported work',u['done'],done)
    assert set(u['remaining'])==set(nodes)-done
    if not calls:assert done==set(nodes),(r['id'],'Premature finish is supervised')
    for rid,call in zip(u['execute'],calls):
     assert rid not in done and set(nodes[rid]['after'])<=done
     assert call_key(call)==call_key(gold[rid]),(r['id'],i,'Incorrect repair')
    for e in u['evidence']:
     assert e['call_id'] in observed;pointer(observed[e['call_id']]['output'],e['pointer'])
   else:assert calls and not u.get('review'),'Injected errors must not be positive labels'
   assert len(u['execute'])==len(calls)
   for call in calls:
    validate(call['arguments'],schemas[call['name']])
    for key,value in call['arguments'].items():
     if key in known and value not in ('',None):
      assert str(value) in known[key] or re.search(r'(?<![A-Za-z0-9])'+re.escape(str(value))+r'(?![A-Za-z0-9])',user),(r['id'],'unobserved identifier',key,value)
    counts[call_key(call)]+=1;assert counts[call_key(call)]<=2
   pending=list(zip(u['execute'],calls))
  elif m['role']=='tool':
   results=json.loads(m['content'])['results'];assert len(results)==len(pending)
   for (rid,call),result in zip(pending,results):
    assert call['name']==result['tool'] and call['arguments']==result['arguments']
    actual=execute(call);assert sha(actual)==sha(result['output']),(r['id'],'Frozen result mismatch',call)
    observed[result['call_id']]=result;collect_ids(result['output'],known);collect_ids(result['arguments'],known)
    if call_key(call)==call_key(gold[rid]):
     assert sha(result['output'])==sha(gold[rid]['output']);done.add(rid)
   pending=[]
 assert done==set(nodes) and turns<=14 and sum(counts.values())<=24
 assert len(bad)==1 and r['messages'][0]==normal['messages'][0]
 bad_index=next(iter(bad));bad_target=json.loads(r['messages'][bad_index]['content']);bad_results=json.loads(r['messages'][bad_index+1]['content'])['results']
 if r['recovery']['mode']!='omitted_parallel_requirement':
  assert all(call_key(call) not in {call_key(v) for v in gold.values()} for call in bad_target['tool_calls']),'Do not label a different requested goal as erroneous'
 if r['recovery']['mode']=='too_small_return_limit':
  rid=bad_target['update']['execute'][0]
  assert len(bad_results[0]['output']['rows'])<len(gold[rid]['output']['rows']),'A limit error must actually omit captured rows'
 assert [m for m in r['messages'] if m['role']=='user']==[m for m in normal['messages'] if m['role']=='user']
 return {'assistant_turns':turns,'masked_error_turns':len(bad),'successful_final_requirements':len(done),'calls':sum(counts.values())}
def main():
 assert not(C/'RECOVERY_READY.json').exists(),'Preserve frozen training data once ready'
 status('constructing_paired_recovery',completed=0,target=1000)
 source=[json.loads(s) for s in (A/'source/train.jsonl').read_text().splitlines()];assert len(source)==1000
 originals={s['input']['id']:read(A/f'episodes/train/{s["input"]["id"]}.json') for s in source}
 pool={}
 for r in originals.values():
  for step in r['steps']:
   for call in step['target']['tool_calls']:
    for key in ('company_name','query','term'):
     if call['arguments'].get(key):pool.setdefault((call['name'],key),set()).add(call['arguments'][key])
 pool={k:sorted(v) for k,v in pool.items()};records=[];modes=Counter();stats=[];examples=[]
 for pos,s in enumerate(source):
  cid=s['input']['id'];old=originals[cid];opts=mutation_options(old,s,pool);opt=choose_option(old,opts)
  new=construct(old,opt);facts=audit_episode(new,old)
  assert fsha(C/f'episodes/train/{cid}.json')==fsha(A/f'episodes/train/{cid}.json')
  dest=C/f'episodes/train/{new["id"]}.json';dest.write_text(json.dumps(new,ensure_ascii=False,indent=2))
  modes[opt['kind']]+=1;stats.append(facts)
  records.extend([{'id':cid,'kind':'normal','source_id':cid,'file':str(C/f'episodes/train/{cid}.json'),'sha256':fsha(C/f'episodes/train/{cid}.json')},{'id':new['id'],'kind':'recovery','source_id':cid,'file':str(dest),'sha256':fsha(dest)}])
  if len(examples)<12 and opt['kind'] not in {e['mode'] for e in examples}:
   examples.append({'id':new['id'],'mode':opt['kind'],'question':'\n'.join(m['content'] for m in old['messages'] if m['role']=='user'),'injection':opt,'repair':json.loads(new['messages'][new['recovery']['repair_message_index']]['content']),'final':json.loads(new['messages'][-1]['content'])})
  if (pos+1)%25==0:status('constructing_paired_recovery',completed=pos+1,target=1000,modes=dict(modes))
 (C/'training_records.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
 audit={'passed':True,'version':'paired_observable_error_recovery_v2','normal_episodes':1000,'recovery_episodes':1000,'unique_questions':1000,'modes':dict(modes),'normal_source_sha256':fsha(A/'source/train.jsonl'),'same_questions_and_base_plans_as_A_B':True,'unchanged_system_protocol_sha256':protocol_sha(),'injected_error_turns_masked':1000,'all_positive_calls_schema_grounding_replay_and_completion_verified':True,'no_supervised_premature_empty_calls':True,'small_limit_examples_have_actually_missing_rows':True,'wrong_candidate_not_another_requested_goal':True,'maximum_rounds':max(x['assistant_turns'] for x in stats),'maximum_calls':max(x['calls'] for x in stats),'unique_replayed_queries':len(cache),'recovery_graph_family':dict(Counter(originals[s['input']['id']]['graph_family'] for s in source)),'limitations':['Counterfactual errors are controlled injections; they are not model-sampled failure frequencies.','No post-empty-call review turn is invented; repair happens before terminal empty calls under the unchanged runtime.','B and C match questions and optimizer steps, but C contains longer histories and more review/output tokens.']}
 (C/'RECOVERY_AUDIT.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2));(C/'RECOVERY_EXAMPLES.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2))
 status('recovery_episodes_validated',**{k:v for k,v in audit.items() if k not in ('limitations','passed')});print(json.dumps(audit,ensure_ascii=False))
if __name__=='__main__':
 try:main()
 except Exception as e:status('failed',error=repr(e));raise
