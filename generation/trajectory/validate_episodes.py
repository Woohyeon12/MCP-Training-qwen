"""Independent replay of checks and exact student prefixes for every accepted turn."""
from pathlib import Path
from collections import Counter
import json,hashlib
from protocol import prepare,sha,protocol_sha,append_step,canonical,call_key
from generate import check,clean
from grounding import repair_proposal,VERSION as GROUNDING_VERSION
P=Path(__file__).resolve().parent
report={'protocol_sha256':protocol_sha(),'splits':{},'student_receives_reference_graph':False,
  'teacher_first_proposal_receives_reference_actions':False,'checker_feedback_can_name_tool_types_and_mismatched_field_names':True,
  'checker_feedback_can_include_abstract_dependency_tool_types':True,
  'reference_argument_values_never_in_checker_feedback':True}
for split,n in [('train',1000),('val',100)]:
    rows=[json.loads(l) for l in (P/f'source/{split}.jsonl').open()];assert len(rows)==n
    turns=0;calls=0;receipts=Counter();hints=0;repair_counts=Counter()
    for src in rows:
        cid=src['input']['id'];r=json.loads((P/'episodes'/split/(cid+'.json')).read_text())
        assert r['source_sha256']==sha(src) and r['protocol_sha256']==protocol_sha() and r.get('annotation_repair_version')==GROUNDING_VERSION
        history=[m for m in src['input']['messages'] if m['role']!='system'];observed={};executed={};plan=None;done=set();source_observed={}
        nodes=src['trace']['calls'];levels=sorted({v['level'] for v in nodes})+[None]
        assert len(r['steps'])==len(levels)
        for s,level in zip(r['steps'],levels):
            step=s['step'];expected_nodes=[v for v in nodes if v['level']==level];expected=[{'name':v['name'],'arguments':v['arguments']} for v in expected_nodes]
            public=prepare(history,r['tools'])
            assert s['public_prefix_sha256']==sha({'messages':public,'stage':'initial' if step==0 else 'update'})
            obj=s['target']
            receipt=json.loads((P/s['teacher_receipt']).read_text());req=receipt['request'];response=receipt['response']
            assert response['model']=='gpt-oss-120b' and req['model']=='gpt-oss-120b'
            assert req['messages'][:len(public)]==public
            assert len(req['messages']) in (len(public),len(public)+1)
            hints+=len(req['messages'])>len(public)
            raw_obj=json.loads(response['choices'][0]['message']['content'])
            grounded,repairs=repair_proposal(raw_obj,nodes,expected_nodes,plan,observed,source_observed,executed,history)
            assert grounded==obj and repairs==s.get('mechanical_repairs',[]),'Annotation differs from independently re-derived verified repairs'
            repair_counts.update(x['rule'].split(':')[0] for x in repairs)
            plan,done=check(obj,r['tools'],history,step==0,plan,observed,done,expected,nodes,executed)
            outputs=s['outputs'];assert len(outputs)==len(obj['tool_calls'])
            for i,o in enumerate(outputs):
                key=f't{step}_{i}';observed[key]=o;executed.setdefault(obj['update']['execute'][i],[]).append(key)
                matching=[n for n in expected_nodes if call_key({'name':n['name'],'arguments':n['arguments']})==call_key(obj['tool_calls'][i])]
                assert len(matching)==1
                assert sha(o)==sha(clean(matching[0]['output'])),'Returned observation differs from independently verified source output'
                source_observed[matching[0]['id']]={'output':o,'public_call_id':key,'tool':obj['tool_calls'][i]['name'],'arguments':obj['tool_calls'][i]['arguments']}
            append_step(history,json.dumps(obj,ensure_ascii=False,separators=(',',':')),obj['tool_calls'],outputs,step)
            turns+=1;calls+=len(obj['tool_calls'])
        assert prepare(history,r['tools'])==r['messages'],'Full student conversation differs from validated prefixes'
    report['splits'][split]={'episodes':n,'validated_assistant_turns':turns,'validated_calls':calls,
      'accepted_turns_with_checker_feedback':hints,'mechanical_repairs_by_rule':dict(repair_counts),'mismatches':0}
(P/'generation/validated_episodes.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False))
