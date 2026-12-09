"""Full conversations; supervise every teacher assistant turn, mask all inputs/tools."""
from pathlib import Path
from collections import Counter
import json,hashlib
import numpy as np
from transformers import AutoTokenizer
from protocol import sha,prepare,prompt_text,canonical
P=Path(__file__).resolve().parent;W=P.parent;D=P/'data';D.mkdir(exist_ok=True)
tok=AutoTokenizer.from_pretrained(W/'models/Qwen3.5-35B-A3B',local_files_only=True)
def file_sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
report={'max_length':32768,'unit':'one complete trajectory per episode; all assistant turns supervised',
 'prompt_and_tool_results_masked':True,'truncated':0,'dropped':0,'test_used_in_training':False,'splits':{}}
selected={};identities={}
for split,n in [('train',1000),('val',100)]:
    source=[json.loads(l) for l in (P/f'source/{split}.jsonl').open()];assert len(source)==n
    assert len({r['input']['id'] for r in source})==n and len({r['input']['base_plan_id'] for r in source})==n
    assert set(Counter(r['input']['graph_family'] for r in source).values())=={n//4}
    assert set(Counter(r['input']['source_count'] for r in source).values())=={n//4}
    records=[];offset=0;index=[];tokens_total=supervised=action_tokens=turns=0
    selected[split]={r['input']['base_plan_id'] for r in source};identities[split]={}
    def collect_ids(v):
        if isinstance(v,dict):
            for k,x in v.items():
                if k in ('stock_code','business_number','applicate_number','cn','url_md5') and isinstance(x,str):identities[split].setdefault(k,set()).add(x)
                collect_ids(x)
        elif isinstance(v,list):
            for x in v:collect_ids(x)
    with (D/f'{split}.i32').open('wb') as f:
        for src in source:
            cid=src['input']['id'];r=json.loads((P/'episodes'/split/(cid+'.json')).read_text());assert r['source_sha256']==sha(src)
            assert len(r['steps'])==len({x['level'] for x in src['trace']['calls']})+1
            assert not r['steps'][-1]['target']['tool_calls']
            assert all(x['reference_batch_verified'] for x in r['steps'])
            messages=r['messages'];full=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=False,enable_thinking=False)
            ranges=[];call_ranges=[]
            for i,m in enumerate(messages):
                if m['role']!='assistant':continue
                prefix=prompt_text(tok,messages[:i]);complete=tok.apply_chat_template(messages[:i+1],tokenize=False,add_generation_prompt=False,enable_thinking=False)
                assert complete.startswith(prefix),(cid,i,'generation prefix mismatch')
                assert full.startswith(complete),(cid,i,'conversation prefix instability')
                ranges.append((len(prefix),len(complete)));k=m['content'].rfind('"tool_calls"');assert k>=0
                call_ranges.append((len(prefix)+k,len(prefix)+len(m['content'])))
            enc=tok(full,add_special_tokens=False,return_offsets_mapping=True)
            ids=enc['input_ids'];assert len(ids)<=report['max_length'],(cid,len(ids),'Full trajectory exceeds context; no silent clipping')
            spans=[]
            for begin,end in ranges:
                positions=[j for j,(a,b) in enumerate(enc['offset_mapping']) if b>begin and a<end]
                assert positions and positions==list(range(min(positions),max(positions)+1))
                assert tok.eos_token_id in [ids[j] for j in positions]
                spans.append([min(positions),max(positions)+1])
            count=sum(b-a for a,b in spans)
            ct=sum(any(b>begin and a<end for begin,end in call_ranges) for a,b in enc['offset_mapping'])
            np.asarray(ids,dtype='<i4').tofile(f)
            index.append({'id':cid,'offset':offset,'length':len(ids),'label_spans':spans,'completion_tokens':count,
              'assistant_turns':len(ranges),'tool_call_tokens':ct,'graph_family':r['graph_family'],'source_count':r['source_count']})
            offset+=len(ids);supervised+=count;action_tokens+=ct;turns+=len(ranges);records.append(r)
            collect_ids(src['trace']['calls'])
    (D/f'{split}.index.json').write_text(json.dumps(index,ensure_ascii=False))
    lengths=sorted(x['length'] for x in index)
    report['splits'][split]={'n':n,'source_sha256':file_sha(P/f'source/{split}.jsonl'),
      'tokens_sha256':file_sha(D/f'{split}.i32'),'index_sha256':file_sha(D/f'{split}.index.json'),
      'tokens':offset,'completion_tokens':supervised,'tool_call_tokens':action_tokens,'tool_call_fraction':action_tokens/supervised,
      'assistant_turns':turns,'max_tokens':max(lengths),'p95':lengths[int(.95*(len(lengths)-1))],
      'graph_family':dict(Counter(x['graph_family'] for x in index)),'source_count':dict(Counter(x['source_count'] for x in index)),
      'calls_per_batch':dict(Counter(len(s['target']['tool_calls']) for r in records for s in r['steps']))}
assert not selected['train']&selected['val']
report['train_val_id_overlaps']={k:len(v&identities['val'].get(k,set())) for k,v in identities['train'].items()}
assert not any(report['train_val_id_overlaps'].values())
test_source=W/'mcp-tool-policy-study-20261103/release_v2_10k/export_10k/traces/test.jsonl'
test_ids={};identities['test']=test_ids
def gather(v):
    if isinstance(v,dict):
        for k,x in v.items():
            if k in ('stock_code','business_number','applicate_number','cn','url_md5') and isinstance(x,str):test_ids.setdefault(k,set()).add(x)
            gather(x)
    elif isinstance(v,list):
        for x in v:gather(x)
for line in test_source.open():gather(json.loads(line)['calls'])
report['train_test_id_overlaps']={k:len(v&test_ids.get(k,set())) for k,v in identities['train'].items()}
assert not any(report['train_test_id_overlaps'].values())
(D/'READY.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False))
