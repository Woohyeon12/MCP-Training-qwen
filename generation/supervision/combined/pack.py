"""Validate every new trajectory, apply the existing exact dedup, retain all old rows."""
from pathlib import Path
from copy import deepcopy
from collections import Counter
import hashlib,importlib.util,json,os,shutil,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
if importlib.util.find_spec('mcp') is None:
    # Replay dependencies live with the existing query backend, separate from the trainer.
    executable=Path(__file__).resolve().parent.parent/'.venv/bin/python'
    os.execv(str(executable),[str(executable),'-u',str(Path(__file__).resolve())])
import numpy as np
from transformers import AutoTokenizer
ROOT=Path(__file__).resolve().parent;W=ROOT.parent;E=ROOT/'expansion'
P=W/'mcp-evidence-linked-qlora-1000-20261113';C=W/'mcp-cot-scale-20261116/cases2000_e1';OUT=ROOT/'cases5000_e1'
sys.path.insert(0,str(P))
read=lambda p:json.loads(p.read_text())
rows=lambda p:[json.loads(s) for s in p.read_text().split('\n') if s.strip()]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
compact=lambda x:json.dumps(x,ensure_ascii=False,separators=(',',':'))
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2));tmp.replace(p)
def main():
    assert read(E/'SOURCE_AUDIT.json')['passed']
    assert read(E/'CANONICAL_GRAPH_UNIQUENESS.json')['passed']
    for folder in ['data','delivery','logs','runs']:(OUT/folder).mkdir(parents=True,exist_ok=True)
    checker=module('trajectory_checker',P/'prepare_masked.py');checker.P=E
    compression=module('compression',W/'mcp-cot-compressed-1000-20261113/prepare_compressed.py')
    sources=rows(E/'source/train.jsonl');assert len(sources)==3000
    tok=AutoTokenizer.from_pretrained(W/'models/Qwen3.5-35B-A3B',local_files_only=True)
    index=deepcopy(read(C/'data/train.index.json'));old_portable=rows(C/'delivery/train.messages.jsonl')
    portable=list(old_portable);offset=sum(r['length'] for r in index)
    assert offset*4==(C/'data/train.i32').stat().st_size
    old_size=(C/'data/train.i32').stat().st_size
    shutil.copy2(C/'data/train.i32',OUT/'data/train.i32')
    heldout={key:set() for key in checker.IDS};new_ids={key:set() for key in checker.IDS}
    for record in rows(C/'delivery/val.messages.jsonl'):
        for m in record['messages']:
            if m['role']=='tool':checker.gather(json.loads(m['content']),heldout)
    for record in rows(W/'mcp-trajectory-qlora-20261110/evaluation/cases.private.jsonl'):
        checker.gather(record,heldout)
    audits=[];question_reviews=Counter();fallback_steps=0
    with (OUT/'data/train.i32').open('ab') as binary:
        for i,src in enumerate(sources):
            cid=src['input']['id'];episode=read(E/'episodes/train'/(cid+'.json'))
            messages,positive,masked,normalized,known,removed_meta,mapping=checker.validate(episode,src)
            assert not masked,'New expansion must contain no unverified assistant targets'
            for key in known:new_ids[key]|=known[key]
            record={'id':cid,'messages':messages,'supervised_message_indices':positive,'masked_assistant_indices':[],
                'mode':'complex_branch'}
            record,proof=compression.compress(record)
            ids,spans,bad,ct=compression.encode(tok,record);np.asarray(ids,dtype='<i4').tofile(binary)
            entry={'id':cid,'offset':offset,'length':len(ids),'label_spans':spans,'masked_token_spans':bad,
                'masked_assistant_indices':[],'supervised_message_indices':positive,'completion_tokens':sum(b-a for a,b in spans),
                'assistant_turns':len(spans),'all_assistant_turns':len(spans),'tool_call_tokens':ct,
                'graph_family':episode['graph_family'],'source_count':episode['source_count'],
                'mode':record['mode'],'parent_mode':record['parent_mode']}
            index.append(entry);portable.append(record);offset+=len(ids)
            audits.append({'id':cid,'passed':True,'requirement_source_mapping':mapping,'compression':proof,
                'actual_query_results_verified':True,'tokens':len(ids)})
            review=read(E/'question_reviews'/(cid+'.json'));question_reviews[str(review.get('author_model'))]+=1
            fallback_steps+=sum(bool(s.get('code_authored_fallback')) for s in episode['steps'])
            if (i+1)%25==0:save(E/'VALIDATION_PROGRESS.json',{'completed':i+1,'target':3000})
    overlaps={key:len(new_ids[key]&heldout[key]) for key in new_ids};assert not any(overlaps.values()),overlaps
    assert len(index)==5000 and len({r['id'] for r in index})==5000
    assert portable[:2000]==old_portable
    with (OUT/'data/train.i32').open('rb') as stream:assert hashlib.sha256(stream.read(old_size)).hexdigest()==sha(C/'data/train.i32')
    # Canonical question duplicates and identical tool-call sequences are prohibited in the addition.
    def q(record):return '\n'.join(m['content'] for m in record['messages'] if m['role']=='user')
    old_questions={q(r) for r in old_portable};new_questions=[q(r) for r in portable[2000:]]
    assert len(set(new_questions))==3000 and not old_questions&set(new_questions)
    save(OUT/'data/train.index.json',index)
    (OUT/'delivery/train.messages.jsonl').write_text(''.join(compact(r)+'\n' for r in portable))
    for name in ['val.i32','val.index.json']:shutil.copy2(C/'data'/name,OUT/'data'/name)
    shutil.copy2(C/'delivery/val.messages.jsonl',OUT/'delivery/val.messages.jsonl')
    ready=deepcopy(read(C/'data/READY.json'));split=ready['splits']['train'];lengths=sorted(r['length'] for r in index)
    for stale in ['parent_tokens','parent_completion_tokens','completion_reduction_fraction','parent_source_sha256']:
        split.pop(stale,None)
    split.update(n=5000,tokens=offset,completion_tokens=sum(r['completion_tokens'] for r in index),
        tool_call_tokens=sum(r['tool_call_tokens'] for r in index),assistant_turns=sum(len(r['label_spans']) for r in index),
        masked_assistant_turns=sum(len(r['masked_token_spans']) for r in index),max_tokens=max(lengths),p95=lengths[int(.95*4999)],
        source_count=dict(Counter(r['source_count'] for r in index)),graph_family=dict(Counter(r['graph_family'] for r in index)),
        modes=dict(Counter(r['mode'] for r in index)),parent_modes=dict(Counter(r['parent_mode'] for r in index)),
        tokens_sha256=sha(OUT/'data/train.i32'),index_sha256=sha(OUT/'data/train.index.json'),source_sha256=sha(OUT/'delivery/train.messages.jsonl'))
    split['tool_call_fraction']=split['tool_call_tokens']/split['completion_tokens']
    assert set(split['source_count'].values())=={1250} and set(split['graph_family'].values())=={1250}
    save(OUT/'data/READY.json',ready)
    shutil.copy2(ROOT/'train.template.py',OUT/'train.py')
    for helper in ['protocol.py','output_contracts.py']:shutil.copy2(C/helper,OUT/helper)
    save(OUT/'CONTROL.json',{'case':'cases5000_e1','n':5000,'epochs':1,'expected_steps':625,
        'fresh_base':True,'original_2000_exact':True,'additional_unique_questions':3000,'additional_unique_graphs':3000,
        'train_val_test_identifier_overlap':overlaps,'val_unchanged':True,'astra_used':False,
        'source_count':split['source_count'],'graph_family':split['graph_family'],'training_gpu_indices':[1,3],'reserved_gpu_indices':[2],
        'scaling_interpretation':'Additional cases increase complex dependency coverage; content mix changes as well as case count.'})
    save(OUT/'DATA_AUDIT.json',{'passed':True,'n':5000,'original_2000_exact':True,'new_source_audit_sha256':sha(E/'SOURCE_AUDIT.json'),
        'question_authorship_counts':dict(question_reviews),'code_authored_fallback_steps':fallback_steps,'independent_query_replays':len(checker.REPLAY_CACHE),
        'truncated':0,'dropped':0,'no_input_or_positive_target_clipping':True,'holdout_overlap':overlaps,
        'canonical_graph_uniqueness_audit_sha256':sha(E/'CANONICAL_GRAPH_UNIQUENESS.json'),'rows':audits})
    save(OUT/'DATA_READY.json',{'passed':True,'n':5000,'audit_sha256':sha(OUT/'DATA_AUDIT.json')})
    print(json.dumps({'ready':5000,'old_exact':2000,'new':3000,'max_tokens':split['max_tokens'],'query_replays':len(checker.REPLAY_CACHE)}))
if __name__=='__main__':main()
