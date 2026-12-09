"""Remove only previously stated identical evidence from supervised public notes."""
from pathlib import Path
from copy import deepcopy
from collections import Counter
import hashlib,json,os,shutil
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
from transformers import AutoTokenizer

C=Path(__file__).resolve().parent;W=C.parent;P=W/'mcp-evidence-linked-qlora-1000-20261113';A=W/'mcp-trajectory-qlora-20261110'
read=lambda p:json.loads(p.read_text())
rows=lambda p:[json.loads(l)for l in p.read_text().split('\n')if l.strip()]
compact=lambda x:json.dumps(x,ensure_ascii=False,separators=(',',':'))
canonical=lambda x:json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
fsha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def compress(record):
    result=deepcopy(record);positive=set(record['supervised_message_indices']);seen=set();old_all=set();new_all=set();removed=0;checks=0
    for i,(old,new)in enumerate(zip(record['messages'],result['messages'])):
        if old['role']!='assistant':assert old==new;continue
        obj=json.loads(old['content']);out=deepcopy(obj)
        if i in positive:
            keep=[]
            for evidence in obj['update']['evidence']:
                key=canonical(evidence)
                if key in seen:removed+=1
                else:keep.append(evidence);seen.add(key)
            out['update']['evidence']=keep
            if keep!=obj['update']['evidence']:new['content']=compact(out)
            assert out['tool_calls']==obj['tool_calls']
            assert out.get('plan')==obj.get('plan')
            for key in ['done','remaining','execute']:assert out['update'][key]==obj['update'][key]
            reconstructed=deepcopy(out);reconstructed['update']['evidence']=obj['update']['evidence'];assert reconstructed==obj
        else:assert new==old,'Masked error turn must remain unchanged'
        old_all.update(canonical(e)for e in obj['update'].get('evidence',[]))
        new_all.update(canonical(e)for e in out['update'].get('evidence',[]))
        assert old_all==new_all,('Information lost in history prefix',record['id'],i)
        checks+=1
    assert result['supervised_message_indices']==record['supervised_message_indices']
    assert result['masked_assistant_indices']==record['masked_assistant_indices']
    result['parent_mode']=record.get('mode');result['mode']='evidence_dedup'if removed else'unchanged_reference'
    return result,{'id':record['id'],'removed_redundant_evidence':removed,'assistant_prefix_checks':checks,
      'changed':bool(removed),'question_tool_messages_exact':True,'plan_calls_and_state_exact':True,
      'evidence_information_preserved_at_every_prefix':True,'masked_error_text_exact':True}

def encode(tok,record):
    messages=record['messages'];text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=False,enable_thinking=False)
    ranges=[];bad=[];calls=[];positive=set(record['supervised_message_indices']);masked=set(record['masked_assistant_indices'])
    for i,m in enumerate(messages):
        if m['role']!='assistant':continue
        prefix=tok.apply_chat_template(messages[:i],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        complete=tok.apply_chat_template(messages[:i+1],tokenize=False,add_generation_prompt=False,enable_thinking=False)
        assert complete.startswith(prefix)and text.startswith(complete)
        bounds=(len(prefix),len(complete))
        if i in positive:
            ranges.append(bounds);start=m['content'].rfind('"tool_calls"');assert start>=0
            calls.append((len(prefix)+start,len(prefix)+len(m['content'])))
            assert len(tok(m['content'],add_special_tokens=False)['input_ids'])<=3072
        else:assert i in masked;bad.append(bounds)
    enc=tok(text,add_special_tokens=False,return_offsets_mapping=True);ids=enc['input_ids'];assert len(ids)<=32768
    def spans(bounds):
        out=[]
        for a,b in bounds:
            found=[j for j,(x,y)in enumerate(enc['offset_mapping'])if y>a and x<b];assert found;out.append([min(found),max(found)+1])
        return out
    good=spans(ranges);wrong=spans(bad);labels=np.full(len(ids),-100,dtype=np.int32)
    for a,b in good:labels[a:b]=ids[a:b];assert tok.eos_token_id in ids[a:b]
    for a,b in wrong:assert np.all(labels[a:b]==-100)
    call_tokens=sum(any(y>a and x<b for a,b in calls)for x,y in enc['offset_mapping'])
    return ids,good,wrong,call_tokens

def main():
    for folder in ['data','delivery','logs','source','episodes/val','exports']:(C/folder).mkdir(parents=True,exist_ok=True)
    helpers=['train.py','protocol.py','output_contracts.py','export_matched.py','check_unquantized_weights.py','verify_checkpoints.py','verify_serving.py']
    for name in helpers:
        destination=C/name
        if destination.exists():assert fsha(destination)==fsha(P/name)
        else:shutil.copy2(P/name,destination)
    parent_ready=read(P/'data/READY.json');assert read(P/'DATA_AUDIT.json')['passed']
    tok=AutoTokenizer.from_pretrained(W/'models/Qwen3.5-35B-A3B',local_files_only=True)
    audit=[];reports={};examples=[]
    for split,n in [('train',1000),('val',100)]:
        source=P/'delivery'/f'{split}.messages.jsonl';original=rows(source);assert len(original)==n
        old_index={r['id']:r for r in read(P/'data'/f'{split}.index.json')};original_hash=hashlib.sha256()
        offset=target=ctotal=turns=masked_count=0;entries=[];portable=[];modes=Counter();graphs=Counter();counts=Counter();parent_modes=Counter()
        with(C/'data'/f'{split}.i32').open('wb')as binary:
            for record in original:
                old=old_index[record['id']];oldtext=tok.apply_chat_template(record['messages'],tokenize=False,add_generation_prompt=False,enable_thinking=False)
                oldids=tok(oldtext,add_special_tokens=False)['input_ids'];assert len(oldids)==old['length']
                original_hash.update(np.asarray(oldids,dtype='<i4').tobytes())
                new,proof=compress(record);proof['split']=split;audit.append(proof)
                ids,spans,bad,ct=encode(tok,new);np.asarray(ids,dtype='<i4').tofile(binary)
                count=sum(b-a for a,b in spans)
                entry={**old,'offset':offset,'length':len(ids),'label_spans':spans,'masked_token_spans':bad,
                  'completion_tokens':count,'tool_call_tokens':ct,'mode':new['mode'],'parent_mode':new['parent_mode']}
                entries.append(entry);portable.append(new);offset+=len(ids);target+=count;ctotal+=ct;turns+=len(spans);masked_count+=len(bad)
                modes[new['mode']]+=1;parent_modes[new['parent_mode']]+=1;graphs[old['graph_family']]+=1;counts[old['source_count']]+=1
                if split=='train'and proof['changed']and len(examples)<10:
                    examples.append({'id':new['id'],'proof':proof,'question':[m['content']for m in record['messages']if m['role']=='user'],
                      'before':[m['content']for i,m in enumerate(record['messages'])if i in record['supervised_message_indices']],
                      'after':[m['content']for i,m in enumerate(new['messages'])if i in new['supervised_message_indices']]})
        assert original_hash.hexdigest()==parent_ready['splits'][split]['tokens_sha256'],'Original format/tokenizer differs from parent'
        assert offset<=parent_ready['splits'][split]['tokens']and target<=parent_ready['splits'][split]['completion_tokens']
        index_path=C/'data'/f'{split}.index.json';index_path.write_text(json.dumps(entries,ensure_ascii=False))
        portable_path=C/'delivery'/f'{split}.messages.jsonl';portable_path.write_text(''.join(compact(r)+'\n'for r in portable))
        lengths=sorted(r['length']for r in entries)
        reports[split]={'n':n,'source_sha256':fsha(portable_path),'parent_source_sha256':fsha(source),
          'tokens_sha256':fsha(C/'data'/f'{split}.i32'),'index_sha256':fsha(index_path),'tokens':offset,'completion_tokens':target,
          'tool_call_tokens':ctotal,'tool_call_fraction':ctotal/target,'assistant_turns':turns,'masked_assistant_turns':masked_count,
          'max_tokens':max(lengths),'p95':lengths[int(.95*(n-1))],'graph_family':dict(graphs),'source_count':dict(counts),
          'modes':dict(modes),'parent_modes':dict(parent_modes),'parent_tokens':parent_ready['splits'][split]['tokens'],
          'parent_completion_tokens':parent_ready['splits'][split]['completion_tokens'],
          'completion_reduction_fraction':1-target/parent_ready['splits'][split]['completion_tokens']}
        print(split,json.dumps(reports[split],ensure_ascii=False),flush=True)
    assert reports['train']['masked_assistant_turns']==100
    ready={'max_length':32768,'unit':'one complete episode; positive assistant turns only','splits':reports,
      'truncated':0,'dropped':0,'test_used_in_training':False,'wrong_assistant_turns_masked':True,
      'prompt_and_tool_results_masked':True,'method':'Deduplicate exact prior positive evidence, preserving information at every history prefix.'}
    (C/'data/READY.json').write_text(json.dumps(ready,ensure_ascii=False,indent=2))
    (C/'DATA_AUDIT.json').write_text(json.dumps({'passed':True,'train_n':1000,'val_n':100,
      'no_llm_generation':True,'astra_used':False,'same_questions':True,'same_plans_conditions_calls_and_tool_results':True,
      'same_evidence_information_at_every_prefix':True,'masked_error_turns_unchanged':100,
      'meaning_claim':'Exact preservation of the operational information and all original natural-language content; no invented 99% semantic-similarity score.',
      'parent_audit_sha256':fsha(P/'DATA_AUDIT.json'),'rows':audit},ensure_ascii=False,indent=2))
    (C/'delivery/EXAMPLES.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2))
    shutil.copy2(P/'source/val.jsonl',C/'source/val.jsonl')
    first=rows(P/'source/val.jsonl')[0]['input']['id'];shutil.copy2(P/'episodes/val'/f'{first}.json',C/'episodes/val'/f'{first}.json')
    (C/'CONTROL.json').write_text(json.dumps({'parent':str(P),'train_n':1000,'val_n':100,'test_n':1500,
      'frozen_helpers':{name:fsha(C/name)for name in helpers},'questions_and_tool_contract_unchanged':True,
      'code_grading_only':True,'astra_disabled':True,'epochs':1,'same_training_hyperparameters':True},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
