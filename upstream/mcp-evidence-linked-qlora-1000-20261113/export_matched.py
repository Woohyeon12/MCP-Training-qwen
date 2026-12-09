"""Export the SAME NF4 effective base with/without adapter for fast BF16 execution.

This does not replace the base with the original BF16 checkpoint. Every quantized
weight is explicitly dequantized. LoRA deltas are added only in the FT export.
Inference uses BF16 matrices and may have ordinary merge/backend rounding error.
"""
from pathlib import Path
import datetime,hashlib,json,os,re,shutil,time
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent/'models/Qwen3.5-35B-A3B'
ADAPTER=ROOT/'runs/train/final_adapter';OUT=ROOT/'exports';OUT.mkdir(exist_ok=True)
from unsloth import FastModel
import torch
from bitsandbytes.nn import Params4bit
from bitsandbytes.functional import dequantize_4bit
from safetensors.torch import save_file
from safetensors import safe_open
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def status(stage,**kw):
    p=OUT/'status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps({'stage':stage,'utc':now(),**kw},indent=2));t.replace(p)
def clean_name(n):
    if n.startswith('base_model.model.'):n=n[len('base_model.model.'):]
    return n.replace('.base_layer','')
def digest(t):return hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()
def main():
    assert json.loads((ROOT/'runs/train/status.json').read_text())['stage']=='completed'
    assert not (OUT/'EXPORT_COMPLETE.json').exists(),'Preserve completed exports'
    status('loading_nf4_adapter')
    model,processor=FastModel.from_pretrained(model_name=str(ADAPTER),max_seq_length=32768,
        dtype=torch.bfloat16,load_in_4bit=True,load_in_16bit=False,device_map={'':0},local_files_only=True)
    FastModel.for_inference(model);model.eval();tok=getattr(processor,'tokenizer',processor)
    expected=set(json.loads((BASE/'model.safetensors.index.json').read_text())['weight_map'])
    params={clean_name(n):p for n,p in model.named_parameters() if '.lora_' not in n}
    buffers={clean_name(n):p for n,p in model.named_buffers()};available={**buffers,**params}
    missing=expected-set(available);assert all(n.startswith('mtp.') for n in missing),sorted(missing)
    delta_modules={}
    for n,m in model.named_modules():
        if hasattr(m,'lora_A') and hasattr(m,'get_delta_weight') and 'default' in m.lora_A:
            suffix=getattr(m,'parameter_name',None) or 'weight';key=clean_name(n)+'.'+suffix
            assert key in expected,key
            assert key not in delta_modules,key
            delta_modules[key]=m
    assert len(delta_modules)>=80,'Missing expert adapters'
    # Save a last-token logit fingerprint on public validation input before export.
    from protocol import prompt_text
    first=json.loads((ROOT/'source/val.jsonl').open().readline())['input']['id']
    r=json.loads((ROOT/'episodes/val'/(first+'.json')).read_text())
    text=prompt_text(tok,r['messages'][:2])
    ids=tok(text,add_special_tokens=False,return_tensors='pt')['input_ids'].to('cuda')
    fingerprints={}
    with torch.inference_mode():
        for mode in ('ft','base'):
            if mode=='base':model.disable_adapter_layers()
            values=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,logits_to_keep=1).logits[0,-1].float().cpu()
            top=torch.topk(values,32)
            fingerprints[mode]={'top_ids':top.indices.tolist(),'top_logits':top.values.tolist(),'logsumexp':float(values.logsumexp(0))}
            if mode=='base':model.enable_adapter_layers()
    (OUT/'unmerged_logit_fingerprints.json').write_text(json.dumps({'validation_id':r['id'],'prompt_ids':ids[0].tolist(),'fingerprints':fingerprints}))
    del ids
    dests={m:OUT/('nf4_dequant_'+m) for m in ('base','ft')}
    for d in dests.values():d.mkdir(exist_ok=True)
    shards={m:{} for m in dests};maps={m:{} for m in dests};bytes_in_shard=0;shard_number=1;checks=[]
    def flush():
        nonlocal shard_number,bytes_in_shard
        filename=f'model-{shard_number:05d}.safetensors'
        for mode,d in dests.items():
            save_file(shards[mode],str(d/filename),metadata={'format':'pt'})
            for name in shards[mode]:maps[mode][name]=filename
            shards[mode].clear()
        shard_number+=1;bytes_in_shard=0
    keys=sorted(expected-set(missing));total_bytes=0
    for i,key in enumerate(keys):
        p=available[key]
        if isinstance(p,Params4bit):
            assert p.quant_state is not None and p.quant_state.quant_type=='nf4' and p.quant_state.nested
            w=dequantize_4bit(p.data,p.quant_state).to(torch.bfloat16)
        else:w=p.detach()
        base=w.cpu().contiguous().clone();merged=base.clone();delta=None
        if key in delta_modules:
            with torch.no_grad():delta=delta_modules[key].get_delta_weight('default')
            assert tuple(delta.shape)==tuple(base.shape),(key,delta.shape,base.shape)
            merged=(base.float()+delta.detach().float().cpu()).to(base.dtype).contiguous()
            assert torch.isfinite(merged).all(),key
            checks.append({'key':key,'shape':list(base.shape),'base_sha256':digest(base),'merged_sha256':digest(merged),
                'delta_abs_max':float(delta.detach().abs().max()),'changed_elements':int((base!=merged).sum())})
        else:assert torch.equal(base,merged)
        size=base.numel()*base.element_size()
        if bytes_in_shard and bytes_in_shard+size>3_500_000_000:flush()
        shards['base'][key]=base;shards['ft'][key]=merged;bytes_in_shard+=size;total_bytes+=size
        del w,delta
        if i%25==0:status('exporting',keys_written=i,total_keys=len(keys),adapter_keys=len(checks))
    if bytes_in_shard:flush()
    assert len(checks)==len(delta_modules)
    assert any(c['changed_elements']>0 for c in checks),'No adapter delta affected exported weights'
    for mode,d in dests.items():
        for p in BASE.iterdir():
            if p.is_file() and p.suffix in ('.json','.jinja','.txt') and not p.name.endswith('.safetensors.index.json'):
                shutil.copy2(p,d/p.name)
        config=json.loads((d/'config.json').read_text());config.pop('quantization_config',None)
        (d/'config.json').write_text(json.dumps(config,indent=2))
        (d/'model.safetensors.index.json').write_text(json.dumps({'metadata':{'total_size':total_bytes},'weight_map':maps[mode]},indent=2))
        actual=set()
        for p in d.glob('*.safetensors'):
            with safe_open(str(p),framework='pt') as f:actual.update(f.keys())
        assert actual==set(keys)
    report={'completed_utc':now(),'base':str(BASE),'adapter':str(ADAPTER),'exports':{k:str(v) for k,v in dests.items()},
        'method':'dequant(NF4 base) vs dequant(NF4 base) + LoRA, both executed as BF16 matrices',
        'not_original_bf16_base':True,'keys':len(keys),'unused_mtp_keys':sorted(missing),'bytes_per_model':total_bytes,
        'adapter_keys_merged':len(checks),'adapter_weight_checks':checks,
        'rounding_limit':'Merged BF16 arithmetic and serving kernels can differ numerically from unmerged NF4+LoRA execution.'}
    (OUT/'EXPORT_COMPLETE.json').write_text(json.dumps(report,indent=2));status('completed',adapter_keys=len(checks),bytes_per_model=total_bytes)
if __name__=='__main__':
    try:main()
    except BaseException as e:status('failed',error=repr(e));raise

