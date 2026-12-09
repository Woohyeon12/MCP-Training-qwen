"""Ensure loading/patching did not transform frozen norms, SSM or embeddings."""
from pathlib import Path
import json
import torch
from safetensors import safe_open
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent/'models/Qwen3.5-35B-A3B';EXPORT=ROOT/'exports/nf4_dequant_base'
source=json.loads((BASE/'model.safetensors.index.json').read_text())['weight_map'];dest=json.loads((EXPORT/'model.safetensors.index.json').read_text())['weight_map']
quant={x['name'] for x in json.loads((ROOT/'runs/train/quantization.json').read_text())['quantized_parameters']}
assert quant<=set(dest)
issues=[];checked=0;rounded=[]
for key in sorted(set(dest)-quant):
    with safe_open(str(BASE/source[key]),framework='pt',device='cpu') as f:a=f.get_tensor(key)
    with safe_open(str(EXPORT/dest[key]),framework='pt',device='cpu') as f:b=f.get_tensor(key)
    if not torch.equal(a.to(b.dtype),b):
        record={'key':key,'max_abs_difference':float((a.float()-b.float()).abs().max()),'source_dtype':str(a.dtype),'export_dtype':str(b.dtype)}
        # The training loader is explicitly BF16 and then upcasts gated norms
        # to FP32. Verify THAT exact cast path, never use a free epsilon.
        if torch.equal(a.to(torch.bfloat16).to(b.dtype),b):rounded.append(record)
        else:issues.append(record)
    checked+=1
out={'passed':not issues,'unquantized_frozen_tensors_checked':checked,'quantized_tensors_excluded':len(quant),
    'issues':issues,'original_fp32_tensors_exactly_matching_bf16_load_then_upcast':rounded,
    'scope':'Frozen values match either original dtype alignment or the EXACT BF16-load then upcast used by the training loader; no epsilon tolerance.'}
p=ROOT/'exports/unquantized_integrity.json'
if p.exists() and not json.loads(p.read_text()).get('passed'):p.rename(ROOT/'exports/unquantized_integrity_raw_source_check.json')
p.write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='original_fp32_tensors_exactly_matching_bf16_load_then_upcast'}|{'bf16_rounding_tensors':len(rounded)}));assert not issues

