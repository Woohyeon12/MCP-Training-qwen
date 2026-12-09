"""Check actual serialized BF16 serving weights, independently of NF4 arithmetic."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,json
import torch
from safetensors import safe_open
P=Path(__file__).resolve().parent;E=P/'exports';OLD=Path('/root/swh_works/mcp-trajectory-qlora-20261110/exports/nf4_dequant_base')
BASE=Path('/root/swh_works/mcp-cot-compressed-1000-20261113/exports/nf4_dequant_base');FT=E/'nf4_dequant_ft'
def file_sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def tensor_sha(x):return hashlib.sha256(memoryview(x.contiguous().view(torch.uint8).numpy()).cast('B')).hexdigest()
def main():
 torch.set_num_threads(2)
 def mapping(p):return json.loads((p/'model.safetensors.index.json').read_text())['weight_map']
 keys=mapping(BASE);assert keys==mapping(FT)==mapping(OLD)
 ledger={x['key']:x for x in json.loads((E/'EXPORT_COMPLETE.json').read_text())['adapter_weight_checks']}
 def inspect(shard):
  oh=file_sha(OLD/shard);bh=file_sha(BASE/shard)
  if oh!=bh:
   with safe_open(str(OLD/shard),framework='pt',device='cpu') as p,safe_open(str(BASE/shard),framework='pt',device='cpu') as q:
    assert set(p.keys())==set(q.keys())
    for k in p.keys():
     x=p.get_tensor(k);y=q.get_tensor(k);assert x.dtype==y.dtype and torch.equal(x,y),('Prior and current base tensor values differ',k)
  changed=frozen=0
  with safe_open(str(BASE/shard),framework='pt',device='cpu') as b,safe_open(str(FT/shard),framework='pt',device='cpu') as f:
   assert set(b.keys())==set(f.keys())
   for k in b.keys():
    x=b.get_tensor(k);y=f.get_tensor(k)
    if k in ledger:
     assert tensor_sha(x)==ledger[k]['base_sha256'],('NF4-effective base differs',k)
     assert tensor_sha(y)==ledger[k]['merged_sha256'],('Serialized adapter merge mismatch',k)
     changed+=1
    else:assert x.dtype==y.dtype and torch.equal(x,y),('Non-adapter tensor changed',k);frozen+=1
  print(json.dumps({'shard':shard,'checked_adapter_tensors':changed,'checked_frozen_tensors':frozen}),flush=True)
  return {'shard':shard,'base_sha256':bh,'base_container_byte_identical':oh==bh,'checked_adapter_tensors':changed,'checked_frozen_tensors':frozen}
 with ThreadPoolExecutor(max_workers=3) as pool:rows=list(pool.map(inspect,sorted(set(keys.values()))))
 assert sum(r['checked_adapter_tensors'] for r in rows)==len(ledger)
 assert sum(r['checked_frozen_tensors']+r['checked_adapter_tensors'] for r in rows)==len(keys)
 o={'passed':True,'base_shards_verified_against_previously_evaluated_base':len(rows),'base_shards_byte_identical_to_previously_evaluated_base':sum(r['base_container_byte_identical'] for r in rows),'adapter_tensors_verified_against_merge_ledger':len(ledger),'frozen_tensors_byte_values_equal':len(keys)-len(ledger),'scope':'Actual serialized BF16 serving checkpoint, independent of unmerged NF4 numerical differences.','shards':rows}
 (E/'serialized_checkpoint_verification.json').write_text(json.dumps(o,indent=2));print(json.dumps({k:v for k,v in o.items() if k!='shards'}),flush=True)
if __name__=='__main__':main()
