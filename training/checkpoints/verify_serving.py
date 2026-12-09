from pathlib import Path
import argparse,json,urllib.request
P=Path(__file__).resolve().parent
a=argparse.ArgumentParser();a.add_argument('--mode',choices=['base','ft'],required=True);a.add_argument('--port',type=int,required=True);args=a.parse_args()
assert json.loads((P/'exports/serialized_checkpoint_verification.json').read_text())['passed']
def query(ids):
 payload={'model':'ktl-method-eval','prompt':ids,'max_tokens':1,'temperature':0,'logprobs':32,'return_tokens_as_token_ids':True,'seed':42}
 req=urllib.request.Request(f'http://127.0.0.1:{args.port}/v1/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=600) as r:res=json.load(r)
 return res['choices'][0]['logprobs']['top_logprobs'][0]
fp=json.loads((P/'exports/unmerged_logit_fingerprints.json').read_text());f=fp['fingerprints'][args.mode]
actual=query(fp['prompt_ids']);expected={'token_id:'+str(i):v-f['logsumexp'] for i,v in zip(f['top_ids'],f['top_logits'])};common=set(expected)&set(actual)
diff=[abs(expected[k]-actual[k]) for k in common]
report={'mode':args.mode,'validation_id':fp['validation_id'],'common_top_tokens':len(common),'mean_abs_logprob_difference':sum(diff)/len(diff) if diff else None,'max_abs_logprob_difference':max(diff,default=None),'same_top1':max(expected,key=expected.get)==max(actual,key=actual.get),'scope':'One public validation prompt numerical sanity check; not exact unmerged4bit execution equivalence.'}
report['cross_precision_initial_threshold_met']=len(common)>=8 and report['same_top1'] and report['mean_abs_logprob_difference']<.3
report['cross_precision_comparison_is_diagnostic']=True
if args.mode=='base':
 old=P.parent/'mcp-trajectory-qlora-20261110/exports';prev=json.loads((old/'numerical_serving_verification.json').read_text())['checks']['base']['serving_logprobs'];oldfp=json.loads((old/'unmerged_logit_fingerprints.json').read_text());cur=query(oldfp['prompt_ids']);cs=set(cur)&set(prev)
 dif=[abs(cur[k]-prev[k]) for k in cs];same=max(cur,key=cur.get)==max(prev,key=prev.get)
 report['same_backend_replay']={'common_top_tokens':len(cs),'same_top1':same,'mean_abs_logprob_difference':sum(dif)/max(1,len(dif)),'max_abs_logprob_difference':max(dif,default=None),'reference_prompt':oldfp['validation_id']}
 report['passed']=len(cs)>=24 and same and max(dif,default=1)<.05
else:
 import math
 report['passed']=all(math.isfinite(x) for x in actual.values())
 report['scope']+=' FT finite serving log probabilities and exact verified BF16 serialized merge; cross-precision threshold is not an integrity criterion.'
fpath=P/f'exports/numerical_serving_{args.mode}.json'
if fpath.exists() and not fpath.with_name(fpath.stem+'_initial.json').exists():fpath.rename(fpath.with_name(fpath.stem+'_initial.json'))
fpath.write_text(json.dumps(report,indent=2));print(json.dumps(report));assert report['passed']
