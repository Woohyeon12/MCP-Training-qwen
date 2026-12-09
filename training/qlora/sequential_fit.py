"""Training adapters for matched SFT and reference-correct DPO on a single physical GPU."""
import json
from common import data_digest, read, write


def campaign_driver(source,method):
    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError("Pinned training integration point changed: "+old)
        source=source.replace(old,new)
    for old in ("set_seed(42)","random_state=42","report_to=[],seed=42"):
        edit(old,old.replace("42","CONTRACT['seed']"))
    if method=="weighted":
        edit("'feedback_mask':action_mask(r)","'feedback_mask':([0]*len(ids) if r.get('kind')=='normal' else action_mask(r))")
    elif method in ("chosen","dpo"):
        edit("train=Data('train',A.smoke);val=None",
             "from sequential_fit import preference_data, preference_trainer\n"
             "    train=preference_data(ROOT,OUT,model,CONTRACT,ready['max_length']);val=None")
        edit("trainer=trainer_class(Trainer)(model=model","trainer=preference_trainer(Trainer,CONTRACT)(model=model")
        edit("'method_completion_supervised_in_full':True","'method_completion_supervised_in_full':False,'supervised_target':'one_decision'")
    else:
        raise ValueError("Unknown training objective")
    compile(source,"sequential_train.py","exec")
    return source


def completion_logp(model,prefix,completion):
    """Sum causal token log-probabilities only on completion positions; avoid [context × vocab] logits."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    backbone=model.get_base_model()
    ids=torch.cat((prefix,completion),dim=1)
    hidden=backbone.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,
                          return_dict=True).last_hidden_state[0,prefix.shape[1]-1:-1]
    head=backbone.get_output_embeddings()
    def block(h,y):
        return -F.cross_entropy(head(h).float(),y,reduction="sum")
    logps=[]
    for h,y in zip(hidden.split(64),completion[0].split(64),strict=True):
        logps.append(checkpoint(block,h,y,use_reentrant=False) if torch.is_grad_enabled() else block(h,y))
    return torch.stack(logps).sum()


def preference_loss(chosen,rejected,reference_chosen,reference_rejected,beta):
    import torch.nn.functional as F
    return -F.logsigmoid(beta*((chosen-rejected)-(reference_chosen-reference_rejected)))


def preference_data(folder,out,model,contract,max_length):
    import torch
    with (folder/"pairs.jsonl").open(encoding="utf8") as stream:
        pairs=list(map(json.loads,stream))
    for pair in pairs:
        prompt,chosen,rejected=(pair[k] for k in ("prefix","chosen","rejected"))
        # 정상 이력에는 가짜 오답을 만들지 않는다. DPO 입력의 기존 검증은 유지한다.
        normal=(contract.get("protocol")=="recovery_sft_v1" and contract["method"]=="chosen"
                and pair.get("kind")=="normal" and rejected==[])
        if not prompt or not chosen or (not rejected and not normal) or chosen==rejected or len(prompt)+max(len(chosen),len(rejected))>max_length:
            raise ValueError("Invalid/truncated preference pair "+pair["id"])
    if len({p["id"] for p in pairs})!=len(pairs) or len(pairs)!=100:
        raise ValueError("Expected 100 distinct, verified decision states")
    reference=[]
    if contract["method"]=="dpo":
        meta={"parent":contract["parent_sha256"],"pairs":contract["pairs_sha256"],"beta":contract["beta"],
              "calculation":"sum_completion_logp_with_frozen_restored_parent_v1"}
        cache=out/"reference.json"
        ordered=sorted(range(len(pairs)),key=lambda i:len(pairs[i]["prefix"])+max(len(pairs[i][k]) for k in ("chosen","rejected")),reverse=True)
        if cache.exists():
            saved=read(cache)
            if saved["meta"]!=meta or data_digest(saved["values"])!=saved["sha256"] or len(saved["values"])!=len(pairs):
                raise ValueError("Frozen reference log probabilities changed")
            reference=saved["values"]
        else:
            reference=[None]*len(pairs)
            model.eval()
            with torch.no_grad():
                for n,i in enumerate(ordered,1):
                    sequence=[torch.tensor([pairs[i][k]],device="cuda") for k in ("prefix","chosen","rejected")]
                    values=[float(completion_logp(model,sequence[0],tail)) for tail in sequence[1:]]
                    if not all(__import__("math").isfinite(v) for v in values):
                        raise ValueError("Nonfinite reference likelihood")
                    reference[i]=values
                    if n==8:
                        write(out/"preference-smoke.json",{"longest_pairs":8,"max_tokens":max(len(p["prefix"])+max(len(p[k]) for k in ("chosen","rejected")) for p in pairs),
                              "peak_memory_mib":torch.cuda.max_memory_allocated()/2**20,"input_truncation":False})
            write(cache,{"meta":meta,"values":reference,"sha256":data_digest(reference)})
        model.train()

    class DecisionData(torch.utils.data.Dataset):
        def __len__(self):
            return len(pairs)
        def __getitem__(self,index):
            pair=pairs[index]
            row={k:pair[k] for k in ("prefix","chosen","rejected")}
            # The pinned collator builds long tensors. Pass reference values by row index, without rounding.
            row["pair_index"]=index
            return row
    data=DecisionData()
    data.reference=reference
    return data


def preference_trainer(base,contract):
    class DecisionTrainer(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.model_accepts_loss_kwargs=False
        def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
            core=self.accelerator.unwrap_model(model)
            prompt=inputs["prefix"]
            pos=completion_logp(core,prompt,inputs["chosen"])
            if contract["method"]=="chosen":
                loss=-pos/inputs["chosen"].shape[1]
            else:
                neg=completion_logp(core,prompt,inputs["rejected"])
                old_pos,old_neg=self.train_dataset.reference[int(inputs["pair_index"].item())]
                loss=preference_loss(pos,neg,old_pos,old_neg,contract["beta"])
            return (loss,{"loss":loss}) if return_outputs else loss
    return DecisionTrainer
