"""Matched GRPO from one frozen alpha. The terminal choice is a two-option
conditional policy; every free-form sampled field uses its true vLLM log p.
"""
import argparse
import gzip
import json
import math
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from common import CFG, RUN, digest, read, utc, write
from decision_rewards import ARMS, VERSION, credit, expected_weight
from process_grpo import build_model, clipped_loss, token_logps
from process_rewards import HP, require

ANCHOR_KL = 1.0
BRANCH_WEIGHT = .25
STEPS = 10


def focused_logits(model,record,device="cuda"):
    """Only the chosen first-difference token, or exact KL at verified public fields."""
    import torch
    prompt = record["prompt"]
    action = record.get("action",[])
    positions = record.get("positions",[0])
    require(prompt and positions and min(positions)>=0 and
            (max(positions)<len(action) if action else positions==[0])
            and len(prompt)+len(action)<=HP["context"],"Invalid causal logit positions")
    seq = torch.tensor([prompt+action],dtype=torch.long,device=device)
    core = model.get_base_model()
    states = core.model(input_ids=seq,attention_mask=torch.ones_like(seq),use_cache=False,
                        return_dict=True).last_hidden_state[0]
    at = torch.tensor(positions,dtype=torch.long,device=device)+len(prompt)-1
    logits = core.get_output_embeddings()(states.index_select(0,at)).float()
    if "options" in record:
        require(len(set(record["options"]))==2 and not action,"Ambiguous conditional branch")
        return logits[0,record["options"]]/HP["temperature"]
    return logits


def forward_kl(current,ref):
    """Full-vocabulary KL(alpha || current), not a reward on one greedy token."""
    import torch
    a = ref.detach().log_softmax(-1)
    return (a.exp()*(a-current.log_softmax(-1))).sum(-1).mean().clamp_min(0.)


def branch_loss(logits,old):
    """Exact expectation over the two-way GRPO group, including all-same draws.
    Uses the frozen, conditional actor distribution, never assigns invented log p.
    """
    import torch
    previous = old.detach().log_softmax(-1)
    ratio = (logits.log_softmax(-1)-previous).clamp(-20,20).exp()
    p = previous[0].exp()
    coeff = expected_weight(p,HP["group_size"])
    win = ratio[0].clamp(max=1+HP["clip"])
    lose = ratio[1].clamp(min=1-HP["clip"])
    return coeff*(lose-win) + HP["kl_beta"]*forward_kl(logits,old)


def local_loss(current,ref,draw,adv,counts):
    import torch
    old = torch.as_tensor(draw["sample"]["behavior"],device=current.device,dtype=torch.float32)
    require(len(current)==len(old) and torch.isfinite(old).all() and old.max()<=1e-4,"Bad behavior probabilities")
    loss = 0.
    active = set()
    for axis,weight in adv.items():
        idx = draw["fields"][axis]
        ls,_,_ = clipped_loss(current[idx],old[idx],ref[idx],weight)
        # Each axis gets one group mean, independent of argument text length.
        loss = loss+ls.mean()/counts[axis]
        active.update(idx)
    ratio = (current[sorted(active)].detach()-old[sorted(active)]).clamp(-20,20).exp()
    return loss,int(((ratio-1.).abs()>HP["clip"]).sum()),len(active)


def workload(data,samples,arm):
    require(arm in ARMS and len(data["errors"])==len(samples)==50 and
            len(data["controls"])==30 and len(data["pairs"])==20,"Wrong matched cohort")
    units = []
    for b in range(STEPS):
        jobs = []
        for i in range(5*b,5*b+5):
            item,group = data["errors"][i],samples[i]
            require(all(d["id"]==item["id"] and d["sample"]["prompt"]==item["prompt"] for d in group)
                    and len({d["seed"] for d in group})==len(group),"Misaligned sampled states")
            weights = credit(group)
            counts = Counter(k for w in weights for k in w)
            for d,w in zip(group,weights,strict=True):
                if w:
                    jobs.append(dict(task="field",data=d["sample"],draw=d,weights=w,counts=counts,scale=1/5))
            jobs.append(dict(task="error",data=item["correction"],scale=BRANCH_WEIGHT/5))
        if arm in ("C","D"):
            for pair in data["pairs"][2*b:2*b+2]:
                require(pair["before"]!=pair["after"] and pair["turns"][0]+1==pair["turns"][1] and
                        [x["kind"] for x in pair["checks"]]==["issue_call","stop"],"Unpaired stop")
                for x in pair["checks"]:
                    jobs.append(dict(task="pair",data=x,scale=BRANCH_WEIGHT/4))
        if arm=="D":
            for x in data["controls"][b*3:b*3+3]:
                jobs.append(dict(task="anchor",data=x,scale=ANCHOR_KL/3))
        units.append(jobs)
    return units


def forward(model,job,device):
    with (autocast() if device=="cuda" else nullcontext()):
        if job["task"]=="field":
            return token_logps(model,job["data"],HP["temperature"],device)
        return focused_logits(model,job["data"],device)


def autocast():
    import torch
    return torch.autocast("cuda",dtype=torch.bfloat16)


def step(model,opt,params,jobs,device="cuda"):
    import torch
    opt.zero_grad(set_to_none=True)
    sums = Counter()
    total = 0.
    clipped = used = 0
    for job in jobs:
        task = job["task"]
        ref = job["ref"].to(device)
        current = forward(model,job,device)
        if task=="field":
            loss,n,m = local_loss(current,ref,job["draw"],job["weights"],job["counts"])
            used+=m
            clipped+=n
        elif task=="anchor":
            loss = forward_kl(current,ref)
            sums["anchor_kl"]+=float(loss.detach())/3
        else:
            loss = branch_loss(current,ref)
        scaled = loss*job["scale"]
        require(torch.isfinite(scaled).item(),"Nonfinite GRPO loss")
        scaled.backward()
        sums[task]+=1
        total+=float(scaled.detach())
        del current,ref,scaled,loss
    ratio = clipped/max(used,1)
    require(ratio<=HP["max_clip_fraction"],"Sampled policy drift above limit")
    grad = float(torch.nn.utils.clip_grad_norm_(params,HP["grad_clip"],error_if_nonfinite=True))
    require(math.isfinite(grad) and grad>0,"No usable gradient")
    opt.step()
    opt.zero_grad(set_to_none=True)
    return dict(loss=total,grad_norm=grad,clip_fraction=ratio,field_tokens=used,**sums)


def train(arm):
    from machine import verify_docker_gpu
    verify_docker_gpu()
    require(RUN.name=="alpha-grpo-decision" and arm in ARMS and CFG["gpu_indices"]==[2],"Wrong training run")
    trial = RUN/f"round-{ARMS.index(arm)+1:02d}/trials/01"
    out = trial/"fit"
    c = read(trial/"contract.json")
    require(c["protocol"]==VERSION and c["arm"]==arm and c["hp"]==HP and c["steps"]==STEPS and
            c["driver"]==digest(Path(__file__)) and c["experiment"]==digest(RUN/"experiment.json") and
            c["states"]==digest(RUN/"states.json.gz") and c["samples"]==digest(RUN/"draws.json.gz") and
            read(RUN/"experiment.json")["alpha"]["adapter_sha256"]==c["alpha"]["parent_sha256"],
            "Mismatched arm/actor or data")
    def report(stage,**fields):
        write(out/"status.json",dict(arm=arm,stage=stage,updated=utc(),**fields))
    def unpack(path):
        return json.loads(gzip.decompress(path.read_bytes()))
    batches = workload(unpack(RUN/"states.json.gz"),unpack(RUN/"draws.json.gz"),arm)
    report("loading_nf4")
    model,tok = build_model()
    import torch
    from feedback_trainer import restore_alpha
    from retention import seal_adapter
    require(torch.cuda.device_count()==1,"Expected assigned GPU only")
    alpha = restore_alpha(model,c["alpha"])
    write(out/"parent-restore.json",alpha)
    model.eval()
    jobs = [task for batch in batches for task in batch]
    with torch.no_grad():
        for i,job in enumerate(jobs):
            if i%10==0:
                report("reference_logps",done=i,total=len(jobs))
            job["ref"] = forward(model,job,"cuda").detach().cpu()
            require(torch.isfinite(job["ref"]).all(),"Bad alpha log probabilities")
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    require(params and all(p.dtype==torch.float32 for p in params),"Expected FP32 LoRA")
    opt = torch.optim.AdamW(params,lr=HP["learning_rate"],weight_decay=0.,foreach=False)
    metrics = []
    for i,batch in enumerate(batches):
        report("policy_gradient",step=i,total=STEPS,jobs=len(batch))
        metrics.append(step(model,opt,params,batch))
        write(out/"updates.json",metrics)
        for j in batch:
            j.pop("ref")
    require(sum(v["error"] for v in metrics)==50 and sum(v.get("pair",0) for v in metrics)==(0 if arm=="B" else 40)
            and sum(v.get("anchor",0) for v in metrics)==(30 if arm=="D" else 0),"Training coverage mismatch")
    report("saving",step=STEPS)
    require(all(torch.isfinite(p).all().item() for p in params),"Nonfinite adapters")
    dest = out/"final_adapter"
    model.save_pretrained(str(dest),safe_serialization=True,save_embedding_layers=False)
    tok.save_pretrained(str(dest))
    manifest = seal_adapter(dest)
    sha = manifest["adapter_model.safetensors"]["sha256"]
    require(sha!=alpha["sha256"],"Unchanged policy")
    write(out/"adapter-manifest.json",manifest)
    report("completed",step=STEPS,adapter=str(dest),sha256=sha,parent=alpha["sha256"],
           contract=digest(trial/"contract.json"),peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
           metrics=metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=ARMS,required=True)
    train(p.parse_args().arm)
