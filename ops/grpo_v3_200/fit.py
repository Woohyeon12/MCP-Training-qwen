"""One true 200-question GRPO update. Backpropagate one trajectory at a time."""
from collections import Counter
from pathlib import Path
import gzip,json,math

from common import CFG, RUN, ROOT, digest, read, utc, write
from decision_grpo import forward, local_loss, branch_loss
from process_grpo import build_model
from rules import VERSION, CONFIG, PENALTY, credit, require

TRIAL=RUN/"round-01/trials/01"


def workload(items,samples):
    require(len(items)==len(samples)==CONFIG["questions_per_batch"]==200 and
            len({x["id"] for x in items})==200 and
            Counter(x["role"] for x in items)==dict(control=100,error=100),"Mixed batch size mismatch")
    jobs=[]
    for i,(item,draws) in enumerate(zip(items,samples,strict=True)):
        require(len(draws) in CONFIG["tiers"] and len({d["seed"] for d in draws})==len(draws)
                and all(d["id"]==item["id"] and d["turn"]==item["pivot"] and
                        d["sample"]["prompt"]==item["prompt"] for d in draws),"Misaligned states")
        weights=credit(draws)
        counts=Counter(k for a in weights for k in a)
        for d,w in zip(draws,weights,strict=True):
            if w:
                jobs.append(dict(task="field",data=d["sample"],draw=d,weights=w,counts=counts,scale=1/200,
                                 id=item["id"],role=item["role"]))
        # A contrast is a second view of ONE question. It never inflates the denominator.
        # Both controls and errors have an active preference even if all sampled siblings tied.
        check=item["check"]
        w=CONFIG["contrast_weight"]
        if item["kind"] in PENALTY:
            require(check["kind"]==item["kind"]==check["audit"]["fault"], "Unverified guard")
            w=PENALTY[item["kind"]]
        jobs.append(dict(task="contrast",data=check,scale=w/200,id=item["id"],role=item["role"]))
    require(len({j["id"] for j in jobs if j["task"]=="contrast"})==200 and
            any(j["task"]=="field" for j in jobs),"Missing live GRPO or retention signal")
    return jobs


def update(model,opt,params,jobs,report,device="cuda",run_forward=forward):
    """All gradients share the exact same alpha. No parameter update between microbatches.
    The reference at this single update equals the detached current policy (LoRA dropout 0).
    Rollout importance ratios always use vLLM's recorded behavior log probabilities.
    """
    import torch
    opt.zero_grad(set_to_none=True)
    counts=Counter()
    types=Counter()
    nclip=ntokens=0
    total=0.
    for i,job in enumerate(jobs):
        if i%10==0:
            report("accumulating_gradients",done=i,jobs=len(jobs),questions=counts["contrast"],updates=0)
        logits=run_forward(model,job,device)
        ref=logits.detach()
        if job["task"]=="field":
            loss,n,m=local_loss(logits,ref,job["draw"],job["weights"],job["counts"])
            nclip+=n
            ntokens+=m
        else:
            loss=branch_loss(logits,ref)
            types[job["data"]["kind"]]+=1
        scaled=job["scale"]*loss
        require(torch.isfinite(scaled).item(),"Nonfinite GRPO loss")
        scaled.backward()
        counts[job["task"]]+=1
        counts[job["role"]+"_"+job["task"]]+=1
        total+=float(scaled.detach())
        del scaled,loss,logits,ref
    require(counts["control_contrast"]==counts["error_contrast"]==100 and
            all(types[k] for k in PENALTY),"Incomplete 200-question update")
    ratio=nclip/max(ntokens,1)
    require(ntokens and ratio<=CONFIG["max_clip_fraction"],"No valid tokens or excessive policy drift")
    grad=float(torch.nn.utils.clip_grad_norm_(params,CONFIG["grad_clip"],error_if_nonfinite=True))
    require(math.isfinite(grad) and grad>0,"No gradient")
    opt.step()
    opt.zero_grad(set_to_none=True)
    return dict(loss=total,grad_norm=grad,clip_fraction=ratio,field_tokens=ntokens,
                conditional_types=dict(types),unique_questions=200,optimizer_steps=1,**counts)


def train():
    from machine import verify_docker_gpu
    verify_docker_gpu()
    require(RUN==ROOT/"runs/alpha-grpo-v3-200" and CFG["gpu_indices"]==[2],"Wrong trainer environment")
    out=TRIAL/"fit"
    c=read(TRIAL/"contract.json")
    require(c["protocol"]==VERSION and c["hp"]==CONFIG and c["driver"]==digest(Path(__file__)) and
            c["experiment"]==digest(RUN/"experiment.json") and c["states"]==digest(RUN/"states.json.gz")
            and c["samples"]==digest(RUN/"draws.json.gz") and
            c["alpha"]["parent_sha256"]==read(RUN/"experiment.json")["alpha"]["adapter_sha256"],
            "Changed training inputs")
    def report(stage,**kw):
        write(out/"status.json",dict(stage=stage,updated=utc(),**kw))
    def unpack(p):
        return json.loads(gzip.decompress((RUN/p).read_bytes()))
    jobs=workload(unpack("states.json.gz"),unpack("draws.json.gz"))
    report("loading_nf4",jobs=len(jobs))
    model,tok=build_model()
    import torch
    from feedback_trainer import restore_alpha
    from retention import seal_adapter
    require(torch.cuda.device_count()==1,"Expected only GPU 2")
    alpha=restore_alpha(model,c["alpha"])
    write(out/"parent-restore.json",alpha)
    model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    require(params and all(p.dtype==torch.float32 for p in params),"Expected FP32 adapter parameters")
    opt=torch.optim.AdamW(params,lr=CONFIG["learning_rate"],weight_decay=0.,foreach=False)
    metrics=update(model,opt,params,jobs,report)
    write(out/"updates.json",[metrics])
    report("saving",step=1)
    require(all(torch.isfinite(p).all().item() for p in params),"Nonfinite adapter")
    dest=out/"final_adapter"
    model.save_pretrained(str(dest),safe_serialization=True,save_embedding_layers=False)
    tok.save_pretrained(str(dest))
    manifest=seal_adapter(dest)
    sha=manifest["adapter_model.safetensors"]["sha256"]
    require(sha!=alpha["sha256"],"Policy unchanged")
    write(out/"adapter-manifest.json",manifest)
    report("completed",step=1,adapter=str(dest),sha256=sha,parent=alpha["sha256"],
           contract=digest(TRIAL/"contract.json"),peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
           metrics=metrics)


if __name__=="__main__":
    train()
