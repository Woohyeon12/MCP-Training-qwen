"""Fit the verified feedback examples only, starting at the adapter that produced the reviews."""
import json
import math
import tempfile
from collections import Counter
from pathlib import Path

from common import CFG, ROOT, RUN, FEEDBACK_AREA, atomic_text, data_digest, digest, read, write
from curriculum import archive, packed
from shared import SOURCE, freeze, steps
from three_shot_data import (ANCHOR, AUTH, BASE, TARGET, accepted_path, originals, prompt_rules, stream, supervised_edit)
import review_patch as edit


PROTOCOL = "alpha_feedback_100_action_weight_2_v1"
HP = {"train_examples":100, "epochs":1, "learning_rate":0.00001}
DATA = FEEDBACK_AREA / "feedback100"
PINNED_DRIVER = "7ae4d6e8f9bd598ed3af2bb4cba9fa3864dd7354061c24cd4cf38b2b4b97f5dd"


def json_positions(text, wanted):
    """Find JSON value offsets by path, including when another field contains the same literal."""
    decoder = json.JSONDecoder()
    found = {}
    def skip(i):
        while i < len(text) and text[i].isspace():
            i += 1
        return i
    def walk(i, path):
        i = skip(i)
        start = i
        if text[i] in "[{":
            obj = text[i] == "{"
            end = "}" if obj else "]"
            i = skip(i+1)
            keys = set()
            while text[i] != end:
                key = len(keys)
                if obj:
                    key, i = decoder.raw_decode(text,i)
                    i = skip(i)
                    if not isinstance(key,str) or key in keys or text[i] != ":":
                        raise ValueError("Ambiguous JSON member")
                    i += 1
                keys.add(key)
                i = skip(walk(i, (*path,key)))
                if text[i] == end:
                    break
                if text[i] != ",":
                    raise ValueError("Malformed JSON separator")
                i = skip(i+1)
            i += 1
        else:
            _, i = decoder.raw_decode(text,i)
        if path in wanted:
            found[path] = (start,i)
        return i
    if skip(walk(0,())) != len(text) or set(found) != set(wanted):
        raise ValueError("Missing supervised action field")
    return found


def decision_ranges(row, target, contrast):
    history = steps(row)
    mi, note = history[target["turn"]-1]
    rid = target["requirement"]
    j = note["update"]["execute"].index(rid)
    call = note["tool_calls"][j]
    if {k:call[k] for k in ("name","arguments")} != contrast["gold"]:
        raise ValueError("Wrong action turn")
    witness = contrast["witness"]
    relation, field = witness["relation"], witness["field"]
    field_values = []
    negative = contrast["foil"]
    if relation == "target_choice":
        field_values = ["stock_code"]
    elif relation in ("foreign_field","unobserved","argument_source","argument"):
        field_values = [field]
    elif relation in ("scope_carry","repeated"):
        alt = negative["arguments"]
        field_values = sorted(k for k in set(alt) | set(call["arguments"]) if alt.get(k) != call["arguments"].get(k))
        if not field_values:
            raise ValueError("Counterexample has no differing argument")
    elif relation not in ("ready_stop","empty_independent","unfinished","independent","dependency"):
        raise ValueError("Unexpected feedback relation: "+relation)
    root = ("tool_calls",j)
    if field_values:
        paths = [(root+("arguments",k), "value") if k in call["arguments"] else
                 (root+("arguments",),"closing_delimiter") for k in field_values]
    else:
        paths = [(root+("name",),"value"), (("update","execute",j),"value")]
    locations = {mi:paths}
    if relation in ("ready_stop","empty_independent","unfinished","independent"):
        last, terminal = history[-1]
        if last <= mi or terminal["tool_calls"] or terminal["update"]["remaining"]:
            raise ValueError("A continue decision needs a genuine completion in the same trajectory")
        locations[last] = [(("tool_calls",),"value")]
    return locations


def weighted_spans(tok, row, payload, spans, locations):
    import struct
    msgs = row["messages"]
    opts = dict(tokenize=False, enable_thinking=False)
    text = tok.apply_chat_template(msgs, add_generation_prompt=False, **opts)
    encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    if struct.pack(f"<{len(ids)}i",*ids) != payload:
        raise ValueError("Weight mask tokenizer differs from fitted tokens")
    chosen = set()
    for mi, paths in locations.items():
        start,end = spans[row["supervised_message_indices"].index(mi)]
        prefix = tok.apply_chat_template(msgs[:mi], add_generation_prompt=True, **opts)
        content = msgs[mi]["content"]
        if not text.startswith(prefix+content):
            raise ValueError("Assistant payload moved in the public template")
        offsets = json_positions(content,{p for p,_ in paths})
        for p,mode in paths:
            a,b = offsets[p]
            if mode == "closing_delimiter":
                a = b-1
            elif content[a] == '"' and b-a > 2:
                a,b = a+1,b-1
            a += len(prefix); b += len(prefix)
            hits = [k for k,(u,v) in enumerate(encoded["offset_mapping"]) if u < b and v > a]
            if not hits or hits[0]<start or hits[-1]>=end:
                raise ValueError("Weighted action escaped its original supervised turn")
            chosen.update(hits)
    ranges = []
    for pos in sorted(chosen):
        if ranges and ranges[-1][1] == pos:
            ranges[-1][1] += 1
        else:
            ranges.append([pos,pos+1])
    if not ranges:
        raise ValueError("No feedback tokens")
    return ranges


def data_for(n):
    accepted_path(n)
    return DATA if n==TARGET else FEEDBACK_AREA/f"feedback{n}"


def smaller_cohort():
    """Keep the pilot's review mix and original row order when reducing its size."""
    pilot=stream(accepted_path(100))
    if len(pilot)!=100 or len({p["id"] for p in pilot})!=100:raise ValueError("Incomplete pilot")
    from collections import defaultdict
    groups=defaultdict(list)
    for p in pilot:groups[p["decision"]["review_id"]].append(p["id"])
    ranked=[]
    for key,ids in groups.items():
        ids.sort(key=lambda uid:data_digest([42,key,uid]))
        ranked.extend(((i+.5)/len(ids),data_digest([42,uid]),uid) for i,uid in enumerate(ids))
    chosen={v[-1] for v in sorted(ranked)[:50]}
    rows=[p for p in pilot if p["id"] in chosen];path=accepted_path(50)
    if path.exists():
        if stream(path)!=rows:raise ValueError("The stratified pilot subset changed")
    else:archive(path,rows)


def validate_bundle(folder, ledger=None, *, count=TARGET, expected_protocol=PROTOCOL):
    ledger = ledger or accepted_path(count)
    proof=read(folder/"audit.json")
    index=read(folder/"data/train.index.json")
    tx=folder/"data/train.i32"; messages=folder/"train.messages.jsonl"
    ids=[r["id"] for r in index]
    accepted=[r["id"] for r in stream(ledger)]
    ready=read(folder/"data/READY.json")
    if (len(set(ids))!=count or len(ids)!=count or ids!=accepted or proof["protocol"]!=expected_protocol
        or proof["ledger_sha256"]!=digest(ledger) or proof["ids_sha256"]!=data_digest(ids)
        or proof["messages_sha256"]!=digest(messages) or proof["ready_sha256"]!=digest(folder/"data/READY.json")
        or set(ready["splits"])!={"train"} or ready["splits"]["train"]["n"]!=count
        or ready["splits"]["train"]["index_sha256"]!=digest(folder/"data/train.index.json")
        or ready["splits"]["train"]["tokens_sha256"]!=digest(tx)):
        raise ValueError("Feedback-only training manifest mismatch")
    offset=0
    for row in index:
        if row["offset"]!=offset or not row["feedback_spans"]:
            raise ValueError("Missing training mask or noncompact data")
        offset+=row["length"]
    if tx.stat().st_size!=offset*4:
        raise ValueError("Training file has unindexed examples")
    return proof


def driver_text(source, variable_size=False):
    # Keep the original NF4/LoRA architecture and optimizer configuration. Refuse an unrecognized driver.
    edits = [
        ("from common import params_file\nHP = params_file(Path(os.environ['KTL_TRIAL_PARAMETERS']))",
         "from feedback_trainer import action_mask, restore_alpha, trainer_class\n"
         "CONTRACT=json.loads(Path(os.environ['KTL_FEEDBACK_CONTRACT']).read_text())\nHP=CONTRACT['parameters']"),
        ("for split in ('train','val'):", ("assert set(ready['splits'])=={'train'} and HP['train_examples'] in (50,100,150) and ready['splits']['train']['n']==HP['train_examples']" if variable_size
            else "assert set(ready['splits'])=={'train'} and HP['train_examples']==100")+"\n    for split in ('train',):"),
        ("    tokenizer=getattr(processor,'tokenizer',processor)",
         "    lineage=restore_alpha(model,CONTRACT)\n    save(OUT/'parent-restore.json',lineage)\n    tokenizer=getattr(processor,'tokenizer',processor)"),
        ("'attention_mask':[1]*len(ids),'labels':labels}", "'attention_mask':[1]*len(ids),'labels':labels,'feedback_mask':action_mask(r)}"),
        ("train=Data('train',A.smoke);val=Data('val')", "train=Data('train',A.smoke);val=None"),
        ("warmup_steps=0 if A.smoke else max(5,round(totalsteps*.05))", "warmup_steps=0 if A.smoke else 1"),
        ("'fresh_base':True", "'fresh_base':False,'feedback_contract':CONTRACT,'parent_restore':lineage"),
        ("trainer=Trainer(model=model", "trainer=trainer_class(Trainer)(model=model"),
    ]
    for old,new in edits:
        if source.count(old)!=1:
            raise ValueError("Pinned feedback driver integration point changed: "+old)
        source=source.replace(old,new)
    compile(source,"feedback_train.py","exec")
    return source


def fit(trial, hp=None):
    hp=HP if hp is None else hp
    from feedback_cycle import settings
    if hp not in settings().values():raise ValueError("Unscheduled feedback parameters")
    count=hp["train_examples"];folder=data_for(count)
    source=read(AUTH/"alpha-source.json"); proof=validate_bundle(folder,count=count)
    return fit_prepared(trial,hp,folder,proof,source,ANCHOR,PROTOCOL)


def fit_prepared(trial,hp,folder,proof,source,anchor,protocol,*,training_seed=42,method=None,beta=None):
    """Continue the verified parent with an already audited decision-token bundle."""
    from experiment import command
    from machine import cuda_idle, environment
    from retention import owned_path, seal_adapter
    count=hp["train_examples"]
    if proof["n"]!=count or digest(folder/"data/READY.json")!=proof["ready_sha256"]:
        raise ValueError("Prepared training cohort differs from its audit")
    parent=anchor/"fit/final_adapter"; manifest=read(anchor/"fit/adapter-manifest.json")
    if (parent.resolve(strict=True)!=Path(source["adapter"]).resolve(strict=True) or
        manifest["adapter_model.safetensors"]["sha256"]!=source["adapter_sha256"] or
        digest(parent/"adapter_model.safetensors")!=source["adapter_sha256"] or
        digest(parent/"adapter_config.json")!=manifest["adapter_config.json"]["sha256"]):
        raise ValueError("Reviewed alpha and starting weights differ")
    pinned=BASE/"provenance/ktl_train.py"
    if digest(pinned)!=PINNED_DRIVER:raise ValueError("Pinned trainer changed")
    driver=RUN/"provenance"/("feedback_train.py" if count==100 else "feedback_train_sizes.py")
    effective=driver_text(pinned.read_text(encoding="utf8"),variable_size=count!=100)
    if method is not None:
        from sequential_fit import campaign_driver
        if training_seed not in (42,43,44) or method not in ("weighted","chosen","dpo"):
            raise ValueError("Unregistered sequential training condition")
        driver=RUN/"provenance"/("sequential_weighted.py" if method=="weighted" else "sequential_preference.py")
        effective=campaign_driver(effective,method)
    elif training_seed!=42:
        raise ValueError("The historical training protocol uses seed 42")
    if driver.exists() and driver.read_text(encoding="utf8")!=effective:raise ValueError("Frozen feedback driver changed")
    if not driver.exists():atomic_text(driver,effective)
    contract={"protocol":protocol,"parent_adapter":str(parent),"parent_sha256":source["adapter_sha256"],
              "parent_config_sha256":manifest["adapter_config.json"]["sha256"],"parameters":hp,
              "optimizer":"new","effective_batch":8,"seed":training_seed,"warmup_steps":1,"weights":[1,2],
              "train_ids_sha256":proof["ids_sha256"],"ready_sha256":proof["ready_sha256"],
              "driver_sha256":digest(driver),"loss_sha256":digest(ROOT/"src/feedback_trainer.py")}
    if method is not None:
        contract.update(method=method,campaign_loss_sha256=digest(ROOT/"src/sequential_fit.py"))
        if method in ("chosen","dpo"):
            if digest(folder/"pairs.jsonl")!=proof["pairs_sha256"]:
                raise ValueError("Preference pair material changed")
            if method=="dpo" and beta not in (0.05,0.1,0.2):
                raise ValueError("Unregistered DPO coefficient")
            contract.update(pairs_sha256=proof["pairs_sha256"],weights=[1],beta=beta)
    out=owned_path(RUN,trial/"fit");path=owned_path(RUN,trial/"feedback-contract.json")
    if out.exists() and not path.is_file():raise ValueError("Existing fit has no feedback lineage")
    freeze(path,contract)
    state=out/"status.json"
    if not state.exists() or read(state).get("stage")!="completed":
        cuda_idle(CFG["gpu_indices"])
        env=environment(CFG["gpu_uuids"],"train")
        env.update(KTL_FEEDBACK_CONTRACT=str(path),KTL_DATA_ROOT=str(folder))
        args=[CFG["train_python"],"-B","-u",str(driver),"--out",str(out),"--epochs",str(hp["epochs"]),"--grad-accum","8"]
        if command(args,ROOT/"runtime/train/work",env,out/"train.log").wait():
            raise RuntimeError("Feedback fit failed; see "+str(out/"train.log"))
    state=read(state); actual=read(out/"run_config.json");restore=read(out/"parent-restore.json")
    if (state["stage"]!="completed" or state["step"]!=math.ceil(count/8)*hp["epochs"] or
        actual["fresh_base"] or actual["feedback_contract"]!=contract or actual["world_size"]!=1 or
        actual["data"]!=read(folder/"data/READY.json") or actual["parent_restore"]!=restore or
        restore["sha256"]!=source["adapter_sha256"] or restore["tensors_verified"]<1 or
        actual["training_arguments"]["learning_rate"]!=hp["learning_rate"] or actual["training_arguments"]["seed"]!=training_seed or
        digest(parent/"adapter_model.safetensors")!=source["adapter_sha256"]):
        raise ValueError("Fitted run does not match the selected feedback cohort or its parent")
    saved=seal_adapter(out/"final_adapter");freeze(out/"adapter-manifest.json",saved)
    sha=saved["adapter_model.safetensors"]["sha256"]
    if sha==source["adapter_sha256"]:raise ValueError("Feedback training did not change the adapter")
    return state,sha


def prepare(engine,count=TARGET):
    from benchmark1500 import cases
    from data import question
    from units import encoder

    destination=data_for(count); ledger=accepted_path(count)
    if destination.exists():
        return validate_bundle(destination,count=count)
    if count==50:smaller_cohort()
    rules=prompt_rules(False); order,index,rows=originals(); enc=encoder()
    original_split=read(SOURCE/"data/READY.json")["splits"]["train"]
    if (digest(SOURCE/"data/train.index.json")!=original_split["index_sha256"] or
            digest(SOURCE/"data/train.i32")!=original_split["tokens_sha256"]):
        raise ValueError("The original training tokens or labels changed")
    entries=stream(ledger); ids=[p["id"] for p in entries]; chosen=set(ids)
    if len(entries)!=count or len(chosen)!=count or ids!=[u for u in order if u in chosen]:
        raise ValueError("The fitted cohort must contain exactly the requested number of distinct approved originals")
    panel=cases(); test_ids={c["id"] for c in panel}
    test_questions={question({"messages":[{"role":"user","content":c["question"]}]}) for c in panel}
    if chosen & test_ids or any(question(rows[u]) in test_questions for u in ids):
        raise ValueError("Evaluation data entered the fit set")
    hist=[]; size=0; extra=0; topics=Counter();bank=edit.eligible_bank(rules)
    with tempfile.TemporaryDirectory(dir=RUN) as tmp, (SOURCE/"data/train.i32").open("rb") as original:
        folder=Path(tmp)/"ready"; d=folder/"data"; d.mkdir(parents=True)
        with (d/"train.i32").open("wb") as tokens, (folder/"train.messages.jsonl").open("wb") as messages:
            for p in entries:
                uid=p["id"]; base=p["base"]; dec=p["decision"]; row=rows[uid]
                item={"id":uid,"row":row,"source_sha256":data_digest(row)}
                if base.get("writing_contract")!=edit.PUBLIC_CONTRACT or dec["status"]!="approved":
                    raise ValueError("Unreviewed feedback example: "+uid)
                edit.check_case(item,base,rules,archived=dec,kind=p["kind"])
                updated,payload,spans,_=supervised_edit(engine,enc,original,item,index[uid],base,dec)
                if data_digest(updated)!=p["edited_sha256"] or row==updated:
                    raise ValueError("Feedback edit did not reproduce")
                case,review,contrast=edit.select_target(item,base,bank)
                if case["target"]!=dec["target"] or review!=dec["review_id"]:
                    raise ValueError("Reviewed decision and selected action differ")
                locations=decision_ranges(updated,case["target"],contrast)
                wr=weighted_spans(engine.TOK,updated,payload,spans,locations)
                hist.append({"id":uid,"offset":size,"length":len(payload)//4,"label_spans":spans,
                    "feedback_spans":wr,"review":review,"action_turn":case["target"]["turn"],
                    "requirement":case["target"]["requirement"],"contrast_sha256":data_digest(contrast)})
                tokens.write(payload); messages.write((packed(updated)+"\n").encode())
                size+=len(payload)//4;extra+=sum(b-a for a,b in wr);topics[review]+=1
        write(d/"train.index.json",hist)
        write(d/"READY.json",{"max_length":read(SOURCE/"data/READY.json")["max_length"],"splits":{"train":{
            "n":count,"tokens":size,"index_sha256":digest(d/"train.index.json"),"tokens_sha256":digest(d/"train.i32")}}})
        write(folder/"audit.json",{"protocol":PROTOCOL,"n":count,"original_pool":len(order),"other_originals_fitted":0,
            "evaluation_examples_fitted":0,"question_calls_arguments_results_updates_termination_unchanged":count,
            "weighted_tokens":extra,"ordinary_weight":1,"feedback_weight":2,"by_review":dict(topics),
            "ids_sha256":data_digest(ids),"messages_sha256":digest(folder/"train.messages.jsonl"),
            "ready_sha256":digest(d/"READY.json"),"ledger_sha256":digest(ledger)})
        proof=validate_bundle(folder,ledger,count=count)
        if count!=100:verify_nested(folder,count)
        folder.rename(destination)
    return proof


def verify_nested(folder,count):
    """Every shared row must contain exactly the same messages, tokens and action weights."""
    def fingerprints(bundle):
        index=read(bundle/"data/train.index.json");out={}
        with (bundle/"data/train.i32").open("rb") as f,(bundle/"train.messages.jsonl").open("rb") as m:
            import hashlib
            for row,line in zip(index,m,strict=True):
                tokens=f.read(4*row["length"])
                if len(tokens)!=4*row["length"] or json.loads(line)["id"]!=row["id"]:raise ValueError("Broken common row")
                out[row["id"]]=(hashlib.sha256(line+tokens).hexdigest(), {k:v for k,v in row.items() if k!="offset"})
        return out
    pilot=fingerprints(DATA);other=fingerprints(folder)
    small,large=(other,pilot) if count<100 else (pilot,other)
    shared=[k for k in large if k in small]
    if shared!=list(small) or any(small[k]!=large[k] for k in shared):
        raise ValueError("Feedback size comparison changed shared training rows")
