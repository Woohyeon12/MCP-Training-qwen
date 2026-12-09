"""Reproduce all selected decisions from recorded alpha text. Never write to the sample store."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from common import RUN, read, data_digest, digest
from decision_data import db_read, RECOVERY
from error_mining import unpack
from shared import freeze
from rules import require, PENALTY
import rollouts


def replay_selected(engine,data):
    counts,ok,penalized=Counter(),Counter(),Counter()
    aligned=0
    with db_read(RECOVERY/"mining.sqlite") as db:
        for item in data:
            rec=db.execute("select trace,sha from episodes where uid=?",(item["id"],)).fetchone()
            tr=unpack(*rec)
            require(data_digest(tr)==item["trace_sha256"],"Changed training episode")
            d=tr["decisions"][item["pivot"]]
            def recorded(ids,s):
                act=engine.TOK.encode(d["text"],add_special_tokens=False)
                return ({k:d[k] for k in ("text","prompt_tokens","completion_tokens","finish_reason")},
                        dict(prompt=ids,action=act))
            with patch.object(rollouts,"request",recorded):
                z=rollouts.sample(engine,item,0)
            k=item["kind"]
            counts[item["role"]]+=1
            if k in PENALTY:
                require(z["issues"]==item["violations"] and z["scores"][k]<0 and
                        not any(v>0 for v in z["scores"].values()) and z["fields"].get(k),
                        "Unverified constraint at "+item["id"])
                penalized[k]+=1
                aligned+=int(z.get("localized",False))
            if item["role"]=="control":
                require(not z["issues"] and z["scores"].get("stop")==1,"Penalty on valid control")
                ok[k]+=1
    info=read(RUN/"selection.json")
    require(counts==dict(control=100,error=100) and dict(ok)==info["control_types"] and
            dict(penalized)==info["validated_counterfactuals"],"Selection verification failed")
    return freeze(RUN/"verified-rewards.json",dict(replayed=dict(counts),control_decisions=dict(ok),
        actual_violations=dict(penalized),localized=aligned,selection=digest(RUN/"selection.json"),
        method="replayed alpha; no GPU; no train logits stored",rollouts=digest(Path(rollouts.__file__))))
