"""Re-ask OSS to give complete evidence for an already validated tool choice. No second model, no gold fallback."""
import json
import os
import tempfile
from pathlib import Path

from common import RUN,CFG,data_digest,read,utc,write
from curriculum import packed,obj,arr,STR
from balanced_teacher import load_item,VERSION
from error_correction import SYSTEM,Skip,validate_answer,encode,verify_repair,require
from error_mining import ledger,eligible,unpack
from qa_regenerate import ask
from sequential_data import initial_parent
from step_curriculum import Rejected
from train_replay import load_engine
from contextlib import closing

EXAMPLE=({"input":{"turn":4,"completed":["r1","r2","r3"],"new_observed_evidence":[
 {"requirement":"r3","call_id":"t2_0","pointer":"/rows"}],
 "observed_options":[{"field":"key","value":"K2","evidence":{"requirement":"r3","call_id":"t2_0","pointer":"/rows/1/key"}}],
 "ready_arguments":{"r4":{"key":"[관측값 선택]"}},"visible":"두 번째 자료의 식별자로 lookup 상세를 확인한다."},
 "output":{"update":{"done":["r1","r2","r3"],"remaining":["r4"],"execute":["r4"],
 "evidence":[{"requirement":"r3","call_id":"t2_0","pointer":"/rows"},{"requirement":"r3","call_id":"t2_0","pointer":"/rows/1/key"}]},
 "tool_calls":[{"name":"lookup","arguments":{"key":"K2"}}]}},)


def proof_of_choice(previous,item):
    # Accept no hand-entered or implicit solution. Match the preserved validated OSS call in the failed receipt.
    v=previous["failure"]
    return "호출은 검증됐습니다" in v and ("검증된 호출 "+packed(item["spec"]["calls"])).replace('"','\\"') in v


def retry(engine,item,old):
    require(proof_of_choice(old,item),"previously verified teacher selection not found verbatim")
    spec=item["spec"]
    require(len(spec["calls"])==1 and len(spec["argument_links"])==1,"need a single selected document")
    require(item["turn"]>0,"unexpected first decision")
    src=spec["argument_links"][0]
    # The retried output is still generated in full. The already validated call ID and its observed source are pinned.
    # Only a successful, complete response to this second request is stored. Every received response is replayed.
    ev=spec["update"]["evidence"]
    require(len(src)==1 and src[0] not in ev,"nonunique document source")
    es=ev+src
    def allowed(vals):
        return {"type":"string","enum":list(dict.fromkeys(vals))}
    def evschema(e):
        return obj({k:allowed([v]) for k,v in e.items()})
    def field(k):
        values=spec["update"][k]
        return dict(arr(allowed(values) if values else STR),minItems=len(values),maxItems=len(values))
    update=obj({"done":field("done"),"remaining":field("remaining"),"execute":field("execute"),
                "evidence":dict(arr({"anyOf":[evschema(e) for e in es]}),minItems=len(es),maxItems=len(es))})
    call=spec["calls"][0]
    require(all(isinstance(v,str) for v in call["arguments"].values()),"document ID only")
    call_schema=obj({"name":allowed([call["name"]]),"arguments":obj({k:allowed([v]) for k,v in call["arguments"].items()})})
    schema=obj({"update":update,"tool_calls":dict(arr(call_schema),minItems=1,maxItems=1)})
    def verify(a):
        try:validate_answer(item,a)
        except Skip as ex:raise Skip("두 종류의 근거를 구분하여 한 번씩만 포함하세요. "+packed(es)) from ex
        verify_repair(engine,item["case"],item["trace"],item["turn"],a,spec)
    system=item.get("generator_system",SYSTEM)
    answer,receipt=ask(system,item["material"],"complete_selected_document_evidence",verify,
                       data_digest(["reuse-oss-only",item["id"],old,system,item["material"]]),budget=1650,
                       output_schema=schema,examples=EXAMPLE)
    record={"answer":answer,"receipt":receipt,"editor":VERSION,"previous_rejection":old,
            "repair":"confirmed_oss_call_and_observed_pointer_constraints","schema":schema}
    if "review_proof" in item:
        record["feedback"]=item["review_proof"]
    encode(engine,item,record)
    return record


def run():
    if RUN.name!="alpha-balanced-turn-100" or read(RUN/"control.json")["stage"]!="oss_correction":
        return
    with closing(ledger()) as db,tempfile.TemporaryDirectory(dir=RUN) as tmp:
        db.execute("PRAGMA busy_timeout=120000")
        db.execute("CREATE TABLE IF NOT EXISTS evidence_retries(uid TEXT PRIMARY KEY,verdict TEXT,details TEXT)")
        pool=eligible();parent=initial_parent()
        targets=db.execute("""SELECT a.uid,a.payload,d.family,d.turn,d.detail,s.raw,s.reference
                    FROM approval a JOIN diagnosis d USING(uid) JOIN sources s USING(uid)
                    LEFT JOIN evidence_retries e USING(uid) WHERE a.valid=0 AND d.valid=1 AND d.family='document'
                    AND e.uid IS NULL AND a.payload LIKE '%호출은 검증됐습니다%' ORDER BY d.turn DESC""").fetchall()
        if not targets:return
        engine=load_engine(Path(tmp),save_episode_files=False);engine.backend.data()
        for uid,original,f,t,dt,raw,ref in targets:
            if read(RUN/"control.json")["stage"]!="oss_correction":break
            if raw is not None:pool[uid]=unpack(raw,ref)
            info={"id":uid,"family":f,"turn":t,"dependency":json.loads(dt)["dependency"],"detail":json.loads(dt)}
            try:
                item=load_item(engine,db,pool,parent,info)
                record=retry(engine,item,json.loads(original))
                verdict="approved";detail=record["receipt"]["response_id"]
            except (Rejected,Skip) as ex:
                verdict="excluded";detail=str(ex)[:600]
            if read(RUN/"control.json")["stage"]!="oss_correction":break
            with db:
                db.execute("INSERT INTO evidence_retries VALUES(?,?,?)",(uid,verdict,detail))
                if verdict=="approved":
                    count=db.execute("UPDATE approval SET valid=1,payload=? WHERE uid=? AND valid=0 AND payload=?",
                                    (packed(record),uid,original)).rowcount
                    require(count==1,"prior review changed")
            print(uid,verdict,detail[:100],flush=True)


if __name__=="__main__":run()
