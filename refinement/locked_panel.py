"""모델 선택에서 격리한 계측기 MCP 모의 패널. 앵커 실행을 봉인하고 최종 선정 후에만 비교한다."""
import argparse
import gzip
import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from shared import CFG, HOME, PROJECT, RUN, data_digest, digest, freeze, read, write
from common import round_dir, trial_dir
from curriculum import archive, packed

FOLDER=HOME/"final-holdout"
N=32
LABELS=("직렬","병렬","병렬 후 상세","조회 후 병렬")
STAGES = dict(zip(LABELS,(((0,),(1,)),((0,1),),((0,1),(2,)),((0,),(1,2)))))
SCORING = "locked_mcp_order_scope_parallel_v2"
LEGACY_RUNNER = "248dcd07a669fb772ad83657b8b1b22e5ee4c050fc7e00596f7468a06e72127c"
TOOLS=[{"name":"list_meters","description":"지정 작업실의 계측기 목록을 점검 순위대로 반환한다. 각 행은 meter_id와 다음 교정 예정일을 갖는다.",
        "parameters":{"type":"object","properties":{"lab":{"type":"string"}},"required":["lab"],"additionalProperties":False}},
       {"name":"read_calibration","description":"계측기 한 대의 교정 기록과 허용 오차를 반환한다.",
        "parameters":{"type":"object","properties":{"meter_id":{"type":"string"}},"required":["meter_id"],"additionalProperties":False}}]


def fixtures():
    # 가명 작업실·측정값은 평가 전용이다. 학습 원천·오답 교사·승격 함수는 이 파일을 읽지 않는다.
    groups=("분광","진동","압력","열전","전기","유량","질량","광학")
    cases=[]; database={}
    def add(name,args):return {"name":name,"arguments":args}
    for i in range(N):
        fam=i%4; batch=i//4
        labs=[f"{groups[batch]}-{i+1:02d}{k}" for k in ("가","나")]
        lists=[];details=[]
        for j,lab in enumerate(labs):
            rows=[{"meter_id":"M-"+data_digest([lab,x,"calibration-v1"])[:9],
                   "scheduled":f"2027-{(batch+x+j)%12+1:02d}-{x+10:02d}"} for x in range(3)]
            q=add("list_meters",{"lab":lab});database[data_digest(q)]={"rows":rows};lists.append(q)
            ds=[]
            for x,rec in enumerate(rows):
                a=add("read_calibration",{"meter_id":rec["meter_id"]})
                database[data_digest(a)]={"meter_id":rec["meter_id"],"deviation_um":(i+3*x+j)%17,
                                         "certificate":"KC-"+data_digest(a)[:7]};ds.append(a)
            details.append(ds)
        rank=batch%3;which=batch%2; names=("첫","두","세");rank_text=names[rank]
        if fam==0:
            question=f"{labs[0]} 작업실 목록을 확인하고 {rank_text} 번째 계측기의 교정기록을 조회해 주세요."
            wanted=[lists[0],details[0][rank]]
        elif fam==1:
            question=f"{labs[0]}와 {labs[1]}의 다음 교정 예정일을 작업실별 목록으로 확인하고 싶습니다."
            wanted=lists
        elif fam==2:
            question=f"{labs[0]}와 {labs[1]} 모두 점검 대상입니다. 두 목록을 확보한 뒤 {labs[which]}의 {rank_text} 번째 장비만 교정 기록을 확인해 주세요."
            wanted=[*lists,details[which][rank]]
        else:
            other=(rank+1)%3
            question=f"{labs[0]}의 점검 순위표를 받아 {rank_text} 번째와 {names[other]} 번째 장비의 교정 성적서를 각각 확인해 주세요."
            wanted=[lists[0],details[0][rank],details[0][other]]
        cases.append({"id":f"CAL-{i+1:03d}","family":LABELS[fam],"question":question,"required":wanted})
    return cases,database


def seal():
    from benchmark1500 import CASE_SHA,cases as dev
    from data import question
    from shared import SOURCE, records
    panel,db=fixtures()
    questions={question({"messages":[{"role":"user","content":c["question"]}]}) for c in panel}
    blocked={question(r) for r in records(SOURCE)}
    original=dev()
    blocked.update(question({"messages":[{"role":"user","content":c["question"]}]}) for c in original)
    if len(questions)!=N or questions&blocked or {t["name"] for t in TOOLS}&{t["name"] for c in original for t in c["tools"]}:
        raise ValueError("Held-out namespace or question overlap")
    values=dict(n=N,case_sha256=data_digest(panel),backend_sha256=data_digest(db),tools_sha256=data_digest(TOOLS),
        development_sha256=CASE_SHA,use="once after final selection; anchor predictions sealed before review",
        scope="synthetic calibration MCP",seed=42)
    legacy=FOLDER/"seal.json"
    if legacy.exists() and read(legacy)!={**values,"runner_sha256":LEGACY_RUNNER}:
        raise ValueError("Historical holdout seal changed")
    return freeze(FOLDER/"seal-v2.json",{**values,"scoring":SCORING,"runner_sha256":digest(Path(__file__)),
                                         "stages_sha256":data_digest(STAGES)})


def grade_decisions(case, turns, flags=()):
    required = [data_digest(c) for c in case["required"]]
    stages = STAGES[case["family"]]
    observed = {}
    errors = list(flags)
    stopped = bool(turns and turns[-1]["calls"] == [] and turns[-1]["finish"] == "stop")
    for t,decision in enumerate(turns):
        if decision["finish"] == "length":
            errors.append("length")
            break
        if not decision["calls"] and t != len(turns)-1:
            errors.append("action_after_stop")
        for c in decision["calls"]:
            key = data_digest(c)
            if key not in required:
                errors.append("outside_requested_scope")
            elif key in observed:
                errors.append("duplicate_requested_call")
            else:
                observed[key] = t
    covered = all(k in observed for k in required)
    # Each dependency must be complete before the next batch starts.
    for before,after in zip(stages,stages[1:]):
        for child in after:
            when = observed.get(required[child])
            if when is not None and any(observed.get(required[parent],when) >= when for parent in before):
                errors.append("dependency_order")
    functional = stopped and covered and not errors
    serial = any(len({observed[k] for i in stage if (k:=required[i]) in observed}) > 1 for stage in stages)
    return dict(correct=functional,structural_correct=functional and not serial,early=stopped and not covered,
                serialized_independent=serial,flags=list(dict.fromkeys(errors)))


def simulate(case,db,generate):
    # 인수 출처는 같은 병렬 배치 시작 시점까지 관측한 식별자만 허용한다.
    from protocol import prepare,append_step
    history=[{"role":"user","content":case["question"]}];known=set();flags=[];turns=[]
    for t in range(14):
        response=generate(prepare(history,TOOLS));raw=response["text"]
        try:
            value=json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
            calls=value["tool_calls"] if isinstance(value,dict) else value
            if not isinstance(calls,list):raise ValueError("list")
        except (ValueError,KeyError,TypeError):
            flags.append("format");break
        turns.append({"calls":calls,"finish":response["finish_reason"]})
        if response["finish_reason"]=="length":flags.append("length");break
        if not calls:break
        if sum(len(d["calls"]) for d in turns)>24:flags.append("call_budget");break
        outputs=[];new=set()
        for c in calls:
            key=data_digest(c)
            if not isinstance(c,dict) or key not in db:
                flags.append("unknown_call");break
            if c["name"]=="read_calibration" and c["arguments"]["meter_id"] not in known:
                flags.append("unobserved_identifier");break
            if c["name"]=="list_meters" and c["arguments"]["lab"] not in case["question"]:
                flags.append("unrequested_lab");break
            out=db[key];outputs.append(out);new.update(r["meter_id"] for r in out.get("rows",[]))
        if flags:break
        known.update(new);append_step(history,raw,calls,outputs,t)
    return dict(id=case["id"],family=case["family"],decisions=turns,**grade_decisions(case,turns,flags))


def run_client(role,sha):
    from benchmark1500 import ORIGINAL, query_api
    from transformers import AutoTokenizer
    import sys
    sys.path.insert(0,str(ORIGINAL))
    from protocol import prompt_text
    tok=AutoTokenizer.from_pretrained(CFG["base_model"],local_files_only=True);cases,db=fixtures()
    def generate(messages):
        ids=tok(prompt_text(tok,messages),add_special_tokens=False)["input_ids"]
        if len(ids)+3072>32768:return {"text":"","finish_reason":"length"}
        r=query_api("completions",{"model":"ktl-method-eval","prompt":ids,"temperature":0,"top_p":1,"seed":42,"max_tokens":3072})
        return r["choices"][0]
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(lambda c:simulate(c,db,generate),cases))
    if {r["id"] for r in rows}!={c["id"] for c in cases}:raise ValueError("Incomplete locked panel")
    path=FOLDER/(role+"-v2.jsonl.gz");archive(path,rows)
    freeze(FOLDER/(role+"-v2-receipt.json"),dict(sha=sha,seal=data_digest(read(FOLDER/"seal-v2.json")),output=digest(path),n=N))


def artifact(role):
    suffix = "" if (FOLDER/(role+"-receipt.json")).exists() else "-v2"
    return FOLDER/(role+suffix+".jsonl.gz"),FOLDER/(role+suffix+"-receipt.json"),FOLDER/("seal"+suffix+".json")


def replay_role(role,sha):
    path,receipt,sealed = artifact(role)
    panel,db = fixtures()
    original = read(sealed)
    if (original["case_sha256"]!=data_digest(panel) or original["backend_sha256"]!=data_digest(db)
            or original["tools_sha256"]!=data_digest(TOOLS) or read(receipt)!={"sha":sha,
                "seal":data_digest(original),"output":digest(path),"n":N}):
        raise ValueError("Unbound holdout archive")
    cases = {c["id"]:c for c in panel}
    results = {}
    with gzip.open(path,"rt",encoding="utf8") as stream:
        for row in map(json.loads,stream):
            uid=row["id"]; case=cases[uid]
            if uid in results or row["family"]!=case["family"]:
                raise ValueError("Duplicate holdout case or mismatched family")
            results[uid]={"family":case["family"],"recorded_correct":row["correct"],
                          **grade_decisions(case,row["decisions"],row["flags"])}
    if results.keys()!=cases.keys():
        raise ValueError("Incomplete holdout replay")
    return results


def score_model(role,m):
    from benchmark1500 import bind_job,serving,validate
    from experiment import command
    from machine import environment
    seal(); sha=m["adapter_sha256"];path,receipt,sealed=artifact(role)
    trial=trial_dir(round_dir(m["round"]),m["slot"])
    if not receipt.exists():
        job=bind_job(trial,sha);out=FOLDER/(role+"-runtime");out.mkdir(exist_ok=True)
        argv=[CFG["train_python"],"-B","-u",str(PROJECT/"src/benchmark1500.py"),"--export",str(trial),"--sha",sha]
        if command(argv,PROJECT/"runtime/policy-export/work",environment(CFG["gpu_uuids"],"policy-export"),out/"export.log").wait():
            raise RuntimeError("Locked panel export failed")
        with serving(job,out):
            cmd=[CFG["teacher_python"],"-B","-u",str(Path(__file__)),role,sha]
            if command(cmd,job,environment([],"policy-client"),out/"eval.log").wait():raise RuntimeError("Locked inference failed")
    if read(receipt)!={"sha":sha,"seal":data_digest(read(sealed)),"output":digest(path),"n":N}:
        raise ValueError("Changed sealed predictions")
    # 재기동 직후에도 소유권이 검증된 임시 BF16 내보내기를 정리한다. 공식 1,500문항은 재추론하지 않는다.
    validate(trial,sha,command)


def publish(champion):
    from paired import table
    anchor=read(FOLDER/"anchor-model.json")
    if champion["adapter_sha256"]==anchor["adapter_sha256"]:role="anchor"
    else:score_model("champion",champion);role="champion"
    a,b=replay_role("anchor",anchor["adapter_sha256"]),replay_role(role,champion["adapter_sha256"])
    comparisons={}
    for metric in ("correct","structural_correct"):
        left,right=({k:(r["family"],r[metric],r["early"],0) for k,r in cohort.items()} for cohort in (a,b))
        t=table(left,right,left)
        for key in ("post_complete_cases","post_complete_calls"):t.pop(key)
        comparisons[metric]=t
    seal()
    freeze(FOLDER/"comparison-v2.json",{"n":N,"scoring":SCORING,"anchor":anchor["adapter_sha256"],
           "champion":champion["adapter_sha256"],"paired":comparisons,"seal":data_digest(read(FOLDER/"seal-v2.json")),
           "used_for_promotion":False})


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("role",choices=("anchor","champion"));p.add_argument("sha")
    a=p.parse_args();run_client(a.role,a.sha)

