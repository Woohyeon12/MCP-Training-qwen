"""공식 생성·검수 진입점과 재시도 가능한 문항별 작업 장부."""
import concurrent.futures
import json
from shared import CFG, PROJECT, data_digest, put, workspace
from decision_review import revision

def active(cycle):
    from transition_retry import reload_at_review_checkpoint
    reload_at_review_checkpoint(cycle)
    from qa_regenerate import configured
    if cycle in (2, 3) and not configured(cycle):
        raise RuntimeError("The independent training panel schedule is missing")
    return configured(cycle)


def parse_choice(choice,name):
    if choice.get("finish_reason")=="length":raise ValueError("응답이 잘렸습니다. 짧은 JSON 한 개를 제출하세요")
    msg=choice["message"];calls=msg.get("tool_calls") or []
    if calls:
        if len(calls)!=1 or calls[0]["function"]["name"]!=name:raise ValueError("요청된 JSON 객체 하나만 제출하세요")
        raw=calls[0]["function"]["arguments"]
    else:
        raw=msg.get("content") or ""
        if isinstance(raw,list):raw="".join(v.get("text","") for v in raw if isinstance(v,dict))
        raw=raw.strip()
        if raw.startswith("```") and raw.endswith("```"):raw=raw.partition("\n")[2][:-3].strip()
    result=json.loads(raw) if isinstance(raw,str) else raw
    if not isinstance(result,dict):raise ValueError("JSON 객체가 필요합니다")
    return result


class Rejected(RuntimeError):
    """검수 실패와 서버 장애를 구분해 같은 문항을 재생성한다."""


def fill(db,kind,jobs,work):
    """성공한 문항은 즉시 저장한다. 형식·판단 오류는 같은 ID로 다시 시도하고 통과 건수로 세지 않는다."""
    indexed={j["id"]:j for j in jobs}
    if len(indexed)!=len(jobs):raise ValueError("Duplicate authoring unit")
    db.execute("CREATE TABLE IF NOT EXISTS step_repairs(kind TEXT,id TEXT,tries INTEGER,feedback TEXT,PRIMARY KEY(kind,id))")
    for wave in range(3):
        done={i for i, in db.execute("SELECT id FROM units WHERE kind=?",(kind,))}
        if not done<=indexed.keys():raise ValueError("Foreign rows in the current step condition")
        remaining=set(indexed)-done
        if not remaining:break
        failed={i:(n,e) for i,n,e in db.execute("SELECT id,tries,feedback FROM step_repairs WHERE kind=?",(kind,))}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            pending={pool.submit(work,indexed[i],failed.get(i,(0,""))):i for i in sorted(remaining)}
            for fut in concurrent.futures.as_completed(pending):
                key=pending[fut]
                try:payload=fut.result()
                except Rejected as e:
                    with db:db.execute("INSERT OR REPLACE INTO step_repairs VALUES(?,?,?,?)",(kind,key,failed.get(key,(0,""))[0]+1,str(e)))
                else:put(db,kind,key,payload)
    result={i:json.loads(v) for i,v in db.execute("SELECT id,payload FROM units WHERE kind=?",(kind,))}
    if result.keys()!=indexed.keys():
        missing=sorted(indexed.keys()-result.keys())
        raise RuntimeError(f"{kind}: {len(result)}/{len(indexed)} approved; withheld from training. Unfinished IDs: {missing[:8]}")
    return result


def verify_archives(log, version, slot):
    from qa_regenerate import verify
    return verify(log, version, slot)


def generate(cycle, parent, version, slot, items):
    from experiment import command
    from machine import environment
    if not active(cycle):
        raise ValueError("Unscheduled whole-answer generation")
    argv = [CFG["teacher_python"], "-B", "-u", str(PROJECT/"refinement/qa_regenerate.py"),
            str(cycle), parent, version, str(slot)]
    if command(argv, workspace(cycle), environment([], "policy-client"), revision(cycle)/(version+"-author.log")).wait():
        raise RuntimeError("Complete QA authoring did not pass: " + version)
