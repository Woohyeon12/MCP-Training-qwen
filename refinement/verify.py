# 원본 학습 풀에서 세 가지 편집 규칙을 시험하고 질문·마스크·토큰 길이의 보존을 점검하는 사전 검증기다.
"""Read-only real-corpus preflight. Synthetic edit choices here never feed training."""
import collections
import copy
import json
import re

from shared import CFG, DESIGN, RUN, SOURCE, digest, read, records, steps
from curriculum import apply_choices, choices_for, evidence_options, plan_of
from units import check_invariants, encoder, load_tokenizer


# 한 문항에 허용된 절차와 근거를 시험 적용하고 내용 보존 규칙에 맞는지 확인한다.
def exercise(row,slot):
    offer=choices_for(row,slot); goals=[]
    if offer:
        task=next(t for t in plan_of(row) if t["id"] in offer)
        anchor=re.search(r"[가-힣]{2,}",task["goal"])
        term=anchor.group(0)[:15] if anchor else task["tool"]
        key=next(iter(offer[task["id"]]))
        goals=[{"id":task["id"],"steps":[{"key":key,"anchor":term,"text":term+" 항목 "+offer[task["id"]][key]}]}]
    extra=list(evidence_options(row))[:1] if slot==23 else []
    new=apply_choices(row,{"goals":goals,"evidence_turns":extra},slot)
    check_invariants(row,new,slot)
    return new


# 5,000문항을 순회하며 세 편집안의 적용 범위를 세고, 구조별 표본을 다시 토큰화해 마스크·길이와 원본 질문 보호를 검사한다.
def main():
    ready=read(SOURCE/"data/READY.json")
    if digest(SOURCE/"delivery/train.messages.jsonl")!=ready["splits"]["train"]["source_sha256"]:
        raise ValueError("Source not bound")
    rows=read(SOURCE/"data/train.index.json")
    manifest=read(RUN/"provenance/policy1500/manifest.json")
    assert manifest["n"]==1500 and not any(manifest["overlap_with_training_pool"].values())
    counts=collections.Counter(); families=set(); tested=set(); seen=set()
    tot={s:0 for s in DESIGN["candidate_slots"]}
    tok=load_tokenizer(); encode=encoder()
    for row,meta in zip(records(SOURCE),rows,strict=True):
        assert row["id"]==meta["id"] and row["id"] not in seen
        seen.add(row["id"]); families.add(meta["graph_family"]); counts["episodes"]+=1
        counts["supervised_turns"]+=len(steps(row)); counts["masked_turns"]+=len(row["masked_assistant_indices"])
        for slot in DESIGN["candidate_slots"]:
            new=exercise(row,slot); tot[slot]+=int(new!=row)
            key=(meta["graph_family"],bool(row["masked_assistant_indices"]),slot)
            if key not in tested:
                ids,positive,masked,_=encode(tok,new)
                assert len(ids)<=32768 and len(positive)==len(steps(row)) and len(masked)==len(row["masked_assistant_indices"])
                tested.add(key)
        if counts["episodes"]==1:
            new=copy.deepcopy(row); new["messages"][1]["content"]+="!"
            try: check_invariants(row,new,21)
            except ValueError: pass
            else: raise AssertionError("An altered question was accepted")
            new=copy.deepcopy(row); i=row["supervised_message_indices"][0]; val=json.loads(new["messages"][i]["content"])
            val["tool_calls"].append({"name":"unexpected","arguments":{}})
            new["messages"][i]["content"]=json.dumps(val)
            try: check_invariants(row,new,22)
            except ValueError: pass
            else: raise AssertionError("An altered tool call was accepted")
    assert len(seen)==len(rows)==5000 and len(families)==4 and all(tot.values())
    print(json.dumps({"passed":True,"mode":"structural preflight only","source_sha256":ready["splits"]["train"]["source_sha256"],
          **counts,"strategies_checked":3,"eligible_example_edits":tot,"real_tokenizer_samples":len(tested),
          "benchmark_overlap":manifest["overlap_with_training_pool"]},ensure_ascii=False),flush=True)


if __name__=="__main__": main()
