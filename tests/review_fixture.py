"""Synthetic two-step lookup for the review and archive regression tests."""

import json

import review_patch as edit
from shared import data_digest


def source():
    def message(role, body):
        return {"role": role, "content": json.dumps(body, ensure_ascii=False)}

    def turn(todo, calls, plan=None):
        return message(
            "assistant",
            {
                "plan": plan,
                "update": {"remaining": todo, "execute": todo[: len(calls)]},
                "tool_calls": calls,
            },
        )

    plan = [
        dict(id="r1", goal="목록 검색", tool="find_items", after=[]),
        dict(id="r3", goal="두 번째 항목 확인", tool="item_detail", after=["r1"]),
    ]
    messages = [
        {"role": "system", "content": "검색 결과를 확인하세요."},
        {"role": "user", "content": "두 번째 항목의 상세를 알려 주세요."},
        turn(["r1", "r3"], [{"name": "find_items", "arguments": {"limit": 2}}], plan),
        message(
            "tool",
            {
                "results": [
                    {"call_id": "t1_1", "tool": "find_items", "output": {"rows": []}}
                ]
            },
        ),
        turn(["r3"], [{"name": "item_detail", "arguments": {}}]),
        message(
            "tool",
            {
                "results": [
                    {"call_id": "t2_1", "tool": "item_detail", "output": {"rows": []}}
                ]
            },
        ),
        turn([], []),
    ]
    row = {
        "id": "x",
        "messages": messages,
        "supervised_message_indices": [2, 4, 6],
        "masked_assistant_indices": [],
    }
    return {"id": row["id"], "row": row}


def sample():
    item = source()
    row = item["row"]
    for i, done in zip(row["supervised_message_indices"], ([], ["r1"], ["r1", "r3"])):
        t = json.loads(row["messages"][i]["content"])
        t["update"]["done"] = done
        if i == 4:
            t["tool_calls"][0]["arguments"] = {"cn": "PAPER_B"}
        row["messages"][i]["content"] = json.dumps(t, ensure_ascii=False)
    ret = json.loads(row["messages"][3]["content"])
    ret["results"][0]["output"]["rows"] = [
        {"cn": "PAPER_A", "url_md5": "NEWS_A"},
        {"cn": "PAPER_B", "url_md5": "NEWS_B"},
    ]
    row["messages"][3]["content"] = json.dumps(ret, ensure_ascii=False)
    item["source_sha256"] = data_digest(row)
    _, opts = edit.prefix.opportunities(row)
    (topic, phase), targets = next(
        (k, v) for k, v in opts.items() if k[0] == "identifier"
    )
    case = dict(
        topic=topic,
        phase=phase,
        target=targets[0],
        id=item["id"],
        source_sha256=item["source_sha256"],
    )
    pattern = dict(
        topic=topic,
        shape_group="short_serial",
        observed_difference="선행 결과에서 요청 대상의 출처를 확인하지 못했다.",
        reviewed_cases=2,
        distinct_workflows=2,
        stage_counts={"middle": 2},
        reference_counts={"successful_peer": 2},
        same_state_comparisons=[
            dict(
                failed="새 요구 미충족",
                reference=["새 요구 충족"],
                previous_result_empty=False,
                cases=2,
            )
        ],
        decision_loads=[
            dict(ready=1, with_prerequisite=1, with_multiple_prerequisites=0, cases=2)
        ],
        observed_relationships=[
            dict(observation="후속 행동이 다른 자료의 근거를 사용했다.", cases=2)
        ],
        prior_review_checks=[
            dict(
                role="점검",
                text="요청 대상과 선행 근거가 대응하는가?",
                source_cycle=1,
                source_sha256="synthetic-example",
            )
        ],
        stratum={
            "cases": 10,
            "attempts": 50,
            "successful_attempts": 45,
            "all_correct_cases": 7,
        },
        depth_range=[2, 2],
        width_range=[1, 1],
        with_join=0,
        same_failure_by_structure={},
        relation_types=["foreign_field"],
    )
    material = edit.generator_input(edit.rule_input("current", pattern))
    patch_rule = {
        "step": 2,
        "after_steps": [1],
        "operation": "add_after",
        "instruction_delta": "선행 목록에서 요청한 행의 번호를 상세 인수와 구별해 연결하도록 작성한다.",
        "direction_summary": "요청한 행의 상세 인수와 다른 자료의 식별자를 구별한다.",
        "generalized_review": "단순한 요청에서 대상과 출처의 연결을 놓쳤다.",
        "applies_when": "단일 요청에서 앞선 결과에 의존할 때 적용한다.",
        "preserve_when": "대상과 근거의 연결이 분명하면 원문을 유지한다.",
    }
    rules = {
        "bank": {"patterns": {"current": pattern}},
        "compiled": {
            "current": {
                "status": "accepted",
                "instruction": patch_rule,
                "generator_system": edit.apply_prompt_edit(patch_rule, material)[0],
                "receipt": {"response_id": "compiler"},
            }
        },
    }
    raw = dict(
        addition="요청한 두 번째 항목의 번호는 선행 목록의 해당 행에서 대조한다.",
        remove="keep",
        sources=["q1_0", "r1"],
        review_evidence="current",
    )

    return item, case, rules, raw
