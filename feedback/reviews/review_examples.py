"""오답 리뷰 → 생성 지시 편집의 few-shot. 개별 학습 문항 작성자에게는 전달하지 않는다."""

STAGES = (
    ("원문과 판단 시점 고정", []),
    ("근거와 대상의 대응 작성", [1]),
    ("요청 범위와 도구 계약 보존", [1]),
    ("편집 결과 제출", [2,3]),
    ("리뷰 출처와 완료 근거 대조", [4]),
)


def outline(texts):
    if len(texts) != len(STAGES):
        raise ValueError("Invalid number of generator instructions")
    return [dict(step=i,name=name,after_steps=list(after),instruction=text)
            for i,((name,after),text) in enumerate(zip(STAGES,texts,strict=True),1)]


def original_steps():
    from reviewed_cot import WRITE
    lines=WRITE.splitlines()
    if len(lines)!=8:
        raise ValueError("The original writer prompt changed; map its paragraphs before editing")
    blocks=["\n".join(lines[:2]),"\n".join(lines[2:4]),lines[4],lines[5],"\n".join(lines[6:])]
    if "\n".join(blocks)!=WRITE:
        raise ValueError("The generator procedure must exactly reconstruct the original prompt")
    return outline(blocks)


DEMO = ["원 질문과 공개된 이력을 읽는다.","요청 대상과 조회 근거를 연결하는 판단을 작성한다.",
        "원래 질문·호출·인수·산출물은 유지한다.","지정한 판단 한 곳의 편집만 제출한다.",
        "리뷰 근거와 완료 여부를 대조한다."]


def example(topic, shape, load, observed, comparison, check, step, general, applies, preserve, change, summary):
    graph=outline(DEMO)
    return {"input":{"witness":{"topic":topic,"shape_group":shape,"decision_loads":load,"observed_difference":observed,
                                "same_state_comparisons":comparison,"prior_review_checks":[{"role":"점검","text":check}],
                                "evidence_scope":"설명용 구조 예시"},
                     "original_generator":graph,"editable_steps":[step],"previous_content_review":None},
            "output":{"generalized_review":general,"applies_when":applies,"preserve_when":preserve,
                      "step":step,"after_steps":graph[step-1]["after_steps"],"operation":"add_after",
                      "instruction_delta":change,"direction_summary":summary}}


EXAMPLES = [
    example("arguments","short_serial",[{"ready":1,"with_prerequisite":0,"with_multiple_prerequisites":0}],
            "선행 의존과 독립 분기가 없는 요청에서 행동은 수행했지만 명시된 범위 조건을 놓쳤다.",
            "같은 상태의 성공 실행은 해당 조건을 적용한 한 번의 행동으로 끝냈다.",
            "명시한 조건이 예정한 행동의 범위에 반영됐는가?",2,
            "단순 요청에서도 명시된 조건이 행동에 연결되지 않을 수 있다.",
            "단일 작업에서 사용자 조건이 행동 범위를 결정할 때 적용한다.",
            "조건과 행동의 대응이 이미 분명하면 간결한 원래 절차를 유지한다.",
            "단일 작업에서는 요청 조건이 예정한 행동에 반영되는지만 짧게 대조하도록 작성한다.",
            "단순한 절차를 늘리지 않고 빠진 조건만 연결한다."),
    example("identifier","deep_serial",[{"ready":1,"with_prerequisite":1,"with_multiple_prerequisites":0}],
            "여러 선행 단계가 있는 요청에서 후속 행동이 다른 대상의 근거를 이어받았다.",
            "같은 상태의 성공 실행은 요청 대상과 직접 연결된 선행 결과를 사용했다.",
            "후속 판단이 의존하는 근거가 요청한 대상에서 나왔는가?",2,
            "깊은 직렬 경로에서 단계는 수행해도 대상과 선행 근거의 연결을 잃을 수 있다.",
            "후속 행동의 입력이 특정 선행 단계의 특정 대상에 의존할 때 적용한다.",
            "해당 대상과 선행 근거가 이미 연결돼 있으면 기존 단계 수와 순서를 유지한다.",
            "후속 판단에는 요청 대상과 직접 연결되는 선행 근거를 짚도록 작성하고 원래 의존 순서를 보존한다.",
            "긴 절차의 길이를 유지하며 근거가 넘어가는 지점만 보완한다."),
    example("empty_branch","deep_parallel",[{"ready":1,"with_prerequisite":0,"with_multiple_prerequisites":0}],
            "독립 분기와 후속 단계가 있는 요청에서 한 갈래의 빈 반환을 전체 완료로 처리했다.",
            "같은 상태의 성공 실행은 빈 결과에 의존하는 후속 요구와 남은 독립 요구를 구별했다.",
            "진행이 막힌 요구와 독립적으로 마칠 수 있는 요구를 구분했는가?",5,
            "깊은 병렬 작업에서는 한 분기의 완료 판단을 전체 작업으로 확대할 수 있다.",
            "독립 분기마다 확보해야 할 근거가 다르고 일부 후속 작업이 특정 분기에 의존할 때 적용한다.",
            "모든 독립 요구의 근거가 확보됐으면 원래 종료 판단을 유지한다.",
            "빈 반환이 영향을 주는 후속 요구만 구분하고 남은 독립 분기의 완료 근거를 대조한 뒤 전체 종료를 판단하도록 작성한다.",
            "병렬 구조를 유지하며 분기별 완료와 전체 종료를 구별한다.")
]
