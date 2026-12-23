"""Publish paired test scores after validation has fixed the choice of adapter."""

from collections import Counter

from evaluation.metrics import compare
from settings import read, write
from training.reward import SCORING


def publish(run, cases, base, sft, grpo, decision):
    comparisons = read(run / "locked.json")
    comparisons["base_to_grpo"] = compare(cases, base, grpo)
    scores = comparisons["base_to_sft"]
    additional = comparisons["sft_to_grpo"]
    report = {"decision": decision, "models": {}, "paired": {}}
    marks = []
    for title, key in (
        ("전체", "all"),
        (f"깊이 {SCORING['deep_depth']} 이상", "deep"),
        (f"계획 {SCORING['long_plan_steps']}단계 이상", "seven_steps"),
        ("직전 결과 활용", "followup"),
        ("서술 근거 요청", "documents"),
    ):
        summary = {
            "base": scores[key]["before"],
            "sft": scores[key]["after"],
            "grpo": additional[key]["after"],
        }
        report["models"][key] = summary
        if not summary["base"]["n"]:
            continue
        for model, s in summary.items():
            n = s["n"]

            def rate(k, s=s, n=n):
                return f"{s[k]}/{n} ({s[k] / n:.2%})"

            marks.append(
                f"| {title} | {model} | {rate('correct')} | {rate('raw')} | {rate('served')} | "
                f"{rate('premature')} | {rate('invalid')} | {s['median_seconds']:.2f} |"
            )
    report["protocol"] = "trajectory"
    lines = [
        "# MCP 실행 정책 비교",
        "",
        (
            "문항당 모델별 한 번씩 전체 과정을 실행했다. 동결된 조회 근거와 연산 결과, 매 턴의 상태·근거 연결 및 명시적 종료를 검증했다."
        ),
        "단계·종료 누락에는 불완전한 계획과 종료 신호 누락이 포함된다. 중복되는 세부 집단은 합산하지 않는다.",
        "최종 서술문 품질과 실제 서비스 응답 시간은 평가 범위에 포함하지 않았다.",
        "",
        (
            "| 집단 | 모델 | 전체 정답 | 호출 일치 | 이력·종료 포함 통과 | 단계·종료 누락 | 형식 오류·잘림 | 생성 시간 중앙값(초) |"
        ),
        "|---|---|---|---|---|---|---|---|",
        *marks,
        "",
        "| 모델 변경 | 오답 → 정답 | 정답 → 오답 | 정답률 차이 |",
        "|---|---|---|---|",
    ]
    for name, pair in comparisons.items():
        all_cases = pair["all"]
        gain = len(all_cases["recovered"])
        loss = len(all_cases["lost"])
        delta = round(100 * (gain - loss) / len(cases), 3)
        report["paired"][name] = {"recovered": gain, "lost": loss, "delta_pp": delta}
        lines.append(f"| {name} | {gain} | {loss} | {delta:+.2f}%p |")
    logs = read(run / "updates.json")
    selection = read(run / "selection.json")
    seen = Counter(uid for item in logs for uid, detail in item["observed"].items() if detail["used"])
    report["training"] = {
        "probed": selection["seen"],
        "selected": {k: len(v) for k, v in selection["selected"].items()},
        "grpo_used": len(seen),
        "steps": sum(bool(item["update"]) for item in logs),
    }
    lines += [
        "",
        f"검증셋 기준 선택 모델은 {decision['selected']}이다. 자동 배포는 하지 않는다.",
        f"탐색한 학습 문항 {selection['seen']}건 중 실제 GRPO 경사 계산에 사용한 문항은 {len(seen)}건이다.",
    ]
    write(run / "comparison.json", report)
    (run / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8")
