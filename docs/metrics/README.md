# 실험 지표 읽는 법

[전체 흐름](../README.md) · [실험 이력](../history.md) · [챗봇 심사 결과](../evaluation.md)

원천 기록에서 조건과 집계값만 추렸다. 아래 여섯 파일의 379행은 **실험 조건 또는 하위 집단 단위**다. 같은 질문이 여러 조건과 하위 집단에 들어가므로 전체 행의 분모를 합산하면 중복된다. 빈칸은 해당 집계에 값이 없다는 뜻이다.

| 집계 | 행 수 | 비교할 때 고정할 열 | 원천 기록 |
| --- | ---: | --- | --- |
| [초기 실행 정책과 규모 실험](policy-history.csv) | 236 | `experiment`와 `subset` | `HISTORY_EVIDENCE.json`의 history, latest, scale.models |
| [SFT 탐색](sft-search.csv) | 21 | 동일한 1,500문항과 당시 판정 규칙 | 초기 실험의 `scores.csv` |
| [오답 피드백 탐색](feedback-search.csv) | 30 | 동일한 시작 정책. 전체 1,500문항 | `comparison-1500.json`의 trials와 vs_start |
| [동일 출력 재채점](regrade.csv) | 40 | 동일한 `policy`와 `subset` | 제약 검토 v3.1의 `summary.json` |
| [SFT 프롬프트 탐색](prompt-search.csv) | 46 | 같은 50문항. 기준선과 변경안 45개 | `planner-replay/prompt_search/scores.json` |
| [기본 35B 챗봇 점수·시간](base-chat.csv) | 6 | 같은 300문항. 전체, 개발 24건, 나머지 276건 | `unified-check/paired-summary.json` |

## 먼저 확인할 열

- **정답률**은 `passed / n`이다. 프롬프트 파일은 `first_pass`와 `final_pass`를 구분한다. 재시도 수는 정답 수나 오답 수로 바꾸어 해석할 수 없다. `wall_seconds`는 해당 조건 전체의 실행 시간이다.
- **조기 종료**는 필요한 참조 호출이 다 충족되기 전에 끝난 문항이다. 잘못된 범위와 다른 분기를 선택한 경우도 들어갈 수 있다. `output_cap`과 `parse_errors`는 별도이며 오류 유형끼리 중복될 수 있다.
- **쌍별 변화**에서 `fixed`는 기존 오답이 정답이 된 수, `regressed`는 반대 방향이다. 피드백 탐색은 `passed = 1398 + fixed - regressed`로 검산할 수 있다. `missing`은 누락, `post_complete`는 완료 후 추가 호출이 관측된 문항이다.
- **재채점**의 `original`과 `corrected`는 같은 응답에 [기준 자료와 판정 규칙 변경](../history.md)을 반영한 전후 수치다. `fixed_vs_alpha`와 `regressed_vs_alpha`는 교정 규칙에서 알파와 후보 사이의 차이다. 일부 범위만 있는 후보에는 전체 1,500건 결과를 채워 넣지 않았다.
- **기본 35B 챗봇**에서 `at_least_80`, `perfect`, `zero`는 건수다. 마지막 다섯 열은 각 심사 항목의 100점 환산 평균이다. 평균 점수는 다섯 값의 산술평균이다. 후속 GRPO 학습 결과는 이 파일에 포함되지 않는다.
- **실전형 500**은 조회 400과 행동 100을 포함한다. 초기 행동 문항은 도구 사용 제약만 검토했다. `long_lookup48`은 조회 400의 부분집합이다. `strict_passed`는 당시의 추가 엄격 판정이며 다음 세대의 채점기와 같다고 가정하면 안 된다.

## 집계 파일 자체 검산

저장소 루트에서 아래 코드를 Python으로 실행한다. 집계 파일 외에는 필요하지 않다. 원천을 다시 추론하거나 심사하는 절차는 [평가 기록](../evaluation.md)에서 다룬다.

```python
import csv
from pathlib import Path


def rows(name):
    with (Path("docs/metrics") / (name + ".csv")).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


history = rows("policy-history")
sft = rows("sft-search")
feedback = rows("feedback-search")
regrade = rows("regrade")
prompts = rows("prompt-search")
assert list(map(len, (history, sft, feedback, regrade, prompts))) == [236, 21, 30, 40, 46]
assert all(0 <= int(r["passed"]) <= int(r["n"]) for r in history)
for r in sft:
    assert sum(int(r[k]) for k in ("lookup400", "behavior100", "generated1000")) == int(r["passed"])
for r in feedback:
    assert int(r["fixed"]) - int(r["regressed"]) == int(r["net"]) == int(r["passed"]) - 1398
alpha = {r["subset"]: int(r["corrected"]) for r in regrade if r["policy"] == "alpha"}
for r in regrade:
    assert int(r["corrected"]) - alpha[r["subset"]] == int(r["fixed_vs_alpha"]) - int(
        r["regressed_vs_alpha"]
    )
for r in prompts:
    assert int(r["final_pass"]) == 10 + int(r["fixed_vs_baseline"]) - int(r["regressed_vs_baseline"])
assert max(int(r["final_pass"]) for r in prompts) == 36
chat = rows("base-chat")
assert len(chat) == 6
for version in ("before", "after"):
    group = {r["subset"]: r for r in chat if r["version"] == version}
    for key in ("n", "at_least_80", "perfect", "zero"):
        assert int(group["all"][key]) == sum(int(group[k][key]) for k in ("dev", "other"))
    for row in group.values():
        axes = ("plan", "tools", "result", "evidence", "requirements")
        assert abs(sum(float(row[k]) for k in axes) / 5 - float(row["mean_score"])) < 0.001
```

이 검사로 확인하는 범위는 집계 행 수와 산술 일관성이다. 원천 정답의 의미, 모델의 실제 실행 여부, 누수 여부는 별도 검증 대상이다.
