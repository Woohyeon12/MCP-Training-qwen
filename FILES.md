# 공개 코드 파일 색인

모든 경로는 이 버전에서 실제 커밋한 파일로 연결된다. 세대별로 같은 이름을 쓰는 생성기는 해당 실험 디렉터리에서 사용하는 버전이다.

## 시작 문서

| 파일 | 역할 |
|---|---|
| [.gitattributes](.gitattributes) | 운영 코드의 고정 해시를 보존하도록 Git 체크아웃의 줄바꿈 자동 변환을 끔 |
| [FILES.md](FILES.md) | 이 저장소의 모든 파일을 경로별로 설명하는 색인 |
| [README.md](README.md) | 프로젝트 진입점, 실험 조건, 데이터 복원과 200문항 GRPO 실행 명령 |

## config

| 파일 | 역할 |
|---|---|
| [config/experiment.json](config/experiment.json) | 기본·교사 모델 위치, 평가 크기, 장비 할당, 허용 파라미터 범위 |
| [config/parameters.py](config/parameters.py) | 학습 문항 수·에포크·학습률을 제안 도구가 수정하는 기준 파라미터 |

## docs

| 파일 | 역할 |
|---|---|
| [docs/DATA_GENERATION.md](docs/DATA_GENERATION.md) | 원천 질문·도구 계획, OSS 응답, 검산·마스킹, GRPO 학습 표본을 만드는 단계와 명령 |

## ops

| 파일 | 역할 |
|---|---|
| [ops/alpha_cycle.py](ops/alpha_cycle.py) | 피드백 3-shot 제어기의 기존 실행 이름. 서버 심볼릭 링크의 대상 코드를 보존 |
| [ops/balanced_run.py](ops/balanced_run.py) | 알파의 실제 오답을 오류 유형과 발생 턴 기준으로 선발해 교정 실험을 재개 |
| [ops/decision_run.py](ops/decision_run.py) | 알파 A와 독립 후보 B·C·D의 학습·동일 패널 평가를 제어 |
| [ops/docker_run.py](ops/docker_run.py) | GPU·마운트·이미지를 검증하고 각 실험 모드 컨테이너를 시작하거나 재개 |
| [ops/error_turn_run.py](ops/error_turn_run.py) | 기준 알파와 고정 평가를 연결해 오류 턴 집중 실험을 실행 |
| [ops/grpo_chain.py](ops/grpo_chain.py) | 직전 승자의 실제 학습 오답으로 다음 GRPO 주기를 선발하고 승격 여부를 기록 |
| [ops/grpo_run.py](ops/grpo_run.py) | 초기 10배치 Process Reward GRPO의 실행·잠금·상태 보존 |
| [ops/grpo_v3_200/cohort.py](ops/grpo_v3_200/cohort.py) | 학습 분할의 실제 알파 오답과 정답에서 고유 200건을 선발하고 동일 관측을 재현 |
| [ops/grpo_v3_200/compare.py](ops/grpo_v3_200/compare.py) | 알파와 200건 학습 후보를 같은 교정 답지로 재채점하고 개선·회귀를 판별 |
| [ops/grpo_v3_200/controller.py](ops/grpo_v3_200/controller.py) | 표본 선발, 재탐색, 보상 검산, 학습, 1,500건 비교를 잠금 아래 순차 실행 |
| [ops/grpo_v3_200/fit.py](ops/grpo_v3_200/fit.py) | 200문항의 행동 손실을 누적해 QLoRA 어댑터를 한 번 갱신 |
| [ops/grpo_v3_200/rollouts.py](ops/grpo_v3_200/rollouts.py) | 오류 직전·정답 보존 지점에서 동결 알파의 후보 행동을 재생성하고 확률을 기록 |
| [ops/grpo_v3_200/rules.py](ops/grpo_v3_200/rules.py) | 금지·중복 호출과 선행관계 위반을 보상에 반영하고 평가기의 코드 지문을 고정 |
| [ops/grpo_v3_200/start.py](ops/grpo_v3_200/start.py) | KTL의 할당 GPU와 이미지 지문을 확인하고 단일 GPU 컨테이너를 실행 |
| [ops/grpo_v3_200/test_mixed.py](ops/grpo_v3_200/test_mixed.py) | 200건 구성, 금지·중복·선행 위반 보상, 정답 보존과 승격 기준을 CPU에서 검사 |
| [ops/grpo_v3_200/verify.py](ops/grpo_v3_200/verify.py) | 선발된 결정의 원본 출력·도구 결과로 보상을 독립 재계산 |
| [ops/omission_run.py](ops/omission_run.py) | 누락된 조회를 교정한 피드백만 이어학습하고 부모 어댑터와 비교 |
| [ops/records.py](ops/records.py) | 실제 학습 소스·설정·평가기의 지문과 사본을 고정 |
| [ops/recovery_run.py](ops/recovery_run.py) | 기존 알파·대조 모델과 복구 턴 후보를 같은 조건으로 비교 |
| [ops/sequential_holdout.py](ops/sequential_holdout.py) | 학습 전 별도 패널을 봉인하고 공식 도구 실행기로 평가 |
| [ops/sequential_run.py](ops/sequential_run.py) | 직전 피드백 결과를 이어받아 제한된 횟수의 학습·평가를 순차 실행 |
| [ops/status.py](ops/status.py) | GPU를 로드하지 않고 저장된 진행·단계·완료 문항 수를 표시 |
| [ops/three_shot_run.py](ops/three_shot_run.py) | 오답 리뷰·100문항 교정·기준 모델 이어학습·1,500문항 평가를 연결 |
| [ops/verify_replay.py](ops/verify_replay.py) | 저장한 구현과 지문으로 표본 추출을 재현하고 보관된 출력을 재채점 |
| [ops/view_balanced_turns.py](ops/view_balanced_turns.py) | 오프라인 모델 간 대응 결과와 균형 표본 턴을 검토용 HTML로 변환 |
| [ops/view_error_turns.py](ops/view_error_turns.py) | 오답의 당시 공개 관측과 모델 행동을 읽는 한국어 HTML 생성 |

## refinement

| 파일 | 역할 |
|---|---|
| [refinement/adaptive_review.py](refinement/adaptive_review.py) | 훈련 오답의 근거를 진단하고 OSS가 생성기 프롬프트 편집안을 작성·검수 |
| [refinement/alpha_review.py](refinement/alpha_review.py) | 선택된 알파의 실제 오답과 동결 실행 근거를 연결해 리뷰 입력 생성 |
| [refinement/balanced_evidence.py](refinement/balanced_evidence.py) | 이미 검증한 도구 선택에 대해 OSS가 관측 근거를 다시 작성하도록 요청 |
| [refinement/balanced_extra.py](refinement/balanced_extra.py) | 독립 분기·연결된 레코드·비교를 요구하는 추가 학습 질의를 구성 |
| [refinement/balanced_gate.py](refinement/balanced_gate.py) | 동결 조회 결과의 건수가 업무 조건을 충족할 때 후속 분기를 여는 학습 문제 생성 |
| [refinement/balanced_mining.py](refinement/balanced_mining.py) | 실제 알파 실행 기록을 재사용하고 같은 어댑터에서 부족한 학습 이력을 추가 수집 |
| [refinement/balanced_quota.py](refinement/balanced_quota.py) | 오류 유형·깊이별 두 분포를 만족하는 정수 선발 할당을 계산 |
| [refinement/balanced_select.py](refinement/balanced_select.py) | 정답 경로·평가 정답이 후보 행동에 섞이지 않게 검증된 실제 실패를 층화 선발 |
| [refinement/balanced_strata.py](refinement/balanced_strata.py) | 학습 분할에서 부족한 오류 유형·깊이의 신규 질문을 제한적으로 탐색 |
| [refinement/balanced_tasks.py](refinement/balanced_tasks.py) | 부족한 구간의 학습용 요청을 만들고 실제 동결 조회에서 기준 행동을 계산 |
| [refinement/balanced_teacher.py](refinement/balanced_teacher.py) | 실제 관측과 검수된 생성 지시로 OSS 교정 턴을 생성해 SFT 표적으로 변환 |
| [refinement/contrast_data.py](refinement/contrast_data.py) | 학습 분할에서 조건 하나가 실제 행동을 바꾸는 문항 쌍과 종료 경계 문항을 만든다. |
| [refinement/cot_quota.py](refinement/cot_quota.py) | 선정한 원본 100개 모두 실제 편집·독립 심사를 통과한 뒤에만 학습에 넘긴다. |
| [refinement/cot_text.py](refinement/cot_text.py) | 질문과 정답 실행은 동결하고 기존 plan.goal 안의 판단 설명만 편집한다. |
| [refinement/curriculum.py](refinement/curriculum.py) | 학습 단위별 OSS 리뷰와 조건별 교정 프롬프트 및 편집 기록을 관리 |
| [refinement/cycle.py](refinement/cycle.py) | 한 변수씩 변경하는 후보와 교육 데이터 조건을 비교하는 주기 제어기 |
| [refinement/decision_data.py](refinement/decision_data.py) | 실제 오답, 종료 경계 전후의 쌍, 성공한 알파의 보존 표본을 검증 |
| [refinement/decision_prefix.py](refinement/decision_prefix.py) | 첫 계획의 공개 근거와 후속 결정 직전의 관측을 나눈다. 실행용 JSON에는 필드를 추가하지 않는다. |
| [refinement/decision_review.py](refinement/decision_review.py) | 다섯 후보의 익명 실행을 같은 공개 근거 상태에서 정렬하고 교사의 판단을 근거에 묶는다. |
| [refinement/decision_rewards.py](refinement/decision_rewards.py) | 현재 관측에 따른 판단 보상과 동일 문항 승격 기준을 계산 |
| [refinement/decision_sampling.py](refinement/decision_sampling.py) | 공통 알파가 실제로 생성한 행동과 확률을 각 후보가 함께 쓰도록 기록 |
| [refinement/draft_review.py](refinement/draft_review.py) | 생성 초안을 해당 시점의 공개 근거와 비교해 작성기에 교정 피드백 제공 |
| [refinement/editor_feedback.py](refinement/editor_feedback.py) | OSS가 검토 의견을 직접 작성하고 재생성·재심사를 수행한다. 사람이 문항을 승인하는 경로는 없다. |
| [refinement/error_correction.py](refinement/error_correction.py) | 알파가 실패한 학습 질의당 감독할 결정 한 개를 구축 |
| [refinement/error_mining.py](refinement/error_mining.py) | 동결된 학습용 MCP로 기준 알파의 실제 실패 에피소드를 수집 |
| [refinement/error_structure.py](refinement/error_structure.py) | 동일 평가 문항의 호출 그래프, 정오, 관측된 실패 지점을 집계한다. 개별 평가는 학습에 전달하지 않는다. |
| [refinement/failure_curriculum.py](refinement/failure_curriculum.py) | 실패 신호와 학습 진단을 모아 질문 단위의 피드백 학습 과정을 구성 |
| [refinement/feedback100.py](refinement/feedback100.py) | 검증된 피드백 문항만 사용해 해당 답을 생성했던 알파를 이어학습 |
| [refinement/feedback_cycle.py](refinement/feedback_cycle.py) | 기본 피드백 실험을 통과한 경우 후속 파라미터를 비교하고 승자 계승 |
| [refinement/feedback_eval.py](refinement/feedback_eval.py) | 학습 측에 평가 이력을 노출하지 않고 비교 지표와 진단용 탐침을 계산 |
| [refinement/feedback_selector.py](refinement/feedback_selector.py) | 같은 문항에서의 회귀 집계를 다음 학습 후보를 고르는 지시에 반영 |
| [refinement/grpo_mining.py](refinement/grpo_mining.py) | 각 주기의 실제 시작 어댑터로 풀어 본 train 오답만 선별한다. 평가 결과는 읽지 않는다. |
| [refinement/grpo_retry.py](refinement/grpo_retry.py) | 실패 직전 공개 이력을 복원해 후보 행동 뒤의 도구 실행과 완료를 재평가 |
| [refinement/local_cot.py](refinement/local_cot.py) | 오답 리뷰로 학습 문항의 한 판단 구간을 편집한다. 동일한 승인 편집으로 세 대조 조건을 만든다. |
| [refinement/locked_panel.py](refinement/locked_panel.py) | 모델 선택에서 격리한 계측기 MCP 모의 패널. 앵커 실행을 봉인하고 최종 선정 후에만 비교한다. |
| [refinement/omission_data.py](refinement/omission_data.py) | 확인된 조회 누락을 서로 겹치지 않는 실행 검산 학습군으로 구성 |
| [refinement/omission_review.py](refinement/omission_review.py) | 끝까지 미회복한 조회를 처음 누락한 결정 턴에 연결하고 원인을 구분 |
| [refinement/omission_semantics.py](refinement/omission_semantics.py) | 교정 문구의 판단이 선택된 행동·실제 입력에 맞는지 검수 |
| [refinement/paired.py](refinement/paired.py) | 동결된 동일 문항에서만 개선·회귀를 비교한다. GPU나 scipy 없이 재채점할 수 있다. |
| [refinement/process_rewards.py](refinement/process_rewards.py) | 실제로 얻은 MCP 응답에서 도구 호출과 완료 판단의 턴별 보상을 계산 |
| [refinement/process_rollout.py](refinement/process_rollout.py) | 현재 정책에서 원래 형식으로 다중 턴 실행을 수집하고 생성 토큰을 기록 |
| [refinement/prompt_steps.py](refinement/prompt_steps.py) | 재작성한 판단 문구에 실제 선행 행·필드·후속 조회가 연결되는지 검산한다. |
| [refinement/qa_build.py](refinement/qa_build.py) | 독립 선정한 학습 원본 100개만 같은 위치에서 교체하고 나머지 JSONL·토큰을 바이트 단위로 복사한다. |
| [refinement/qa_panel.py](refinement/qa_panel.py) | 결과를 보기 전에 정한 학습 표본. 개발용 문항은 중복을 배제하는 데만 사용한다. |
| [refinement/qa_regenerate.py](refinement/qa_regenerate.py) | 개발 오답은 집계만 일반화한다. 독립 학습 질문의 전체 답안을 생성 프롬프트별로 비교한다. |
| [refinement/recovery_pool.py](refinement/recovery_pool.py) | 훈련 원천에서 복구 표본을 만들고 OSS에 제공하기 전 진단 분할을 제외 |
| [refinement/recovery_review.py](refinement/recovery_review.py) | 오류 리뷰를 해당 학습 에피소드·관측 턴·실제 생성 지시에 연결 |
| [refinement/recovery_turns.py](refinement/recovery_turns.py) | 오류 직전 이력과 하나의 교정 결정을 추가학습 표본으로 인코딩 |
| [refinement/review_evidence.py](refinement/review_evidence.py) | 검증된 오답의 선택된 턴에서 다른 판단 한 가지를 추출한다. 평가 행과 값은 내보내지 않는다. |
| [refinement/review_examples.py](refinement/review_examples.py) | 오답 리뷰 → 생성 지시 편집의 few-shot. 개별 학습 문항 작성자에게는 전달하지 않는다. |
| [refinement/review_grounding.py](refinement/review_grounding.py) | 정확한 입력의 재실행으로 리뷰 근거를 검증하고 공통 패턴을 도출 |
| [refinement/review_methods.py](refinement/review_methods.py) | 확정 오답에서 OSS가 일반화 방법을 작성하고, 이를 생성기의 실제 시스템 지시에 넣는다. |
| [refinement/review_patch.py](refinement/review_patch.py) | 확인된 오답 한 가지를 학습 원본의 한 판단에 연결하고 같은 차이를 검산한다. |
| [refinement/reviewed_cot.py](refinement/reviewed_cot.py) | 이전 오답 리뷰를 공개 시점에 맞는 판단으로 바꾸고 실제 지도 턴에 연결한다. |
| [refinement/rollout_review.py](refinement/rollout_review.py) | 모델이 내린 결정과 고정 평가 근거를 대조해 폐루프 실패를 요약 |
| [refinement/selection.py](refinement/selection.py) | 주기당 다섯 설정과 네 데이터 조건을 비교하고 결정 영수증이 고정된 뒤 가중치를 회수한다. |
| [refinement/sequential_data.py](refinement/sequential_data.py) | 직전 승자에서 확인된 실패로 다음 주기 학습 분할을 구축 |
| [refinement/sequential_trials.py](refinement/sequential_trials.py) | 동일 조건의 피드백·복습·선호 학습을 비교하고 승자 가중치를 보존 |
| [refinement/shared.py](refinement/shared.py) | 각 학습 주기의 경로·고정 설계값·영속 기록 유틸리티 |
| [refinement/step_curriculum.py](refinement/step_curriculum.py) | 공식 생성·검수 진입점과 재시도 가능한 문항별 작업 장부. |
| [refinement/structure_panel.py](refinement/structure_panel.py) | 오답 집계와 같은 구조·판단 기회를 가진 원본 학습 행을 선택한다. 호출은 추가·축소하지 않는다. |
| [refinement/targeted_examples.py](refinement/targeted_examples.py) | 근거가 있는 목표 문항 쌍을 구성하고 학습 순서·실행 경로를 검증 |
| [refinement/three_shot_data.py](refinement/three_shot_data.py) | 1주기 01번이 실제로 학습한 1,000개 안에서 동일 원본에 처리 조건을 부여 |
| [refinement/train_replay.py](refinement/train_replay.py) | 모델이 당시 볼 수 있던 이력과 학습 분할의 동결 MCP로 실행을 재현 |
| [refinement/transition_retry.py](refinement/transition_retry.py) | 주기 전환에서 비교 기준, 실제 재학습 설정, 이전 CoT의 회귀 근거를 고정한다. |
| [refinement/units.py](refinement/units.py) | 어댑터별 지도 목표를 측정하고 기존 SFT 인코더로 학습 단위를 구성 |
| [refinement/verify.py](refinement/verify.py) | 실제 학습 원천의 읽기 전용 사전 검산과 실행 계약 점검 |

## results

| 파일 | 역할 |
|---|---|
| [results/practical-v3-20261209/build.py](results/practical-v3-20261209/build.py) | 실전형 평가 원본과 39문항 심사 장부로 교정 질문·정답·선행관계 파일 생성 |
| [results/practical-v3-20261209/grade_v3.py](results/practical-v3-20261209/grade_v3.py) | 기존 근거 채점에 금지·중복 호출과 선행관계 위반 판정을 추가 |
| [results/practical-v3-20261209/report.py](results/practical-v3-20261209/report.py) | 동일 조건 재채점 집계를 한국어 표와 문항별 검토 페이지로 변환 |
| [results/practical-v3-20261209/rescore.py](results/practical-v3-20261209/rescore.py) | 저장된 모델 응답을 고정 실행기에 재생해 교정 전후 결과를 재채점 |

## src

| 파일 | 역할 |
|---|---|
| [src/benchmark1500.py](src/benchmark1500.py) | 고정 1,500개 입력을 실제 어댑터로 실행하고 문항별 출력·지표를 봉인 |
| [src/common.py](src/common.py) | 실험 모드별 경로, 해시, 원자적 기록과 파라미터 로딩 |
| [src/data.py](src/data.py) | 5,000건 고정 순서를 만들고 실험별 토큰·마스크 뷰와 훈련 드라이버를 준비 |
| [src/decision_grpo.py](src/decision_grpo.py) | 같은 알파에서 행동 GRPO, 호출·종료 대조 손실과 기준 정책 KL을 계산 |
| [src/experiment.py](src/experiment.py) | 후보 학습·서브프로세스 실행·검증 점수를 관리 |
| [src/feedback_trainer.py](src/feedback_trainer.py) | 알파 어댑터에서 교정된 결정 토큰에 가중치를 둔 SFT 이어학습 |
| [src/machine.py](src/machine.py) | 할당 GPU의 가용성, 로컬 모델 서비스와 실험 소유 프로세스를 관리 |
| [src/policy_client.py](src/policy_client.py) | 수정한 결정 파서와 기존 실행 프롬프트로 고정 벤치마크를 구동 |
| [src/policy_decisions.py](src/policy_decisions.py) | 완전한 모델 출력에서 도구 호출과 종료를 판독하고 원본 근거로 재채점 |
| [src/process_grpo.py](src/process_grpo.py) | 단일 QLoRA GPU에서 다중 턴 그룹 상대 보상으로 행동 정책을 갱신 |
| [src/propose.py](src/propose.py) | GPT-OSS가 제한된 편집 도구로 훈련 파라미터를 제안하고 변경을 검증 |
| [src/retention.py](src/retention.py) | 검증된 승자 어댑터와 지문을 보존하고 탈락 가중치를 회수 |
| [src/score.py](src/score.py) | 동결 이력에서 독립적으로 생성한 다음 행동을 문항 단위로 평가 |
| [src/score_replay.py](src/score_replay.py) | 저장된 문항별 실행을 CPU에서 동일 평가 규칙으로 재생 |
| [src/search.py](src/search.py) | 하이퍼파라미터 탐색의 초기화, 진행 기록, 라운드 제어 |
| [src/sequential_fit.py](src/sequential_fit.py) | 같은 어댑터에서 피드백 SFT와 기준 정책을 쓰는 DPO 비교 학습 |

## support

| 파일 | 역할 |
|---|---|
| [support/ktl_train.py](support/ktl_train.py) | NF4 기반 QLoRA 학습과 감독 턴·토큰 마스크 적용 |

## tests

| 파일 | 역할 |
|---|---|
| [tests/__init__.py](tests/__init__.py) | 학습·검수 테스트 모음을 Python 패키지로 인식시킴 |
| [tests/test_adaptive_review.py](tests/test_adaptive_review.py) | 훈련 오답의 근거를 진단하고 OSS가 생성기 프롬프트 편집안을 작성·검수 동작을 단위 사례로 검증 |
| [tests/test_balanced_turn.py](tests/test_balanced_turn.py) | 오류 유형·깊이별 균형 교정 동작을 단위 사례로 검증 |
| [tests/test_cot_quota.py](tests/test_cot_quota.py) | 100개 실제 편집·심사 통과 기준 동작을 단위 사례로 검증 |
| [tests/test_cycle.py](tests/test_cycle.py) | 한 변수씩 변경하는 후보와 교육 데이터 조건을 비교하는 주기 제어기 동작을 단위 사례로 검증 |
| [tests/test_decision_grpo.py](tests/test_decision_grpo.py) | 호출·종료 그룹 보상과 기준 KL 동작을 단위 사례로 검증 |
| [tests/test_decision_protocol.py](tests/test_decision_protocol.py) | 검산·통계·보관·고정 패널의 오판 사례를 회귀 검사한다. |
| [tests/test_draft_review.py](tests/test_draft_review.py) | 생성 초안을 해당 시점의 공개 근거와 비교해 작성기에 교정 피드백 제공 동작을 단위 사례로 검증 |
| [tests/test_error_turn.py](tests/test_error_turn.py) | 최초 오류 턴 귀속과 관측 이력 분리 동작을 단위 사례로 검증 |
| [tests/test_feedback100.py](tests/test_feedback100.py) | 검증된 피드백 문항만 사용해 해당 답을 생성했던 알파를 이어학습 동작을 단위 사례로 검증 |
| [tests/test_feedback_cycle.py](tests/test_feedback_cycle.py) | 기본 피드백 실험을 통과한 경우 후속 파라미터를 비교하고 승자 계승 동작을 단위 사례로 검증 |
| [tests/test_full_qa.py](tests/test_full_qa.py) | 개발 피드백의 분리, 독립 학습 표본 및 전체 응답·실행 계약을 검증한다. |
| [tests/test_gpu_isolation.py](tests/test_gpu_isolation.py) | 할당 GPU 격리와 잘못된 장비 거부 동작을 단위 사례로 검증 |
| [tests/test_grpo_chain.py](tests/test_grpo_chain.py) | GRPO 주기 재개와 승격 동작을 단위 사례로 검증 |
| [tests/test_omission_feedback.py](tests/test_omission_feedback.py) | 첫 누락·조건부 종료·복구 라벨 동작을 단위 사례로 검증 |
| [tests/test_pipeline_repairs.py](tests/test_pipeline_repairs.py) | 파서·채점·동시 검수·후보 대조 조건 동작을 단위 사례로 검증 |
| [tests/test_process_grpo.py](tests/test_process_grpo.py) | 단일 QLoRA GPU에서 다중 턴 그룹 상대 보상으로 행동 정책을 갱신 동작을 단위 사례로 검증 |
| [tests/test_recovery.py](tests/test_recovery.py) | 오답 복구의 관측 시점과 검증 동작을 단위 사례로 검증 |
| [tests/test_review_methods.py](tests/test_review_methods.py) | 실제 호출 이력은 고정하고 리뷰에서 작성한 방법만 생성 프롬프트와 지도 문장에 전달하는지 검사한다. |
| [tests/test_review_patch.py](tests/test_review_patch.py) | 리뷰 단일 편집과 작성용 few-shot이 훈련 원본 및 독립 심사에 섞이지 않는지 검증한다. |
| [tests/test_reviewed_cot.py](tests/test_reviewed_cot.py) | 이미 반환된 값, 아직 알 수 없는 값, 실제 학습 라벨을 따로 검사한다. |
| [tests/test_rollout_review.py](tests/test_rollout_review.py) | 모델이 내린 결정과 고정 평가 근거를 대조해 폐루프 실패를 요약 동작을 단위 사례로 검증 |
| [tests/test_saved_review.py](tests/test_saved_review.py) | 작성·내용 심사·행동 검사 사이에서 재개해도 동일한 초안을 사용해야 한다. |
| [tests/test_search.py](tests/test_search.py) | 하이퍼파라미터 탐색의 초기화, 진행 기록, 라운드 제어 동작을 단위 사례로 검증 |
| [tests/test_sequential.py](tests/test_sequential.py) | 연속 주기의 입력·점수·승격 동작을 단위 사례로 검증 |
| [tests/test_structure_cot.py](tests/test_structure_cot.py) | 호출 그래프의 구조와 판단 편집 위치 동작을 단위 사례로 검증 |
| [tests/test_targeted_examples.py](tests/test_targeted_examples.py) | 근거가 있는 목표 문항 쌍을 구성하고 학습 순서·실행 경로를 검증 동작을 단위 사례로 검증 |
| [tests/test_transition_retry.py](tests/test_transition_retry.py) | 주기 전환의 재시도·승격 동작을 단위 사례로 검증 |

## tools

| 파일 | 역할 |
|---|---|
| [tools/audit_public.py](tools/audit_public.py) | 공개할 소스 전체를 원본 DB 식별자, 기업명, 문항·답변·문서 원문과 대조하는 독립 검사기 |
| [tools/datasets.py](tools/datasets.py) | 비공개 매니페스트의 저장·원본 SHA-256 검증과 원래 디렉터리 복원 |

## upstream/mcp-35b-9000-eval-20261106

| 파일 | 역할 |
|---|---|
| [upstream/mcp-35b-9000-eval-20261106/benchmark_common.py](upstream/mcp-35b-9000-eval-20261106/benchmark_common.py) | 평가 공통 경로·도구 명세와 동결 비교 환경을 준비 |
| [upstream/mcp-35b-9000-eval-20261106/evaluation_core.py](upstream/mcp-35b-9000-eval-20261106/evaluation_core.py) | 모델과 독립적으로 필요 근거의 충족 및 관측 식별자 사용을 검사 |

## upstream/mcp-cot-compressed-1000-20261113

| 파일 | 역할 |
|---|---|
| [upstream/mcp-cot-compressed-1000-20261113/prepare_compressed.py](upstream/mcp-cot-compressed-1000-20261113/prepare_compressed.py) | 이전 턴의 동일 근거를 제거하고 호출·계획·마스킹 보존을 검산 |

## upstream/mcp-cot-scale-20261116

| 파일 | 역할 |
|---|---|
| [upstream/mcp-cot-scale-20261116/build_expansion.py](upstream/mcp-cot-scale-20261116/build_expansion.py) | 1,000건의 새 학습 호출 그래프를 만들어 2,000건 확장에 사용 |
| [upstream/mcp-cot-scale-20261116/expansion/author.py](upstream/mcp-cot-scale-20261116/expansion/author.py) | 현재까지의 도구 응답을 이용해 OSS가 질문·행동을 생성하고 검수와 대체 과정을 기록 |
| [upstream/mcp-cot-scale-20261116/expansion/grounding.py](upstream/mcp-cot-scale-20261116/expansion/grounding.py) | 선행 결과에서 나온 값만 후속 호출에 쓰도록 인수·의존관계를 검산 |
| [upstream/mcp-cot-scale-20261116/expansion/output_contracts.py](upstream/mcp-cot-scale-20261116/expansion/output_contracts.py) | 생성기·검수기·학생 모델이 공유하는 응답 구조 정의 |
| [upstream/mcp-cot-scale-20261116/expansion/protocol.py](upstream/mcp-cot-scale-20261116/expansion/protocol.py) | 교사와 학생이 사용하는 메시지, 도구 호출·계획의 직렬화 및 해시 규약 |
| [upstream/mcp-cot-scale-20261116/expansion/teacher_base.py](upstream/mcp-cot-scale-20261116/expansion/teacher_base.py) | 관측 가능한 이력에서 OSS 호출과 행동 검증을 수행하는 공통 교사 구현 |
| [upstream/mcp-cot-scale-20261116/prepare_expanded_training.py](upstream/mcp-cot-scale-20261116/prepare_expanded_training.py) | 검증된 신규 1,000건을 기존 1,000건과 합치고 학습 토큰·마스크 출력 |
| [upstream/mcp-cot-scale-20261116/run_expansion.py](upstream/mcp-cot-scale-20261116/run_expansion.py) | 기존 2,000건 실험에서 OSS 파일럿·본 생성·검산을 이어 실행한 운영 스크립트 |
| [upstream/mcp-cot-scale-20261116/train.template.py](upstream/mcp-cot-scale-20261116/train.template.py) | 생성된 데이터 디렉터리로 복사하는 원본 훈련 드라이버 템플릿 |

## upstream/mcp-cot-scale-5000-20261117

| 파일 | 역할 |
|---|---|
| [upstream/mcp-cot-scale-5000-20261117/audit_sources.py](upstream/mcp-cot-scale-5000-20261117/audit_sources.py) | 선행관계, 중복 그래프, 평가 식별자 중복을 검사하고 동결 MCP를 재실행 |
| [upstream/mcp-cot-scale-5000-20261117/build_sources.py](upstream/mcp-cot-scale-5000-20261117/build_sources.py) | 동결된 도구 결과에서 원천 질문·조건·의존 그래프와 참조 결과를 구성 |
| [upstream/mcp-cot-scale-5000-20261117/cases5000_e1/export_for_matched_eval.py](upstream/mcp-cot-scale-5000-20261117/cases5000_e1/export_for_matched_eval.py) | NF4 유효 가중치와 어댑터를 같은 방식으로 평가용 BF16 가중치로 내보냄 |
| [upstream/mcp-cot-scale-5000-20261117/cases5000_e1/train.py](upstream/mcp-cot-scale-5000-20261117/cases5000_e1/train.py) | 해당 세대의 QLoRA 학습 데이터를 로딩해 원래 학습 조건으로 어댑터를 생성 |
| [upstream/mcp-cot-scale-5000-20261117/cases5000_e1/verify_for_matched_eval.py](upstream/mcp-cot-scale-5000-20261117/cases5000_e1/verify_for_matched_eval.py) | 내보낸 BF16 가중치를 독립적으로 대조 |
| [upstream/mcp-cot-scale-5000-20261117/expansion/author.py](upstream/mcp-cot-scale-5000-20261117/expansion/author.py) | 현재까지의 도구 응답을 이용해 OSS가 질문·행동을 생성하고 검수와 대체 과정을 기록 |
| [upstream/mcp-cot-scale-5000-20261117/expansion/grounding.py](upstream/mcp-cot-scale-5000-20261117/expansion/grounding.py) | 선행 결과에서 나온 값만 후속 호출에 쓰도록 인수·의존관계를 검산 |
| [upstream/mcp-cot-scale-5000-20261117/expansion/output_contracts.py](upstream/mcp-cot-scale-5000-20261117/expansion/output_contracts.py) | 생성기·검수기·학생 모델이 공유하는 응답 구조 정의 |
| [upstream/mcp-cot-scale-5000-20261117/expansion/protocol.py](upstream/mcp-cot-scale-5000-20261117/expansion/protocol.py) | 교사와 학생이 사용하는 메시지, 도구 호출·계획의 직렬화 및 해시 규약 |
| [upstream/mcp-cot-scale-5000-20261117/expansion/teacher_base.py](upstream/mcp-cot-scale-5000-20261117/expansion/teacher_base.py) | 관측 가능한 이력에서 OSS 호출과 행동 검증을 수행하는 공통 교사 구현 |
| [upstream/mcp-cot-scale-5000-20261117/prepare_5000.py](upstream/mcp-cot-scale-5000-20261117/prepare_5000.py) | 기존 2,000건에 신규 3,000건을 병합하고 대화·토큰·검수 기록을 생성 |
| [upstream/mcp-cot-scale-5000-20261117/train.template.py](upstream/mcp-cot-scale-5000-20261117/train.template.py) | 생성된 데이터 디렉터리로 복사하는 원본 훈련 드라이버 템플릿 |

## upstream/mcp-evidence-linked-qlora-1000-20261113

| 파일 | 역할 |
|---|---|
| [upstream/mcp-evidence-linked-qlora-1000-20261113/author.py](upstream/mcp-evidence-linked-qlora-1000-20261113/author.py) | 현재까지의 도구 응답을 이용해 OSS가 질문·행동을 생성하고 검수와 대체 과정을 기록 |
| [upstream/mcp-evidence-linked-qlora-1000-20261113/build_sources.py](upstream/mcp-evidence-linked-qlora-1000-20261113/build_sources.py) | 동결된 도구 결과에서 원천 질문·조건·의존 그래프와 참조 결과를 구성 |
| [upstream/mcp-evidence-linked-qlora-1000-20261113/check_unquantized_weights.py](upstream/mcp-evidence-linked-qlora-1000-20261113/check_unquantized_weights.py) | 직렬화한 평가 모델의 가중치가 원본 비양자화 부분과 일치하는지 검산 |
| [upstream/mcp-evidence-linked-qlora-1000-20261113/export_matched.py](upstream/mcp-evidence-linked-qlora-1000-20261113/export_matched.py) | 원래 양자화 효과를 유지해 비교 평가용 모델을 내보냄 |
| [upstream/mcp-evidence-linked-qlora-1000-20261113/grounding.py](upstream/mcp-evidence-linked-qlora-1000-20261113/grounding.py) | 선행 결과에서 나온 값만 후속 호출에 쓰도록 인수·의존관계를 검산 |
| [upstream/mcp-evidence-linked-qlora-1000-20261113/output_contracts.py](upstream/mcp-evidence-linked-qlora-1000-20261113/output_contracts.py) | 생성기·검수기·학생 모델이 공유하는 응답 구조 정의 |
| [upstream/mcp-evidence-linked-qlora-1000-20261113/prepare_masked.py](upstream/mcp-evidence-linked-qlora-1000-20261113/prepare_masked.py) | 행동을 동결 MCP에서 재실행하고 검증된 양성 턴만 지도 대상으로 표시 |
| [upstream/mcp-evidence-linked-qlora-1000-20261113/protocol.py](upstream/mcp-evidence-linked-qlora-1000-20261113/protocol.py) | 교사와 학생이 사용하는 메시지, 도구 호출·계획의 직렬화 및 해시 규약 |
| [upstream/mcp-evidence-linked-qlora-1000-20261113/recovery_dependency.py](upstream/mcp-evidence-linked-qlora-1000-20261113/recovery_dependency.py) | 선행 조회를 누락하거나 조건이 틀린 이력에서 복구용 학습 경로 구성 |
| [upstream/mcp-evidence-linked-qlora-1000-20261113/review_questions.py](upstream/mcp-evidence-linked-qlora-1000-20261113/review_questions.py) | 질문 초안이 원래 업무의 대상·조건·범위를 유지하는지 검토 |
| [upstream/mcp-evidence-linked-qlora-1000-20261113/teacher_base.py](upstream/mcp-evidence-linked-qlora-1000-20261113/teacher_base.py) | 관측 가능한 이력에서 OSS 호출과 행동 검증을 수행하는 공통 교사 구현 |
| [upstream/mcp-evidence-linked-qlora-1000-20261113/train.py](upstream/mcp-evidence-linked-qlora-1000-20261113/train.py) | 해당 세대의 QLoRA 학습 데이터를 로딩해 원래 학습 조건으로 어댑터를 생성 |
| [upstream/mcp-evidence-linked-qlora-1000-20261113/verify_checkpoints.py](upstream/mcp-evidence-linked-qlora-1000-20261113/verify_checkpoints.py) | 학습 체크포인트와 어댑터 산출물의 무결성 점검 |
| [upstream/mcp-evidence-linked-qlora-1000-20261113/verify_serving.py](upstream/mcp-evidence-linked-qlora-1000-20261113/verify_serving.py) | 서빙 모델의 행동·출력을 원래 모델 및 검증 샘플과 대조 |

## upstream/mcp-four-source-1000-20261102

| 파일 | 역할 |
|---|---|
| [upstream/mcp-four-source-1000-20261102/mcp_four_source.py](upstream/mcp-four-source-1000-20261102/mcp_four_source.py) | 기업·특허·논문·뉴스의 네 동결 자료에 읽기 전용 조회 인터페이스 제공 |

## upstream/mcp-methodology-process-1000-20261109

| 파일 | 역할 |
|---|---|
| [upstream/mcp-methodology-process-1000-20261109/planning_v2/release/runtime/interface.py](upstream/mcp-methodology-process-1000-20261109/planning_v2/release/runtime/interface.py) | 동일 동결 결과에서 도구 스키마의 실행 가능한 변형을 제공 |

## upstream/mcp-tool-policy-study-20261103

| 파일 | 역할 |
|---|---|
| [upstream/mcp-tool-policy-study-20261103/release_v1/replay_server.py](upstream/mcp-tool-policy-study-20261103/release_v1/replay_server.py) | 정해진 분할에서 기업 및 문서 조회를 수행하는 동결 MCP 서버 |
| [upstream/mcp-tool-policy-study-20261103/release_v1/tool_catalog.json](upstream/mcp-tool-policy-study-20261103/release_v1/tool_catalog.json) | 생성·실행에 사용하는 MCP 도구 이름, 인수 및 설명 스키마 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/audit_calibration.py](upstream/mcp-tool-policy-study-20261103/release_v2_10k/audit_calibration.py) | 검토 모델의 보정 결과와 채점 기준 일치를 감사 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/audit_quality_edges.py](upstream/mcp-tool-policy-study-20261103/release_v2_10k/audit_quality_edges.py) | 질문의 경계 사례에서 형식·참조·요구 보존 규칙을 검산 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/audit_question_quality.py](upstream/mcp-tool-policy-study-20261103/release_v2_10k/audit_question_quality.py) | 질문 품질 평가 결과를 문항·분할별로 집계하고 오류 사례를 수집 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/build_specs.py](upstream/mcp-tool-policy-study-20261103/release_v2_10k/build_specs.py) | 도구 조회를 실행해 질의 요구사항, 선행 호출, 확인 가능한 원천값으로 계획 명세 생성 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/calibrate_reviewer.py](upstream/mcp-tool-policy-study-20261103/release_v2_10k/calibrate_reviewer.py) | 검토 모델에 교정용 사례를 제시해 판정 기준을 보정 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/expand_question_variants.py](upstream/mcp-tool-policy-study-20261103/release_v2_10k/expand_question_variants.py) | 기초 호출 계획에 질문 프로필과 표현 조건을 할당해 변형 생성 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/export_dataset.py](upstream/mcp-tool-policy-study-20261103/release_v2_10k/export_dataset.py) | 생성·검증한 데이터에서 모델 입력, 정답, 호출 이력 배포 파일을 구성 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/generate_questions.py](upstream/mcp-tool-policy-study-20261103/release_v2_10k/generate_questions.py) | 원천 요구 명세와 프로필을 GPT-OSS에 보내 사용자 질문을 생성하고 배치·재시도를 관리 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/launch_10k.py](upstream/mcp-tool-policy-study-20261103/release_v2_10k/launch_10k.py) | 1만 건 질문 생성 작업과 필요한 서비스·프로세스를 시작 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/make_eval_registry.py](upstream/mcp-tool-policy-study-20261103/release_v2_10k/make_eval_registry.py) | 평가 분할과 사용 범위·식별 정보를 레지스트리로 고정 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/mcp_prompt_profiles.py](upstream/mcp-tool-policy-study-20261103/release_v2_10k/mcp_prompt_profiles.py) | GPT-OSS 질문 생성 시스템 프롬프트, 프로필 배정, 표면 표현 검사 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/replay_server.py](upstream/mcp-tool-policy-study-20261103/release_v2_10k/replay_server.py) | 정해진 분할에서 기업 및 문서 조회를 수행하는 동결 MCP 서버 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/review_questions.py](upstream/mcp-tool-policy-study-20261103/release_v2_10k/review_questions.py) | 질문 초안이 원래 업무의 대상·조건·범위를 유지하는지 검토 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/run_v2_pipeline.py](upstream/mcp-tool-policy-study-20261103/release_v2_10k/run_v2_pipeline.py) | 1만 건 질문 작성·심사·내보내기 단계와 재개 상태를 관리 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/select_balanced_10k.py](upstream/mcp-tool-policy-study-20261103/release_v2_10k/select_balanced_10k.py) | 전체 후보에서 1만 건을 계획·프로필·분할 기준에 맞춰 선발 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/sft_data.py](upstream/mcp-tool-policy-study-20261103/release_v2_10k/sft_data.py) | 도구 호출형 대화 템플릿과 지도 학습 레코드를 구성 |
| [upstream/mcp-tool-policy-study-20261103/release_v2_10k/tool_catalog.json](upstream/mcp-tool-policy-study-20261103/release_v2_10k/tool_catalog.json) | 생성·실행에 사용하는 MCP 도구 이름, 인수 및 설명 스키마 |

## upstream/mcp-trajectory-qlora-20261110

| 파일 | 역할 |
|---|---|
| [upstream/mcp-trajectory-qlora-20261110/export_dataset.py](upstream/mcp-trajectory-qlora-20261110/export_dataset.py) | 생성·검증한 데이터에서 모델 입력, 정답, 호출 이력 배포 파일을 구성 |
| [upstream/mcp-trajectory-qlora-20261110/generate.py](upstream/mcp-trajectory-qlora-20261110/generate.py) | 기초 훈련 질문의 관측 가능한 이력만 교사에 전달해 전체 에피소드를 생성 |
| [upstream/mcp-trajectory-qlora-20261110/grounding.py](upstream/mcp-trajectory-qlora-20261110/grounding.py) | 선행 결과에서 나온 값만 후속 호출에 쓰도록 인수·의존관계를 검산 |
| [upstream/mcp-trajectory-qlora-20261110/history_adapter.py](upstream/mcp-trajectory-qlora-20261110/history_adapter.py) | 이력의 호출 인수 JSON을 관측값 변경 없이 파싱 |
| [upstream/mcp-trajectory-qlora-20261110/output_contracts.py](upstream/mcp-trajectory-qlora-20261110/output_contracts.py) | 생성기·검수기·학생 모델이 공유하는 응답 구조 정의 |
| [upstream/mcp-trajectory-qlora-20261110/policy_parse.py](upstream/mcp-trajectory-qlora-20261110/policy_parse.py) | 빈 출력·깨진 형식과 실제 종료 지시를 구분하는 도구 결정 파서 |
| [upstream/mcp-trajectory-qlora-20261110/prepare_data.py](upstream/mcp-trajectory-qlora-20261110/prepare_data.py) | 기초 학습 에피소드를 토큰 배열·인덱스·학습 마스크로 변환 |
| [upstream/mcp-trajectory-qlora-20261110/prepare_eval.py](upstream/mcp-trajectory-qlora-20261110/prepare_eval.py) | 실전형과 생성형 개발 평가 입력·참조 파일을 구성하고 검수 |
| [upstream/mcp-trajectory-qlora-20261110/protocol.py](upstream/mcp-trajectory-qlora-20261110/protocol.py) | 교사와 학생이 사용하는 메시지, 도구 호출·계획의 직렬화 및 해시 규약 |
| [upstream/mcp-trajectory-qlora-20261110/review_episodes.py](upstream/mcp-trajectory-qlora-20261110/review_episodes.py) | 완성된 에피소드의 구조·관측 근거·호출 일관성을 검토 |
| [upstream/mcp-trajectory-qlora-20261110/run_eval.py](upstream/mcp-trajectory-qlora-20261110/run_eval.py) | 동결 도구로 다중 턴 문항을 실행하고 성공·형식 준수를 각각 집계 |
| [upstream/mcp-trajectory-qlora-20261110/select_source.py](upstream/mcp-trajectory-qlora-20261110/select_source.py) | 1만 건 원천의 동일 계획군에서 프로필 균형을 맞춰 학습 1,000·검증 100개 선발 |
| [upstream/mcp-trajectory-qlora-20261110/validate_episodes.py](upstream/mcp-trajectory-qlora-20261110/validate_episodes.py) | 생성된 에피소드의 실행 경로·정답 근거 및 종료를 검산 |
| [upstream/mcp-trajectory-qlora-20261110/verify_source.py](upstream/mcp-trajectory-qlora-20261110/verify_source.py) | 선발한 원천의 도구 호출과 결과를 재실행해 검증 |
