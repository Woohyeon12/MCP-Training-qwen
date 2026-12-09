# 학습 데이터는 어떻게 만들었나

실험에는 세 종류의 생성기가 있다. 첫 번째는 도구 호출 계획을 한국어 사용자 질문으로 바꾼다. 두 번째는 질문을 단계별로 실행하며 SFT에 쓸 모델 응답을 만든다. 세 번째는 학습된 알파의 실제 실행에서 GRPO가 다시 풀 상태를 고른다.

## 1. 사용자 질문 생성

| 순서 | 코드 | 입력 → 산출물 |
|---|---|---|
| 1 | [build_specs.py](../generation/questions/build_specs.py) | 동결 MCP와 대상 기업·문서 → 의존관계가 있는 호출 계획과 조회 결과 |
| 2 | [expand_question_variants.py](../generation/questions/expand_question_variants.py) · [select_balanced.py](../generation/questions/select_balanced.py) | 기초 계획 → 질문 표현·조건의 변형과 분할별 표본 |
| 3 | [mcp_prompt_profiles.py](../generation/questions/mcp_prompt_profiles.py) · [generate_questions.py](../generation/questions/generate_questions.py) | 검증된 요구사항·시나리오·작성 프로필 → GPT-OSS 질문 초안 |
| 4 | [review_questions.py](../generation/questions/review_questions.py) · [export_dataset.py](../generation/questions/export_dataset.py) | 초안 → 질문이 추가한 요구, 빠진 조건, 모호한 참조를 심사한 입력·이력 파일 |

초기 1만 건의 원본 분할은 학습 8,000건, 검증 1,000건, 시험 1,000건이다. 당시 내보낸 입력과 호출 이력이 비공개 저장소에 있다. 사용자 질문 1건을 다시 생성하려면 공개 코드 저장소에서 실행한다. 포트는 호환되는 GPT-OSS 서버의 실제 포트로 지정한다.

~~~bash
python pipeline.py run --work /root/swh_works questions -- --port 8000 --limit 1 --concurrency 1 --batch-size 1 --generation-dir generation_pilot
~~~


### 학습·검증·시험 수량 조절

[표본 선택기](../generation/questions/select_balanced.py)는 각 분할 안에서 원천 계획과 작성 프로필에 표본을 배분한다. 기본값은 학습 8,000건·검증 1,000건·시험 1,000건이다. 다른 규모는 `--train`, `--val`, `--test`로 지정한다. 후보가 배분 조건을 충족하지 못하면 부족한 수를 보고한다.

원본 10만 후보 풀이 없는 환경에서도 비공개 릴리스에 저장된 1만 건을 후보로 다시 선발할 수 있다. 아래는 코드 저장소에서 복원 디렉터리와 별도의 출력 디렉터리를 지정하는 예다. `QDIR`에는 `pipeline.py run --show`가 표시하는 질문 생성기 디렉터리를 지정한다.

~~~bash
python pipeline.py run --work "$WORK" --show questions
python pipeline.py run --work "$WORK" select -- \
  --bases "$QDIR/private" --variants "$QDIR/private_10k" \
  --output "$OUT/plans" --generation "$OUT/questions" --report "$OUT/selection.json" \
  --train 4000 --val 500 --test 500
~~~

## 2. SFT 대화 1,000 → 2,000 → 5,000건

| 단계 | 코드 | 기준 |
|---|---|---|
| 기준 문항 선발 | [select_source.py](../generation/trajectory/select_source.py) · [generate.py](../generation/trajectory/generate.py) | 기초 계획마다 하나의 문항을 선정한다. 도구 수와 병렬·직렬·혼합 그래프 유형을 맞춘다. |
| 근거를 연결한 학습 1,000건 | [build_sources.py](../generation/supervision/base/build_sources.py) · [author.py](../generation/supervision/base/author.py) · [teacher_base.py](../generation/supervision/extension/teacher_base.py) | 보존 문항을 재사용하고, 새 문항·완료 판단·복구 턴을 작성한다. 교사는 현재까지 받은 결과만 보고 행동을 제안한다. |
| 검산·표시·압축 | [prepare_masked.py](../generation/supervision/base/prepare_masked.py) · [compress.py](../generation/supervision/compress.py) | 동결 MCP에서 호출을 재실행하고, 잘못된 턴을 손실에서 제외한다. 이미 제시한 동일 근거의 중복을 제거한다. |
| 신규 1,000건 | [build_expansion.py](../generation/supervision/extension/build_expansion.py) · [작성기](../generation/supervision/extension/author.py) · [prepare_expanded_training.py](../generation/supervision/extension/prepare_expanded_training.py) | 기존 1,000건과 검증셋을 유지한 채 새 질문과 호출 그래프를 합쳐 2,000건을 만든다. |
| 신규 3,000건 | [build_sources.py](../generation/supervision/combined/build_sources.py) · [audit_sources.py](../generation/supervision/combined/audit_sources.py) · [작성기](../generation/supervision/combined/author.py) · [pack.py](../generation/supervision/combined/pack.py) | 같은 질의 경로 중복과 검증·평가 식별자 겹침을 검사하고, 원래 2,000건의 토큰도 보존한다. |

마지막 3,000건의 질문 중 2,042건은 OSS 표현을 채택했고, 958건은 교사가 제안한 표현이 검수를 통과하지 못해 검증된 요구 명세로 조립했다. 행동 턴에서도 코드로 검산한 대체 응답 1,802개를 사용했다. 질문 수와 행동 턴 수는 다른 단위다. 이 값은 비공개 저장소의 5,000건용 [검수 기록](https://github.com/Woohyeon12/MCP-Training-qwen-data/blob/main/training/supervised/audit.json.gz)에서 확인할 수 있다.

**생성 순서.** KTL 경로에 복원한 뒤 아래 명령을 공개 코드 저장소에서 실행한다. 원래 생성기는 이전에 채택한 개별 문항을 다시 사용한다. 신규 생성을 시험하려면 저장본을 보존하고 별도 작업 복사본에서 해당 생성 상태를 준비한다. `expansion/teacher_base.py`의 모델 별칭·서빙 주소와 Qwen 토크나이저 경로는 실행 환경과 일치해야 한다.

~~~bash
python pipeline.py run --work /root/swh_works sources
python pipeline.py run --work /root/swh_works audit-sources
python pipeline.py run --work /root/swh_works author -- --workers 1 --pilot
python pipeline.py run --work /root/swh_works author -- --workers 8
python pipeline.py run --work /root/swh_works pack
~~~

산출물은 `cases5000_e1/delivery/train.messages.jsonl`, `val.messages.jsonl`, `data/*.i32`, `data/*.index.json`, `DATA_AUDIT.json`이다. 지도 대상 턴은 `supervised_message_indices`, 제외 턴은 `masked_assistant_indices`에 기록한다. 사용자·도구 메시지, 미래 결과는 학습 정답 역할을 하지 않는다.

## 3. 알파 오답에서 학습 문항 선발

| 단계 | 코드 | 산출물 |
|---|---|---|
| 오류 지점 재현 | [error_mining.py](../feedback/sampling/error_mining.py) · [train_replay.py](../feedback/workflow/train_replay.py) | 알파가 본 학습 입력과 동결 MCP 응답, 처음 실패한 턴 |
| 피드백 SFT | [adaptive_review.py](../feedback/reviews/adaptive_review.py) · [balanced_teacher.py](../feedback/sampling/balanced_teacher.py) | 개별 리뷰·일반화한 편집 지시와 검증된 교정 행동 |
| 최신 GRPO 200건 | [cohort.py](../training/grpo/cohort.py) · [verify.py](../training/grpo/verify.py) | 고유 오답 100건, 보존할 기존 정답 100건의 선택 명세와 상태 |
| 재탐색·학습·비교 | [rollouts.py](../training/grpo/rollouts.py) · [fit.py](../training/grpo/fit.py) · [compare.py](../training/grpo/compare.py) | 동결 알파의 샘플, 보상, 새 어댑터와 1,500문항의 쌍별 판정 |

원본 대화와 실제 알파 1,000건, GRPO 선발 200건의 파일 경로와 설명은 [비공개 데이터 색인](https://github.com/Woohyeon12/MCP-Training-qwen-data/blob/main/FILES.md)에 있다.
