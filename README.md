# Qwen MCP 도구 호출 학습

Qwen3.5-35B-A3B가 요청에 맞는 MCP를 선택하고, 앞선 조회 결과를 후속 호출의 인수로 사용하고, 필요한 자료를 확보한 시점에 종료하도록 학습한 KTL 실험 코드다. 학습 질문·응답과 평가 정답은 권한이 필요한 [원본 데이터 저장소](https://github.com/Woohyeon12/MCP-Training-qwen-data)에 있다.

## 어디서 시작할까

| 작업 | 진입점 |
|---|---|
| 학습 데이터 생성 방식을 읽거나 다시 실행 | [데이터 생성 안내](docs/DATA_GENERATION.md) |
| 사용자 질문을 만드는 OSS 프롬프트 확인 | [질문 생성 지시와 프로필](upstream/mcp-tool-policy-study-20261103/release_v2_10k/mcp_prompt_profiles.py) |
| 도구 선택·근거·종료를 포함한 학습 응답 생성 | [응답 작성기](upstream/mcp-evidence-linked-qlora-1000-20261113/author.py) |
| 학습 설정 후보 생성 및 QLoRA 훈련 | [설정 탐색](src/search.py) · [학습 드라이버](support/ktl_train.py) |
| 학습 오답을 분석하고 교정 지시를 수정 | [OSS 리뷰](refinement/adaptive_review.py) · [학습 턴 교정](refinement/balanced_teacher.py) |
| 정답 100건과 오답 100건으로 GRPO 업데이트 | [표본 선발](ops/grpo_v3_200/cohort.py) · [보상](ops/grpo_v3_200/rules.py) · [학습](ops/grpo_v3_200/fit.py) |
| 1,500문항 평가 및 알파와 문항별 비교 | [실행 평가](src/benchmark1500.py) · [교정 채점](results/practical-v3-20261209/grade_v3.py) · [쌍별 비교](ops/grpo_v3_200/compare.py) |
| 각 소스·설정·테스트 파일의 역할 확인 | [전체 파일 색인](FILES.md) |

## 데이터와 실행 순서

1. 기업·특허·논문·뉴스의 동결된 MCP 조회 결과로 선행관계와 정답 호출 경로를 만든다. OSS가 사용자 질문과 단계별 행동을 작성한다. 검증기는 실제 조회 결과와 인수, 호출 순서, 종료 여부를 대조한다.
2. SFT용 대화 5,000건에서 저장된 학습 순서의 첫 1,000건을 뽑아 기준 알파를 학습했다. 1주기 01번의 설정은 2에포크, 학습률 2e-5다. 검증 대화 100건과 개발 평가 1,500건은 용도가 다르다.
3. 알파를 학습 분할에서 실행해 오답이 발생한 턴과 정답을 유지해야 하는 턴을 선발한다. 피드백 SFT는 교정된 결정에 지도 손실을 준다. GRPO는 당시 이력에서 다시 생성한 행동을 동결 MCP로 실행해 상대 보상과 기준 정책 KL을 계산한다.
4. 200문항 GRPO 조건은 고유 오답 100건과 정답 100건을 사용한다. 상태별 재탐색 예산은 4·8·16회이며 200문항을 누적해 한 번 갱신한다. 같은 1,500문항에서 알파의 기존 정답을 잃은 문항과 새로 맞힌 문항을 짝지어 비교한다. 39문항 교정 전후의 입력과 채점 기록은 별도로 식별한다.

## 원본 검증과 복원

검증·복원 도구는 Python 3.11 이상 표준 라이브러리로 실행한다. 두 저장소를 같은 상위 폴더에 내려받은 뒤 코드 저장소에서 실행한다. 복원 대상은 두 체크아웃과 분리한 새 디렉터리를 지정한다.

~~~bash
python tools/datasets.py verify --data ../MCP-Training-qwen-data
python tools/datasets.py restore --data ../MCP-Training-qwen-data --work ../ktl-replay
~~~

복원기는 압축본과 원본 바이트의 SHA-256을 확인한다. 학습 데이터와 동결 MCP를 원래 상대 경로에 배치하고, 평가기가 참조하는 고정 파일을 복원한다. 공용 체크아웃의 장비 UUID는 실행자 장비에 맞게 설정한다. 비공개 원본에는 KTL 당시 값이 있다.

공개 생성기의 문구 중 실제 질문·답변과 겹치는 값은 비공개 자료 파일로 분리했다. 코드 체크아웃에서 해당 생성기를 직접 실행하려면 `MCP_PRIVATE_DATA`에 비공개 저장소 경로를 지정한다. 공개 파일의 원문 대조를 다시 실행할 수 있다.

~~~bash
python tools/audit_public.py --code . --data ../MCP-Training-qwen-data
~~~

**GPU 실험 조건.** 원래 제어기는 Linux의 `/root/swh_works` 경로, 승인된 단일 GPU, 지정 Docker 이미지, Qwen 및 GPT-OSS 모델 파일, 기준 알파 어댑터를 확인한다. 모델 가중치·Docker 이미지·가상환경은 별도 설치 자산이다. 기존 실험을 재실행하려면 해당 환경과 선행 실행 기록을 준비해야 한다. 고정 1,500문항은 후보 선택에도 반복 사용한 개발 평가다.

~~~bash
cd /root/swh_works/ktl/training/mcp-qlora-search
python3 -B ops/grpo_v3_200/start.py
~~~
