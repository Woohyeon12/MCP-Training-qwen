# MCP Training · Qwen

**[전체 파이프라인과 개발 기록](docs/README.md)** · [학습](docs/training.md) · [MCP 실행](docs/runtime.md) · [성능 평가](docs/evaluation.md) · [실험 이력](docs/history.md) · [실패 사례](docs/failures.md) · [집계 CSV](docs/metrics/README.md)

개발 기록은 이 저장소에서 실행할 수 있는 코드와 후속 실험 환경을 구분한다. 아래 실행 안내는 공개 코드 기준이다.

## Windows에서 MCP TEST 시작

1. 이 저장소를 내려받고 맨 위 폴더의 **`MCP TEST.cmd`** 를 더블클릭한다.
2. 첫 실행에 열린 `.env`에서 자료 폴더, SSH 별칭과 원격 경로를 확인하고 저장한다. 실행 창으로 돌아가 Enter를 누른다.
3. 설치와 연결 검사가 끝나면 기본 브라우저에서 [MCP TEST](http://127.0.0.1:8766/)가 열린다. 다음부터 같은 파일을 실행하면 된다.

PC에 읽기 전용 자료와 SSH 연결 권한이 필요하다. 서버의 추론 워커와 모델은 미리 준비한다. [설정 예시](.env.example)와 [최초 설치 및 문제 해결](chat/README.md#windows-자동-설치)을 참고한다.

브라우저용 [MCP TEST](chat/README.md)는 PC의 읽기 전용 SQLite와 SSH로 연결한 추론 서버를 사용한다. 멀티턴 문맥 선택, 복수 조건 검색, 기업별 문서 비교와 인용 검증은 [채팅 실행 경로](chat/README.md#질문-처리)에 있다. 아래 내용은 데이터 생성·학습·평가와 표준 입출력 서버에 적용된다.

질문에 답하려면 자료가 필요한지 먼저 판단한다. 자료가 필요하면 읽기 전용 도구를 호출하고, 결과를 확인한 뒤 다음 행동을 선택한다. 데이터 생성, QLoRA SFT, GRPO, 평가, MCP 서버가 같은 [도구 정의](core/schema.py)와 [실행 상태 검사](core/trajectory.py)를 사용한다.

## 질문 처리

```text
ask(question, context?)
  ├─ answer   → 원문을 대화 모델에 전달 → 일반 답변
  ├─ clarify  → 부족한 조건 또는 지원 범위 안내
  └─ plan     → 도구·인수·선행관계 검사
                  ↓
               조회 또는 계산 → 결과 관찰 → 다음 호출
                  ↓                          ↑
               미완료 작업이 남으면 ─────────┘
                  ↓
               종료 검증 → 표 반환 또는 인용 근거를 포함한 요약
```

[라우터](serving/routing.py)가 정책 출력을 읽고 [서버](serving/server.py)가 답변 경로를 실행한다. 일반 대화와 조건 확인에는 SQLite를 열지 않는다. 잘못된 계획을 임의의 일반 답변으로 바꾸지 않는다. 결과의 `route`, `state`, `timing.source_reads`, `trace`로 분기와 실제 읽기 횟수를 구별할 수 있다.

[config/model.json](config/model.json)의 `serve.mode`로 입력 형식을 정한다.

| 모드 | 첫 결정 | 후속 행동 |
| --- | --- | --- |
| `trajectory` | 학습한 모델이 `plan`, `update`, `tool_calls`를 출력 | 관찰 결과의 식별자와 필드 경로를 확인하고 다음 호출을 작성한다. 완료 시 빈 호출 배열로 끝낸다. |
| `steps` | 기본 모델이 `{"route":"answer"}`, `{"route":"clarify","reason":"…"}` 또는 `{"steps":[…]}` 중 하나를 출력 | 명시한 계획을 검증하고 실행한다. 오류가 있으면 한 번 다시 요청한다. |

`trajectory`에서 `answer`와 `clarify`는 독립된 제어 동작이다. 정책은 결정과 종료를 학습하고, 답변 본문은 별도의 `writer`가 작성한다. 결과를 계산할 때는 반환된 표 전체를 사용한다. 모델이 관찰하는 미리보기에는 최대 12행과 생략 여부가 포함된다.

## 공통 실행기와 설정

[계획 검증](core/schema.py)에서 도구 인수와 참조 순서를 검사하고 [공통 실행기](core/executor.py)에서 선행 결과를 인수에 연결한다. [학습 자료 생성](generation/dataset.py)은 조회 근거를 고정하고 [학습과 평가](core/replay.py)는 고정한 근거로 같은 연산을 다시 실행한다. [서비스](serving/engine.py)는 읽기 전용 자료를 조회하고 표시용 표와 설명을 작성한다. 도구를 추가할 때는 [조회 조건 연결](tools/query.py), [저장소](tools/store.py), [MCP 등록](serving/tools.py)과 [경로 비교 테스트](tests/test_sources.py)를 함께 확인한다.

| 변경할 내용 | 파일 |
| --- | --- |
| 모델, 로컬 포트, SSH 경로, 브라우저 모델 선택 | [model.json](config/model.json) |
| 생성 분포, 깊이, SFT, GRPO 후보와 주기 | [training.json](config/training.json) |
| 채점 가중치, 부분점수와 난도 기준 | [evaluation.json](config/evaluation.json) |
| 최대 단계, 미리보기, 토큰 예산, 캐시와 시간 제한 | [execution.json](config/execution.json) |
| 자료 파일명, 조회 한도, 임베딩 | [tools.json](config/tools.json) |
| 생성, 경로 선택, 실행계획, 근거 판별과 요약 지시 | [prompts](prompts/) |

이미 시작한 학습에는 실행 당시 설정을 사용한다. 학습 조건을 변경하면 새 `--run` 디렉터리로 시작한다. `news_values`를 포함한 정답 생성에는 로컬 `serve.writer`가 필요하다. 작성 모델은 기사 후보 중 번호를 고르고 코드는 원문에 있는 지표명, 기간과 단위를 확인한다. 선택 근거가 부족하거나 충돌하면 정답 생성을 중단한다.

## 실행 준비

실행 중인 학습의 상태와 비교 집계는 아래 명령으로 확인한다. `--run`을 생략하면 Docker의 `mcp.run` 라벨이 있는 실행 컨테이너를 찾는다. 해당 라벨은 실험 폴더의 절대 경로여야 한다. 라벨 이름은 `MCP_RUN_LABEL`로 지정한다. 선택 가능한 컨테이너가 없거나 여러 개이면 실행 폴더를 직접 지정한다.

```bash
python -B pipeline.py status --run private/run
python -B pipeline.py status --run private/run --compare
```

웹 화면, VS Code와 `python pipeline.py mcp` 명령은 같은 PC 클라이언트를 쓴다. [배포와 연결 검사](chat/README.md#모델-연결)에서 원격 코드와 모델 연결을 먼저 확인한다. 상태 명령과 배포 명령은 학습을 시작하거나 중지하지 않는다.

Python 3.12 기준이다. 학습 GPU와 MCP 클라이언트는 별도 환경으로 운영할 수 있다. 원본 질문, 문서, 정답, SQLite 파일, 모델과 어댑터는 각자 권한이 있는 환경에서 준비한다. 이 저장소에는 로컬 자료를 읽는 코드와 검증용 가상 사례만 포함한다.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python pipeline.py --help
```

| 입력 | 사용 단계 | 내용 |
| --- | --- | --- |
| `MCP_DATA_DIR` | 생성·서빙 | 기본값은 저장소 아래 `data`. 읽기 전용 `test.sqlite`에 자료 범위와 문서 색인이 있어야 한다. 기업 지표에는 `companies.sqlite`와 단위 대조용 `finance_checks.json`도 필요하다. |
| `MCP_FINANCE_CHECKS` | 재무 | 단위 대조 파일의 별도 경로를 지정할 때 사용한다. |
| `MCP_EMBED_MODEL` | 유사도 | 로컬 임베딩 모델 디렉터리. 기본값은 `models/bge-m3`. 해당 기능에는 PyTorch와 Transformers가 필요하다. |
| `--data` | 감사·학습 | `train.json.gz`, `validation.json.gz`, `pool.json.gz`, `unseen.json.gz`, `manifest.json`이 있는 비공개 폴더. 각 압축 파일은 JSON 배열이다. |
| `--test` | 분리 검사·최종 평가 | 별도 동결 시험 자료. 후보 선별과 모델 선택에 사용하지 않는다. |
| `--base` | 학습 | 로컬 Qwen3.5-35B-A3B 모델 및 토크나이저 경로. |

기존 동결 자료가 있으면 생성 단계를 건너뛰어도 된다. 조회 어댑터는 [자료 저장소](tools/store.py)와 [기업 지표](tools/business.py)의 스키마를 따른다. 새 DB를 구축하거나 운영 DB에 연결하는 기능은 제공하지 않는다.

## 생성과 검산

[생성 지시](prompts/author.txt)와 [학습·실행 지시](prompts/trajectory.txt)를 분리했다. GPT-OSS 120B를 사용할 경우 로컬 `/v1/completions`에 `config/training.json`의 `generation.model` 이름으로 준비한다. 생성 입력은 JSONL 한 줄에 한 문항이다. 각 줄에 `split`, `stratum`, `depth`와 생성용 `brief` 또는 검토한 `question`·`steps`를 넣는다. 후속 질문은 직전 표를 만드는 `setup` 배열을 함께 넣는다.

```jsonl
{"split":"train","stratum":"route","depth":0,"brief":"조회가 필요 없는 업무 문서 작성 요청"}
{"split":"pool","stratum":"user","depth":1,"question":"2022년부터 2024년까지 연도별 특허 출원 건수","steps":[{"op":"patent_count","years":[2022,2024]}]}
```

위 두 줄은 형식 예시다. 실제 입력은 설정 파일의 수량과 깊이별 배분을 충족해야 한다. `by_depth`의 첫 칸은 조회가 없는 깊이 0이다. 실제 깊이는 단계 수와 무관하게 가장 긴 선행 경로로 계산한다.

| 분할 | 기본 건수 | 용도 |
| --- | ---: | --- |
| train | 3,000 | SFT 학습. 대화·조건 확인 300건 포함 |
| validation | 300 | SFT와 GRPO 비교 |
| pool | 6,000 | 학습 문항에서 복구 가능한 오류와 유지할 정답 탐색 |
| unseen | 200 | 별도 분포의 성능 저하 검사 |
| test | 500 | 평가 대상이 정해진 후 세 모델을 같은 질문으로 비교 |

```bash
python pipeline.py generate --briefs private/briefs.jsonl --data private/splits --test private/test.json.gz
python pipeline.py audit --data private/splits --test private/test.json.gz
python pipeline.py export --data private/splits --test private/test.json.gz --output private/messages
```

`generate`는 각 조회 결과를 고정하고 교사 실행을 재생한다. 중단한 생성은 같은 인수로 다시 실행한다. 이후 세대에는 `--feedback private/run/probes.jsonl`을 추가할 수 있다. 훈련 후보의 오류 유형별 빈도만 교정 문항 작성에 전달한다. 질문 문구의 의미와 요약 품질은 별도 검토 대상이다.

## 학습과 평가

[학습 의존성](training/requirements.txt)은 학습 워커의 설치 버전을 기록했다. CUDA 호환 PyTorch 환경에서 GPU 한 장만 노출한 뒤 실행한다. `train`은 SFT 프로세스가 정상 종료되면 GRPO 프로세스를 시작한다. 각 단계만 실행할 때는 `train`을 `sft` 또는 `grpo`로 바꾼다.

```bash
python -m pip install -r training/requirements.txt
python pipeline.py train --data private/splits --test private/test.json.gz --base models/qwen --run private/run
```

- SFT는 NF4로 적재한 모델의 언어 계층에 LoRA를 적용한다. 사용자 질문과 도구 관찰은 손실 계산에서 제외한다. 설정한 문맥 길이나 턴 예산을 초과하면 학습을 중지한다.
- GRPO는 후보별 8회 탐색 후 성공이 없으면 16회, 성공이 1~2회면 8회 더 탐색한다. 전부 실패한 사례는 검토 목록에 남긴다. 복구 가능한 320건과 정답 유지 80건을 목표로 선별한다. 수량이 부족하면 갱신을 중지한다.
- 갱신 시 현재 정책에서 다시 표본을 생성한다. 성공과 보상 차이가 있는 그룹의 경로 보상과 턴별 보상을 결합한다. 각 주기의 시작 가중치에 대한 KL 항과 기존 정답 유지 손실을 함께 사용한다.
- [기본 일정](training/cycles.py)은 10주기다. 주기별로 오류 후보 32건과 정답 유지 8건을 배정하고 검증 30건으로 다음 주기의 시작 가중치를 정한다. 8개씩 생성하며 누적 16·32·64·100회에서 갱신에 쓸 수 있는지 확인한다. 실패 경로에는 양의 학습 신호를 주지 않는다. 주기별 검증을 마친 뒤 전체 검증과 별도 조합 검사로 채택 여부를 결정한다.
- `validation.json`에 선택 근거를, `comparison.md`와 `comparison.json`에 기본·SFT·GRPO의 문항별 정오 변화와 누락을 기록한다. 측정 범위는 호출, 인수, 결과, 근거 연결과 종료다. 모델은 자동 배포하지 않는다.

### 저장한 응답 다시 채점하기

```bash
python pipeline.py evaluate --panel private/test.json.gz --baseline private/run/scores/base-locked.json --candidate private/run/scores/grpo-locked.json
```

[오프라인 재채점](evaluation/runner.py)은 문항과 응답 ID를 맞춰 원본 호출과 종료를 다시 검사한다. 응답 시간은 최초 측정값이다. 모델 추론이나 최종 서술의 품질 평가는 별도다. 이 명령은 결과를 표준 출력에만 쓴다.

## MCP 실행

[서버](serving/server.py)는 표준 입출력 방식이다. MCP 클라이언트에 `python`과 인수 `/절대경로/pipeline.py serve`를 등록한다. 모델은 로컬에서 별도로 실행하고 `serve.port`의 `/v1/chat/completions`에 연결한다. 모델 이름은 `serve.planner`와 `serve.writer`에 맞춘다. 기본 모델 하나로 시험할 때는 두 이름에 같은 모델명을 쓰고 모드는 `steps`로 설정한다.

```bash
python pipeline.py serve
```

`capabilities`로 도구 인수를, `coverage`로 수록 범위를 확인한다. `ask`는 자연어 입력을 받고 `analyze_records`는 검증할 JSON 계획을 받는다. 후속 분석은 직전 응답의 `reportKey`를, 이전 결과 요약은 `recapKey`를 `context`에 보낸다. 독립 질문에는 이전 키를 보내지 않는다. 직접 조회 도구에는 모델이 필요하지 않으며, 요약·지표 문장 판별에는 작성 모델이 필요하다.

## 코드 위치

| 디렉터리 | 역할 |
| --- | --- |
| [core](core/) | 도구 계약, 표 계산, 재생 식별자, 실행 상태와 근거 검사 |
| [generation](generation/) | 생성 지시 조립, GPT-OSS 요청, 자료 고정, 분할 검수 |
| [training](training/) | 토큰 마스킹, SFT, 후보 탐색, 보상과 갱신, 주기별 채택 |
| [evaluation](evaluation/) | 동결 문항 채점, 모델 비교와 보고서 |
| [web](web/) | 브라우저 화면, 차트, 내보내기 |
| [serving](serving/) | 경로 결정, MCP 도구 등록, 계획 실행, 근거 요약과 결과 보관 |
| [tools](tools/) | 로컬 문서, 재무·기술, 저자 소속과 기사 속 수치 조회 |
| [tests](tests/) | 대화 분기, 근거 연결, 조기 종료, 분할 및 후보 선별 검사 |
| [chat](chat/) | MCP TEST 웹 화면, SSH 연결, 로컬 자료 조회, 단계별 결과와 내보내기 |
