# MCP TEST에서 질문이 결과가 되기까지

[전체 흐름](README.md) · [실험 이력](history.md) · [서비스 실패 사례](failures.md) · [지표 모음](metrics/README.md)

이 문서는 브라우저가 받은 질문 한 건을 실행 기록과 대조하는 방법을 설명한다. 경로는 저장소 루트 기준이다. 공개 코드로 따라갈 수 있는 부분에는 링크를 달았다. **비교 실험**으로 표시한 내용은 후속 실험에서 변경한 동작이며, 파일 이름은 당시 실행 기록과 대조할 때 쓴다.

| 실행 경로 | 시작점 | 구별할 점 |
| --- | --- | --- |
| 공개 표준 입출력 서버 | [serving/server.py](../serving/server.py) | `serve.mode`로 학습 정책의 `trajectory`와 일괄 계획 `steps`를 선택한다. |
| 공개 브라우저 앱 | [chat/server.mjs](../chat/server.mjs) → [bridge/workflows.mjs](../chat/bridge/workflows.mjs) | `/api/app` 버전 5. 기본 35B와 채택된 GRPO가 워커 하나를 공유한다. 기본, GRPO, 비교 모드를 선택할 수 있다. `ask_ktl_alpha`는 호환용 MCP 도구 이름이다. |
| 비교 실험 | 같은 HTTP 경로에 별도로 배치한 앱 | `/api/app` 버전 4. 기본 35B와 지정된 GRPO 어댑터를 나란히 실행한다. 요구사항 분해와 외부 경제지표 연결을 추가했다. |

공개 앱의 설치 조건과 명령은 [채팅 실행 안내](../chat/README.md)에 있다. 비교 탭의 모델 이름만으로 새 학습에서 채택된 가중치를 확인할 수 없다. 실험에서는 모델 식별자와 채택 기록의 가중치 지문을 대조한다. 비교 화면은 요청 두 개를 함께 보내고 GPU에서 한 번에 하나씩 추론한다. 각 응답에서 대기 시간과 추론 시간을 따로 확인한다. 세 모델을 평가하는 절차는 별도로 실행한다.

## 1. 요청과 응답이 오가는 길

```mermaid
flowchart TD
    UI["질문 · 선택한 표 · 최근 문답"] --> API["PC의 HTTP 서버"]
    API --> B{"요청 종류"}
    B -->|대화| Q["MCP 질문 도구"]
    B -->|직접 조회| D["등록 도구와 인수 검사"]
    Q --> P{"문맥과 목적 판단"}
    P -->|대화 또는 추가 확인| A["일반 답변 · 확인 질문"]
    P -->|기존 자료| C["저장한 표와 인용 근거"]
    P -->|새 조회| G["실행계획과 선행 입력 검증"]
    C --> G
    C --> W["근거 선택과 서술"]
    D --> R{"자료 읽기"}
    G --> R
    R --> L["PC의 읽기 전용 SQLite"]
    R -. 비교 실험의 공개 지표 .-> E["EconDash MCP"]
    L --> T["조회 결과 · 출처 · 범위"]
    E --> T
    T --> X["계산과 선별"]
    X -->|선택한 연도나 대상이 필요할 때| G
    T --> W
    X --> W
    X --> V["결과와 요구사항 대조"]
    T --> V
    W --> V
    V --> H["유효한 표와 근거 보관"]
    H --> O["화면 · 내보내기"]
    A --> O
```

1. [web/app.js](../web/app.js)의 `submit → askModels → ask`가 질문을 보낸다. [web/dialogue.mjs](../web/dialogue.mjs)의 `chatDialogue`가 현재 대화에서 참조 가능한 기록을 고른다.
2. [server.mjs](../chat/server.mjs)는 루프백 주소로 수신하고 호스트·출처·본문 형식을 검사한다. `POST /api/chat`은 줄 단위 JSON으로 진행 상태, 실행계획, 중간 결과, 최종 결과 또는 오류를 보낸다. 연결 유지 메시지인 `heartbeat`는 조회 성공을 뜻하지 않는다.
3. [mcp.mjs](../chat/mcp.mjs)의 `KtlMcp.initialize`가 SSH 표준 입출력으로 MCP 초기화와 `tools/list`를 수행한다. `call`은 등록된 도구에 `tools/call`을 보낸다. [bridge/live.mjs](../chat/bridge/live.mjs)의 `catalog`가 도구 설명과 입력 스키마로 직접 조회 양식을 만든다. 직접 조회는 사용자가 지정한 인수를 사용하므로 자연어 계획기의 성능 측정에서 구분한다.
4. [remote/live_mcp.py](../chat/remote/live_mcp.py)의 `ask_ktl_alpha → respond`가 대화 문맥, 계획, 조회, 근거 작성과 반환을 관리한다. `generate`가 채팅 템플릿으로 입력을 만들고 [resident.py](../chat/remote/resident.py)가 상주 추론 워커에 연결한다. 학습이나 평가 중인 장치는 요청을 거절할 수 있다. 비교 실험에서는 모델별 성공·대기·오류와 시간을 따로 기록한다.
5. [remote/live_stdio.py](../chat/remote/live_stdio.py)의 `relay`와 `Reader`가 MCP 메시지와 자료 읽기 요청을 분리한다. [bridge/sources.mjs](../chat/bridge/sources.mjs)의 `sources`가 PC의 Python 조회기에 요청을 전달한다. DB 파일은 PC에 보관하고 질문과 분석에 필요한 문서 발췌·표는 원격 추론 서버로 보낸다.

**카운터를 해석할 때** 대화 한 번이 MCP 질문 도구 호출 한 번을 만들 수 있다. 그 안에서 계획 한 단계가 기업 명부와 출원 수를 각각 읽거나, 이미 읽은 같은 인수를 재사용할 수 있다. 화면의 `trace`는 실행기가 기록한 자료 요청이다. HTTP 요청 수, MCP 프로토콜 메시지 수, SQLite 문장 수, 모델 생성 횟수를 각각 분리해 본다.

## 2. 대화 기억과 근거 기억

| 보관 위치 | 저장하는 내용 | 실패할 수 있는 조건 |
| --- | --- | --- |
| 브라우저 `sessionStorage` | 현재 탭의 대화와 표시용 답변 | 탭 종료, 포트 변경, 브라우저 저장 공간 제약 |
| 브라우저 `localStorage` | 사용자가 따로 저장한 조회 조건과 계획 | 조건을 다시 실행하면 자료 버전에 따라 결과가 달라진다. |
| [serving/cache.py](../serving/cache.py) | 서버 프로세스의 표와 요약용 근거. `reportKey`는 결과 표, `recapKey`는 이전 답변 근거를 가리킨다. | 기본 유효 시간은 마지막 접근 후 8시간이다. 256개 항목 또는 직렬화 크기 합계 96 MiB를 초과하면 오래된 항목부터 밀려난다. 서버 재시작 시 사라진다. |

`recentHistory`는 최근 문답 최대 6개를 최신순으로 예산에 넣고 시간순으로 복원한다. 전송 예산은 24,000바이트이고 답변 발췌는 문답당 최대 1,200자다. 사용자가 직접 선택한 표는 명시적 입력이다. 자동으로 포함된 이전 표는 후보로 남는다. 비교 실험에서는 두 모델의 대화 후보와 결과 키를 분리한다.

[serving/context.py](../serving/context.py)의 `TurnContext.attach`가 모델에 대화와 사용 가능한 표의 정보를 전달하고 `resolve`가 선택을 검증한다. 모델에게는 캐시 키를 주지 않는다. `turn`은 발화 번호, `table`은 그 발화의 표 번호, `item_index`는 항목 번호다. `from`은 이번 실행의 선행 단계 번호다. 이 네 번호를 혼동하면 근거 설명을 부탁했을 때 엉뚱한 과거 발화가 나온다.

- 일반 대화는 `answer`, 문장 이어 쓰기는 `continue`, 과거 발화 인용은 `quote`에서 처리한다. 확인 질문과 그에 대한 응답도 별도로 보관한다.
- 조건을 바꿔 다시 검색하면 `query`, 저장한 표에서 계산하면 `table`로 분기한다. 기존 결과를 분석할 때는 제목, 본문, 특정 근거 번호 등 필요한 범위를 정한다.
- [serving/memory.py](../serving/memory.py)의 `remember`가 유효한 중간 표를 독립적으로 보관한다. 마지막 서술이 실패해도 정상 조회된 표를 재사용할 수 있다. 키가 만료되면 원래 조건으로 다시 조회해야 한다. 화면에 남은 문장을 수치표로 복원하지 않는다.

## 3. 요구사항을 도구 계획으로 바꾸는 과정

공개 앱에서 문서 비교는 [serving/brief.py](../serving/brief.py)의 `extract`와 [serving/research.py](../serving/research.py)의 `Research.run`으로 처리할 수 있다. 일반 계획은 [serving/planner.py](../serving/planner.py)의 `propose`에서 시작한다. `messages`가 [집계 지침](../prompts/planner/rollup.txt)을 포함해 모델 입력을 만들고 [bind_arguments](../serving/constraints.py)가 응답의 도구 인수를 정규화한다.

`check`는 [도구 스키마](../core/schema.py)로 인수와 선행 참조를 검사한다. [요구사항 검사](../serving/constraints.py)는 법인과 기업집단, 전체 검색과 표본을 구분한다. [계획 검증](../serving/verify.py)은 자료별 기간과 연산에 필요한 열을 확인한다. 예를 들어 기사 본문 요약에 건수 표만 연결하면 모델에 오류를 알려 다시 계획하도록 한다. [회귀 테스트](../chat/tests/planner_fixture.py)는 모델 응답만 고정하고 같은 `propose`를 호출한다.

### 비교 실험에서 바꾼 순서

1. **산출물 분해**. `live_coordinator.plan`이 `request_graph.decompose`를 먼저 호출한다. 각 작업에 유형, 산출물, 선행 작업을 담고 출처·측정 기준·참조 발화를 선택적으로 붙인다. A부터 순서대로 앞 작업만 참조한다. `GUIDE`는 최대 8개를 요청하고 `validate`의 허용 상한은 12개다. 첫 출력 형식이 잘못되면 선택 속성을 뺀 `RETRY_GUIDE`로 한 번 더 시도한다. 브라우저의 `requirementsView`는 이 결과부터 보여준다.
2. **실행 경로 결정**. `request_graph.with_tasks`가 작업표를 후속 프롬프트에 전달한다. `live_coordinator.contract`는 지표·기업군·자료 종류로 표현할 수 있는 작업을 분류한다. 정형 작업은 `live_metrics.compile_metrics`가 단계로 바꾼다. 선행 조건과 연산을 더 상세히 표현해야 하면 `live_planner.propose`를 사용한다. 조건 판정에는 모델과 규칙이 모두 관여한다.
3. **실제 입력 연결**. `live_constraints.bind_arguments`가 질문의 기간·조건과 계획 인수를 맞춘다. `request_graph.bind_inputs`는 연도 열이 있는 단일 순위 선택 단계와 후속 조회가 유일하게 연결될 때만 `period_from`을 보완한다. `check_links`는 목록·선별·해석 사이에 값이 실제로 전달되는지 검사한다.
4. **검증과 수정**. `live_contract.output`과 `live_repair.validate_columns`가 선행 표의 열을 추적한다. `live_plan.coalesce`는 인수와 의존성이 같은 중복 단계를 합치고 참조 번호를 다시 매긴다. `live_repair.localize`와 `Repair.merge`는 오류가 난 부분과 영향을 받는 단계만 수정한다. 출처 선택이나 선행 연결부터 잘못됐으면 새 계획을 요청한다. 일반 계획 재시도는 한 번이다. 분해와 지표 해석의 호출 한도는 별개다.

| 계획 요소 | 의미 | 검증해야 하는 것 |
| --- | --- | --- |
| `from` | 주 입력 표 또는 종합할 여러 표 | 열과 실제 값이 후속 도구에 맞는가 |
| `right` | 결합할 두 번째 표 | 양쪽에 필요한 키가 있고 중복 곱이 생기지 않는가 |
| `requires` | 조회 전에 확인해야 하는 단계 | 순서만 지정한 것을 자료 전달로 잘못 인정하지 않았는가 |
| `period_from` | 비교 실험에서 선행 결과로 확정한 기간 | 선택된 연도 밖의 자료가 섞이지 않았는가 |

[serving/engine.py](../serving/engine.py)의 `structure`는 선행 깊이의 최댓값에 1을 더한다. 첫 단계는 깊이 1이다. 같은 깊이에 여러 단계가 있어도 실제 스케줄러가 동시에 읽는다는 보장은 없다. 일반 `steps` 계획은 1~12단계다. 이 제한과 모델 추론 횟수, 실제 자료 요청 횟수는 서로 다르다.

## 4. 실행 중 후속 조회가 필요한 경우

**일반 표 연산**은 [serving/engine.run](../serving/engine.py), [core/executor.dispatch](../core/executor.py), [tools/query.Query](../tools/query.py)가 맡는다. 선행 결과를 단계별로 저장하고 계산이 가능하면 코드로 처리한다. 선행 표가 없으면 해당 의존 단계에 이유를 남긴다. 독립적인 다른 조회는 계속 실행할 수 있다.

**문서 조사**에서는 `live_research.resolve`가 기업명 후보를 확인한다. `Research.collect`가 기업·자료 종류별 근거를 모으고 `next_group`이 다음 자료로 연결할 조건을 구성한다. 비교 실험의 `inquiry_plan.compile_tasks`와 `live_inquiry.Investigation.run`은 기업 선별, 재무, 기간별 뉴스, 문서 조사를 선행관계에 따라 실행한다. `lookup_group`은 탐색 요청에서만 구문 일치, 단어 동시 일치, 핵심 주제 후보, 유사 후보를 구분한다. 확장한 검색은 그 한계를 표시한다.

**연도 선택 후 추가 조회**는 비교 실험의 `live_objectives.Objectives.start → advance → audit`를 따른다. 먼저 지표를 읽고 조건을 만족한 연도를 계산한다. 남은 출처가 있을 때 관측값과 선택 연도를 모델에 주고 다음 조회를 받는다. 모델은 대기 중인 출처만 선택할 수 있다. 연속되지 않은 연도는 구간별로 분리한다. `live_engine._schedule`이 이미 실행한 단계가 바뀌지 않았는지 확인한 뒤 뒤쪽에 새 단계를 붙인다.

이 경로는 `ask_json` 호출을 최대 8회로 제한한다. 관측 표가 60행 이하이고 직렬화 길이가 12,000자 이하면 전체를 보낸다. 더 크면 앞 8행으로 줄이며 여전히 너무 크면 행 내용을 제외한다. 계산은 실행기가 보유한 표를 쓴다. 요청한 출처·연도·문서 수·링크·요약의 충족 여부를 마지막에 대조한다. 모든 질문에 매 단계 모델을 호출하거나 무제한 재시도하는 구조로 이해하면 호출 수와 지연을 잘못 해석하게 된다.

## 5. 자료 범위와 계산 기준

[tools/store.py](../tools/store.py)의 `Store`는 SQLite를 읽기 전용으로 열고 `check`로 허용한 요청만 처리한다. `LocalReader`는 연결 중 자료 버전이 바뀌면 실행을 중단한다. 기업 자료를 연결할 때는 [tools/business.py](../tools/business.py)의 `Business`가 기업 색인과 문서 사본의 버전을 대조한다.

| 묻는 값 | 실제 검토 대상 | 주의점 |
| --- | --- | --- |
| 기업의 특허 출원 수 | 명부에서 기업을 식별한 후 `filings`로 집계 | 제목·초록에 기업명이 들어간 특허 문서의 수와 다르다. 공동 출원은 기업별 합계와 고유 출원번호 수를 구별한다. |
| 논문 수와 연구 내용 | `papers`의 제목·키워드·초록·소속 범위, 논문 식별자 | 소속 일치만으로 연구 주체를 단정하지 않는다. 초록을 읽을 수 없는 논문도 검색 수에는 포함될 수 있다. |
| 뉴스량과 기사 속 수치 | `news_counts`로 기사 수를 계산하고 [news_values.py](../tools/news_values.py)로 지표 주변 값과 기간을 추출한다. | 보도량 증감률과 기사 속 지표 상승률을 분리한다. 발행일과 관측 시점도 다를 수 있다. |
| 기업 규모·매출·연구개발비 | `Business.query`, `MoneyChecks.project`, `technical` | 규모는 대조한 분류를 쓴다. 매출 등은 단위를 확인해 백만원으로 환산하고, 연구개발비는 자체 백만원 정의를 따른다. 미확인 원값을 비교값으로 쓰지 않는다. 기술직 수는 연구개발 전담 인원과 구분한다. |
| 검색 전체의 집계 | 원래 조건을 보관한 `Query.rollup`과 `document_totals` | 페이지에 표시한 행 수, 전체 일치 수, 요약에 인용한 건수를 따로 센다. 표본의 전체 일치 수를 원천 전체의 통계로 확대할 수 없다. |

### 유사도와 외부 지표의 처리 범위

[tools/embeddings.py](../tools/embeddings.py)의 `similar`는 BGE-M3로 정규화한 벡터의 내적을 사용한다. 기업은 업종과 사업 설명을 비교하며 기준 기업을 선행 표로 지정하면 후보에서 제외한다. 기업 설명 벡터는 프로세스에 캐시한다. 문서 결과는 후보군 내 순위다. 공개 앱은 어휘 검색과 별도 표본을 합친다. 비교 실험은 `document_index.py`에서 만든 SQLite FTS5 색인으로 먼저 후보를 찾고 어휘 검색을 보조로 쓴다. 밀집 벡터 전수 검색이나 거래·협력 관계의 확인을 보장하지 않는다.

비교 실험의 `bridge/econdash.mjs`는 지표 ID, 국가 코드, 시작·종료 연도만 외부 MCP 도구 `get_indicator_series`의 인수로 보낸다. `checkQuery`가 허용 지표와 종료된 연도 최대 30년을 검사한다. `normalizeSeries`는 국가·지표·연간 주기·단위·출처를 검증하고 유한한 관측값만 반환한다. 세션 초기화를 재사용하더라도 새 요청은 외부 원천에서 값을 읽을 수 있다. 다시 평가할 때는 관측값과 조회 시점을 함께 고정해야 한다.

### 계산에서 결과가 달라지는 조건

[core/operations.py](../core/operations.py)의 `periods`는 기업·검색어·지표·단위 등 같은 계열의 직전 기간을 찾는다. 중간 연도가 없으면 직전 관측값을 임의로 당겨 쓰지 않는다. 증감량은 현재 값에서 직전 값을 뺀 값이다. 증감률은 증감량을 직전 값으로 나눈 뒤 100을 곱한다. 직전 값이 0이면 증감률은 미정이다. 백분율 지표의 차이는 %p와 상대 증감률을 구분한다.

비교 실험의 `calculate`는 순위 경계의 동률을 포함하고, `stats`의 표준편차는 모집단 기준이다. `join`은 다대다 결합을 거절한다. `ratio`는 양수 분모만 사용한다. 피어슨 상관계수는 공통 수치쌍이 세 개 이상이고 각 계열이 상수가 아닐 때 계산한다. 두 계열의 동행만으로 원인을 판정할 수 없다.

## 6. 서술, 검증, 출력

1. **근거 선택**. [core/planner.bind_summary](../core/planner.py)는 여러 표와 이전 `mixed` 표기를 `synthesis`에 연결한다. 자료별 단계 번호는 유지한다. [serving/citations.py](../serving/citations.py)의 `packets`와 `validate`는 문서별 근거와 인용을 확인한다. [serving/summary.py](../serving/summary.py)는 기사 본문과 논문 초록을 다룬다.
2. **종합**. [serving/synthesis.py](../serving/synthesis.py)의 `collect → writer_input → validate_answer`가 질문과 선행 결과를 묶고 결론·관찰·요청된 전망의 인용을 검사한다. 비교 실험의 이 경로는 금액·비율을 서술문에 직접 쓰는 것도 제한한다. 정확한 숫자는 표에서 확인한다. 인용 번호와 숫자 검증에 성공해도 문장 전체의 의미가 원문과 같다는 보장은 없다.
3. **종료 판단**. [serving/verify.py](../serving/verify.py)의 `record_issues`와 `verify_answer`가 실제 반환 범위와 누락을 점검한다. 비교 실험의 `result_contract.audit`는 출처나 측정 기준이 명시된 작업을 실제 행과 인용 증거에 대응시킨다. 대응 단계가 없으면 `partial`로 남긴다. 분해에서 빠진 요구, 두 속성이 모두 없는 작업, 일반 답변은 이 검사에서 놓칠 수 있다.
4. **화면과 내보내기**. `progress_channel`의 이벤트를 `web/app.js`의 `updateStream`이 반영한다. `planView`와 `answerView`가 계획, 미리보기, 상태와 답변을 표시한다. [presentation.mjs](../web/presentation.mjs)가 문서 발췌를 처리한다. [insights.mjs](../web/insights.mjs)와 [charts.mjs](../web/charts.mjs)는 계열별 그래프에 쓰는 값과 ECharts 렌더링을 담당한다. 비교 실험의 `inlineCharts`는 구성비 원형 차트에 완전한 표, 중복 없는 2~8개 범주, 음수 없는 값과 합계 100% 조건을 둔다.
5. **파일 복원**. [export.mjs](../web/export.mjs)의 `completeTables`는 긴 표의 나머지를 `/api/result`로 가져와 열과 전체 행 수를 확인한다. 만료되거나 표 구성이 바뀌면 내보내기를 중단한다. HTML 보고서, SVG 그래프와 [Excel 생성기](../chat/sources/workbook.py)가 받은 표도 원래 조회 조건의 범위에 한정된다.

## 7. 실제 실패 기록으로 확인한 병목

비교 실험의 **기본 35B 개선 후 300건**을 대상으로 저장된 응답의 `timing`, `heading`, `state`, `note`를 집계했다. 프롬프트 개발에 사용한 24건을 포함한 실행 진단이다. 채점 점수나 새로 학습한 모델의 성능과 구별한다.

| 확인한 항목 | 건수 | 해석 |
| --- | ---: | --- |
| 요구사항 분해 시도 | 300 | 처음에 통과한 175건과 재시도한 125건 |
| 분해 재시도 후에도 작업표 생성 실패 | 4 | 잘못된 작업 유형 2건, 잘못된 선행 작업 지정 2건 |
| 실행계획 재시도 기록 | 82 | 최종 계획 검증 실패 59건, 완료 6건, 일부 결과 14건, 직접 답변 3건 |
| 화면에 계획 확인 필요 표시 | 73 | 계획 검증 59건, 분해 4건, 자료 조건 7건, 생성 미완료 2건, 기업 미확정 1건 |
| 모든 최종 상태 | 300 | 완료 72건, 일부 결과 117건, 계획 확인 73건, 조건 확인 34건, 직접 답변 4건 |

분해 재시도와 실행계획 재시도는 같은 문항에 함께 나타날 수 있다. 계획 확인으로 끝난 73건은 모두 `timing.mcp_calls`가 0이었다. 이 값은 해당 응답에 계상된 호출만 뜻한다. 연결 확인이나 중단 직전의 내부 시도까지 없었다는 증거로 삼지 않는다.

| 증상 | 먼저 대조할 기록 | 변경한 부분과 남은 위험 |
| --- | --- | --- |
| 주제어를 회사로 해석해 코드 하나를 요구함 | 기업 범위, 주제어, 계획의 첫 조회 | 명부·업종·사업 설명과 문서 조건을 분리했다. 약칭이 여러 법인을 가리킬 때는 확인이 필요하다. |
| 단순 건수에 긴 원문 요약이 붙음 | `proposed_ops`, `rollup`, `matched`, `rag_calls` | 전체 집계와 문서 요약을 분리했다. 계획 자체가 사용자의 의도를 잘못 분류하면 후속 검사에서 놓칠 수 있다. |
| 선행 순위와 상관없는 기간을 조회함 | `after`, `period_from`, 실제 `trace.args` | 선택 결과를 후속 입력에 바인딩한다. 동률이나 여러 선택지가 남으면 단일 연도를 임의로 정할 수 없다. |
| 복수 자료가 있어도 마지막 표만 인용함 | `summary.from`, 근거 묶음, `validation.issues` | 다중 근거를 종합하는 경로를 뒀다. 한 출처의 원문 부족과 모델의 인용 누락을 구분해야 한다. |
| 후속 질문에서 새 주제를 섞거나 이전 근거를 잃음 | `timing.context`, 표의 열, 결과 키의 만료 여부 | 대화·조건·저장 표·인용 항목을 분리했다. 6개 문답 범위를 지나거나 캐시가 사라진 경우 재조회가 필요할 수 있다. |
| 그래프나 보고서가 일부 행만 반영함 | `rowCount`, 표시 행 수, 전체 표 복원 상태 | 내보내기 전 표를 대조한다. 조회 자체의 표본 제한까지 해소하지는 않는다. |

공개 앱의 회귀 검사는 [대화 참조](../chat/tests/test_context_planner.py), [계획 인수](../chat/tests/test_execution_constraints.py), [기업 지표](../chat/tests/test_business.py), [근거 종합](../chat/tests/test_synthesis.py), [화면 출력](../chat/tests/presentation.test.mjs)에서 시작한다. 비교 실험의 별도 테스트는 분해·선행 조건, 중복 단계, 부분 수정, 경제지표 관측 후 재계획, 출력 누락을 다룬다. 가상 자료를 이용한 회귀 검사와 실제 모델의 답변 품질 평가는 따로 보고한다.
