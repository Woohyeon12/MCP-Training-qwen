# MCP TEST

브라우저가 질문과 선택한 대화의 최근 기록을 PC의 Node 서버에 보낸다. 서버는 SSH 표준 입출력으로 원격 MCP에 연결한다. 원격 모델이 조회 계획을 작성하면 PC에서 SQLite를 읽고 필요한 결과를 돌려준다. 브라우저는 계획, 단계별 상태, 근거 미리보기와 최종 답변을 순서대로 표시한다.

이 구성은 기본 35B 모델을 사용한다. `ask_ktl_alpha`는 기존 클라이언트와 호환하기 위한 도구 이름이다. 이 경로에서 LoRA를 선택하거나 학습을 시작하지 않는다. 일반 MCP 클라이언트용 학습 모델 실행 방법은 [상위 문서](../README.md#MCP-실행)에 있다.

## 질문 처리

1. [브라우저](web/dialogue.mjs)는 선택한 대화의 최근 6개 문답을 최대 24,000바이트로 보낸다. 답변은 최대 1,200자로 제한하고 표의 원문 대신 저장한 결과를 가리키는 키를 전달한다. 직접 선택한 표만 이번 요청의 입력으로 지정한다.
2. [실행계획 생성기](remote/live_planner.py)는 [참조 가능한 대화와 표](remote/live_context.py)를 보고 새 조회, 이전 조건 재사용, 저장 결과 분석, 대화 응답을 구분한다. 대화 순번과 답변 안의 인용 번호는 별도 항목이다. 모델에는 저장 키를 전달하지 않는다.
3. [계획 검증기](remote/live_plan.py)는 단계별 인수와 선행관계를 검사한다. [실행기](remote/live_runtime.py)는 선행 표에서 가져올 값과 이미 확인한 근거를 구분한다. 자료는 PC의 [읽기 전용 조회기](sources/local_data.py)가 반환한다.
4. [문서 비교](remote/live_research.py)는 약칭 후보를 기업 명부와 기사에서 확인하고 회사와 자료 종류별로 조회한다. 여러 검색 조건은 같은 문서에 적용한다. [근거 검사](remote/live_evidence.py)는 요청한 자료가 인용됐는지 확인한다. 소속 일치 논문이나 일부 특허만으로 기업의 전체 연구 방향을 판단하지 않는다.

PC의 [조회 인수](sources/local_data.py)와 모델이 지정하는 [계획 인수](remote/live_plan.py)는 역할이 다르다. 예를 들어 계획에서 `from`은 앞 단계의 표 번호이며, 실제 조회에는 표에서 확인한 값이 들어간다. 검색 인수를 추가할 때는 양쪽의 `FIELDS`와 [인수 연결](remote/live_query.py)을 함께 확인한다.

## 실행 조건

PC에는 Node.js 22.12 이상과 Python, OpenSSH 클라이언트가 필요하다. 아래 명령은 저장소 루트에서 실행한다. 실제 자료는 저장소 밖에 둔다.

```powershell
python -m pip install XlsxWriter==3.2.9
$env:KTL_LOCAL_PYTHON = (Get-Command python).Source
$env:MCP_DATA_DIR = 'D:\mcp-data'
$env:KTL_SSH_HOST = 'ktl'
node chat/server.mjs
```

[로컬 화면](http://127.0.0.1:8765/)을 열거나 Windows에서 `MCP TEST.cmd`를 실행한다. `KTL_CHAT_PORT`로 Node 서버 포트를 바꿀 수 있다. `node chat/mcp.mjs`는 다른 MCP 클라이언트용 표준 입출력 진입점이다.

| 위치 | 설정 | 용도 |
| --- | --- | --- |
| PC | `MCP_DATA_DIR` | 색인과 수록 범위가 있는 `test.sqlite`. 기업 지표는 같은 폴더의 `companies.sqlite`와 재무 단위 검증 파일 `finance_checks.json`을 사용한다. |
| PC | `MCP_FINANCE_CHECKS` | 단위 검증 파일을 별도 보관할 때 지정한다. |
| PC | `KTL_SSH_HOST` | 비대화식 접속이 가능한 신뢰된 SSH 별칭. 기본값은 `ktl`이다. |
| PC | `KTL_CHAT_REMOTE_DIR`, `KTL_CHAT_REMOTE_PYTHON` | 서버에 배치한 `chat/remote` 경로와 Python 실행 파일. 기본값은 각각 `/opt/mcp/chat/remote`, `/opt/mcp/.venv/bin/python`이다. |
| 원격 | `KTL_BASE_MODEL` | 상주 모델과 같은 토크나이저 및 채팅 템플릿을 보관한 로컬 경로 |
| 원격 | `KTL_CHAT_RESIDENT_DIR`, `KTL_CHAT_MODEL_ID` | 상주 추론 워커의 `alpha.sock` 디렉터리와 상태 응답의 `adapter` 식별자 |
| 원격 | `KTL_EMBED_MODEL` | 유사도 검색용 BGE-M3 모델 디렉터리 |
| 원격 | `KTL_CHAT_EMBED_GPU` | 유사도 검색 프로세스에 노출할 GPU 번호. 기본값은 `1`이며 빈 문자열로 설정하면 CPU를 사용한다. 상주 35B의 배치는 별도 설정이다. |

원격 서버는 Linux와 Python 3.12를 사용한다. 별도 가상환경에 [서버 의존성](remote/requirements.txt)을 설치하고 서버의 GPU 환경에 맞는 PyTorch를 준비한다. 확인한 환경은 PyTorch 2.13.0+cu129다. 상위 디렉터리의 MCP 1.x 서버와 이 앱의 MCP 2.x 서버는 가상환경을 분리한다.

원격 변수는 SSH 비대화식 세션에서 읽을 수 있도록 설정한다. 추론 워커는 별도 운영 서비스다. [연결 코드](remote/resident.py)는 Unix 소켓에서 상태와 식별자를 확인하고 세션을 연 뒤 토큰 ID와 생성 한도를 전달한다. 워커 기동 설정, 모델 파일 및 DB는 제공하지 않는다. PC에서 읽은 조회 결과와 질문은 분석을 위해 원격 서버로 전송된다.

## 코드 위치

| 파일 | 역할 |
| --- | --- |
| `server.mjs`, `mcp.mjs` | 로컬 HTTP 서버, SSH와 MCP 요청 연결, 진행 이벤트 전달 |
| `Start-McpTest.ps1`, `MCP TEST.cmd` | Windows 서버 기동과 브라우저 실행 |
| `bridge/live.mjs`, `bridge/workflows.mjs` | 도구 목록과 질문별 대화 문맥 구성 |
| `bridge/sources.mjs`, `bridge/workbook.mjs` | 로컬 Python 조회 프로세스와 Excel 생성기 연결 |
| `sources/local_data.py`, `business.py`, `affiliations.py`, `news_values.py`, `workbook.py` | 문서 검색, 기업 재무, 논문 소속, 기사 수치 추출, Excel 작성 |
| `remote/live_stdio.py`, `live_mcp.py`, `contracts.py`, `live_reports.py` | PC 조회와 MCP 메시지 분리, 요청 처리, 인수 검증, 직접 조회 도구 |
| `remote/resident.py`, `live_embed.py` | 상주 추론 워커 접속과 유사도 검색 |
| `remote/live_planner.py`, `live_context.py`, `live_plan.py` | 대화 분기, 참조 대상 선택, 단계별 인수 검사 |
| `remote/live_intent.py`, `live_scope.py`, `live_requirements.py`, `live_constraints.py` | 질문의 요구사항, 검색 범위와 조건 확인 |
| `remote/live_engine.py`, `live_runtime.py`, `live_query.py`, `live_ops.py` | 선행 단계의 결과 연결, 조회 실행과 표 연산 |
| `remote/live_business.py`, `live_sector.py`, `live_values.py` | 기업·업종 분석과 기사 속 지표 추출 |
| `remote/live_brief.py`, `live_research.py`, `live_evidence.py` | 문서 요청 해석, 기업 및 주제별 조회, 표본과 인용 근거 확인 |
| `remote/live_summary.py`, `live_synthesis.py`, `live_verify.py` | 문서 요약, 여러 근거를 연결한 답변, 결과 검사 |
| `remote/live_results.py`, `live_reference.py`, `live_insight.py`, `report_cache.py` | 이전 결과 보관, 근거 행 참조, 후속 요약과 인용 설명 |
| `web/index.html`, `style.css`, `app.js`, `dialogue.mjs` | 화면, 대화 선택, 메시지와 진행 상태 표시 |
| `web/presentation.mjs`, `insights.mjs`, `charts.mjs`, `export.mjs` | 본문 발췌, 표 분석, 그래프와 보고서 내보내기 |
| `web/vendor/` | 브라우저용 Apache ECharts 코드와 배포 라이선스 및 고지문 |

## 검증

저장소 루트에서 실행한다. `chat/tests`는 가상 입력과 메모리 DB로 대화 이력, 집계, 근거 연결, 문서 표시 및 내보내기를 검사한다. 실제 모델과 데이터가 필요한 질의 품질 평가는 별도로 수행한다.

```powershell
python -B -X utf8 -m unittest discover -s chat/tests
$tests = (Get-ChildItem chat/tests -Filter '*.test.mjs').FullName
node --test $tests
```
