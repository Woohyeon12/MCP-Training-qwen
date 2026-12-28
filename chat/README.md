# MCP TEST

브라우저가 질문과 선택한 대화의 최근 기록을 PC의 Node 서버에 보낸다. 서버는 SSH 표준 입출력으로 원격 MCP에 연결한다. 원격 모델이 조회 계획을 작성하면 PC에서 SQLite를 읽고 필요한 결과를 돌려준다. 브라우저는 계획, 단계별 상태, 근거 미리보기와 최종 답변을 순서대로 표시한다.

기본값은 35B 한 개다. `ask_ktl_alpha`는 기존 클라이언트와 호환하기 위한 도구 이름이다. 일반 MCP 클라이언트는 [표준 입출력 서버](../README.md#MCP-실행)를 사용한다.

## 질문 처리

1. [브라우저](../web/dialogue.mjs)는 선택한 대화의 최근 6개 문답을 최대 24,000바이트로 보낸다. 답변은 최대 1,200자로 제한하고 표의 원문 대신 저장한 결과를 가리키는 키를 전달한다. 직접 선택한 표만 이번 요청의 입력으로 지정한다.
2. [실행계획 생성기](../serving/planner.py)는 [참조 가능한 대화와 표](../serving/context.py)를 보고 새 조회, 이전 조건 재사용, 저장 결과 분석, 대화 응답을 구분한다. 대화 순번과 답변 안의 인용 번호는 별도 항목이다. 모델에는 저장 키를 전달하지 않는다.
3. [계획 검증기](../core/schema.py)는 단계별 인수와 선행관계를 검사한다. [실행기](../core/executor.py)는 선행 표에서 가져올 값과 이미 확인한 근거를 구분한다. 자료는 PC의 [읽기 전용 조회기](sources/local_data.py)가 반환한다.
4. [문서 비교](../serving/research.py)는 약칭 후보를 기업 명부와 기사에서 확인하고 회사와 자료 종류별로 조회한다. 여러 검색 조건은 같은 문서에 적용한다. [근거 검사](../serving/citations.py)는 요청한 자료가 인용됐는지 확인한다. 소속 일치 논문이나 일부 특허만으로 기업의 전체 연구 방향을 판단하지 않는다.

PC의 [조회 인수](../tools/store.py)와 모델이 지정하는 [계획 인수](../core/schema.py)는 역할이 다르다. 예를 들어 계획에서 `from`은 앞 단계의 표 번호이며, 실제 조회에는 표에서 확인한 값이 들어간다. 검색 인수를 추가할 때는 양쪽의 `FIELDS`와 [인수 연결](../tools/query.py)을 함께 확인한다.

## Linux와 WSL 자동 설치

저장소 루트에서 최초 `./setup.sh`, 이후 `./start.sh`를 실행한다. [Linux와 WSL 설치 절차](../README.md#linux와-wsl에서-mcp-test-시작)와 [전용 설정 예시](../.env.linux.example)를 참고한다. 이 실행기는 `.env.linux`와 `.venv-linux`를 사용한다. `--no-browser`를 붙이면 브라우저를 열지 않는다.

## Windows 자동 설치

처음에는 저장소 맨 위의 [MCP TEST.cmd](../MCP%20TEST.cmd)를 실행한다. 기존 `chat/MCP TEST.cmd`도 같은 실행기로 연결된다. 첫 실행에 [설정 예시](../.env.example)를 복사해 메모장으로 연다. `.env`를 UTF-8로 저장한 후 실행 창에서 Enter를 누른다. 기존 설정 파일은 덮어쓰지 않는다.

| 준비할 항목 | 설정 방법 |
| --- | --- |
| 로컬 자료 | `MCP_DATA_DIR`에 `test.sqlite`가 있는 폴더를 지정한다. 기업 재무 조회는 `companies.sqlite`와 `finance_checks.json`이 필요하다. 검증 파일이 다른 폴더에 있으면 `MCP_FINANCE_CHECKS`에 파일 경로를 적는다. |
| SSH | Windows OpenSSH 클라이언트와 SSH 키를 준비한다. `KTL_SSH_HOST`에 등록한 별칭을 넣는다. 첫 연결 시 호스트 지문을 관리자에게 확인한다. `ssh -o BatchMode=yes ktl true`가 암호 입력 없이 성공해야 한다. `ktl`은 본인 별칭으로 바꾼다. |
| KTL 서버 | `KTL_CHAT_REMOTE_DIR`에 배포 기준 폴더, `KTL_CHAT_REMOTE_PYTHON`에 원격 Python의 절대 경로를 넣는다. 아래 서버 환경과 상주 모델이 필요하다. |
| 배포 권한 | 기본 `KTL_RELEASE_MODE=deploy`는 새 서버 코드가 필요하면 SSH로 버전별 폴더에 설치하고 기존 버전은 검증한다. 관리자가 배포한 서버는 `verify`로 일치 여부만 확인할 수 있다. 두 방식 모두 운영 링크를 변경하거나 모델을 재시작하지 않는다. |
| PC 실행 환경 | `KTL_CHAT_PORT` 기본값은 8766이다. Python 자동 탐색이 어려우면 `PYTHON_EXE`에 가상환경 생성용 Python 3.12 실행 파일 경로를 지정한다. |

경로에 공백과 한글을 쓸 수 있다. 상대 경로는 저장소 루트를 기준으로 해석한다. 개인 키와 비밀번호는 `.env`에 기록하지 않는다. `.env`와 `.venv`는 Git 및 서버 배포 대상에서 제외된다.

실행기는 필요한 경우 WinGet으로 Node.js LTS와 Python 3.12 설치를 시도한다. Windows에서 승인 창이 뜰 수 있다. 이후 PC 전용 가상환경에 Excel 모듈을 설치하고, SQLite와 원격 MCP, 기본 모델의 상태를 확인한 후 브라우저를 연다. 학습용 패키지와 모델, DB 파일은 다운로드하지 않는다.

같은 앱과 연결 설정이 이미 실행 중이면 재사용한다. 설정 변경 후 포트가 사용 중이면 `.env`의 포트를 다른 번호로 변경한다. 데이터 파일을 교체한 경우 앱을 다시 시작한다. 브라우저 탭을 닫아도 백그라운드 서버는 계속 실행된다.

터미널에서 같은 설치 과정을 실행하려면 저장소 루트에서 다음 명령을 사용한다. `-NoBrowser`를 추가하면 창을 열지 않고 검사한다. 이때 `.env`가 없으면 예시를 복사하고 편집을 위해 중단한다.

```powershell
.\chat\Start-McpTest.ps1 -Setup
```

ZIP에서 푼 스크립트가 Windows에서 차단되면 출처를 확인한 뒤 Git으로 복제한다. WinGet을 쓸 수 없으면 Python 3.12와 Node.js 22.12 이상을 미리 설치한다.

## 수동 실행 조건

PC에는 Node.js 22.12 이상과 Python, OpenSSH 클라이언트가 필요하다. 아래 명령은 저장소 루트에서 실행한다. 실제 자료는 저장소 밖에 둔다.

```powershell
python -m pip install XlsxWriter==3.2.9
$env:KTL_LOCAL_PYTHON = (Get-Command python).Source
$env:MCP_DATA_DIR = 'D:\mcp-data'
$env:KTL_SSH_HOST = 'ktl'
node chat/ops/release.mjs deploy
node chat/ops/release.mjs verify
node chat/server.mjs
```

[로컬 화면](http://127.0.0.1:8766/)을 연다. `KTL_CHAT_PORT`로 Node 서버 포트를 바꿀 수 있다. `node chat/mcp.mjs`는 다른 MCP 클라이언트용 표준 입출력 진입점이다. 수동 실행은 터미널의 환경변수를 사용하며 `.env`는 자동 설치 실행기에서만 읽는다.

| 위치 | 설정 | 용도 |
| --- | --- | --- |
| PC | `MCP_DATA_DIR` | 색인과 수록 범위가 있는 `test.sqlite`. 기업 지표는 같은 폴더의 `companies.sqlite`와 재무 단위 검증 파일 `finance_checks.json`을 사용한다. |
| PC | `MCP_FINANCE_CHECKS` | 단위 검증 파일을 별도 보관할 때 지정한다. |
| PC | `KTL_SSH_HOST` | 비대화식 접속이 가능한 신뢰된 SSH 별칭. 기본값은 `ktl`이다. |
| PC | `KTL_CHAT_REMOTE_DIR`, `KTL_CHAT_REMOTE_PYTHON` | 서버의 배포 기준 폴더와 Python 실행 파일. 기본값은 각각 `/opt/mcp/chat/remote`, `/opt/mcp/.venv/bin/python`이다. |
| 원격 | `KTL_BASE_MODEL` | 상주 모델과 같은 토크나이저 및 채팅 템플릿을 보관한 로컬 경로 |
| 원격 | `KTL_CHAT_RESIDENT_DIR`, `KTL_CHAT_MODEL_ID` | 상주 추론 워커의 `alpha.sock` 디렉터리와 상태 응답의 `adapter` 식별자 |
| 원격 | `KTL_EMBED_MODEL` | 유사도 검색용 BGE-M3 모델 디렉터리 |
| 원격 | `KTL_CHAT_EMBED_GPU` | 유사도 검색 프로세스에 노출할 GPU 번호. 기본값은 CPU다. GPU 사용 시에만 번호를 지정한다. 상주 35B의 배치는 별도 설정이다. |

원격 서버는 Linux와 Python 3.12를 사용한다. 별도 가상환경에 [서버 의존성](remote/requirements.txt)을 설치하고 서버의 GPU 환경에 맞는 PyTorch를 준비한다. 확인한 환경은 PyTorch 2.13.0+cu129다. 상위 디렉터리의 MCP 1.x 서버와 이 앱의 MCP 2.x 서버는 가상환경을 분리한다.

원격 변수는 SSH 비대화식 세션에서 읽을 수 있도록 설정한다. 추론 워커는 별도 운영 서비스다. [연결 코드](remote/resident.py)는 Unix 소켓에서 상태와 식별자를 확인하고 세션을 연 뒤 토큰 ID와 생성 한도를 전달한다. 워커 기동 설정, 모델 파일 및 DB는 제공하지 않는다. PC에서 읽은 조회 결과와 질문은 분석을 위해 원격 서버로 전송된다.

### 모델 연결

실행 경로와 포트는 [model.json](../config/model.json)에서 설정한다. 실제 SSH 별칭과 경로는 환경변수로 주입한다. `deploy`는 Python 코드, 설정과 프롬프트를 `KTL_CHAT_REMOTE_DIR/releases/<해시>`에 설치한다. 데이터, 모델, 워커 소켓은 포함하지 않는다. 기존 폴더와 내용이 다르면 중단한다.

별도 포트에서 아래 순서로 점검한다. `/api/app`과 `/api/status`의 `releaseId`는 원격 배포본을 식별하며 `id`의 출력과 일치해야 한다. `/api/app`의 `appId`는 PC에서 불러온 코드까지 포함하며 `app-id`의 출력과 일치해야 한다. 시작 스크립트는 `appId`가 다르거나 없는 기존 프로세스를 재사용하지 않는다.

도구 목록에는 질문 전송, 상태 확인, 저장한 표 읽기에 사용하는 내부 도구도 있다. 웹의 직접 조회 메뉴는 이 세 가지를 숨긴다.

```powershell
node chat/ops/release.mjs id
node chat/ops/release.mjs app-id
.\chat\Start-McpTest.ps1 -Port 8786 -NoBrowser
Invoke-RestMethod http://127.0.0.1:8786/api/app
Invoke-RestMethod http://127.0.0.1:8786/api/status
python -B pipeline.py mcp status
python -B pipeline.py mcp tools
python -B pipeline.py mcp ask '관심 분야의 관련 자료를 요약해 줘' --model base
```

검증한 후 `node chat/ops/release.mjs activate`를 실행하면 원격 운영 명령용 `mcp-current` 링크가 변경된다. 웹과 stdio는 PC 소스에서 계산한 해시의 배포본을 직접 사용한다. 웹 요청이 없을 때 해당 앱만 재시작한다. 재기동 후에는 기존 표를 다시 조회한다. 복원할 때는 이전 소스에서 같은 절차를 밟는다.

VS Code에서는 저장소 루트의 [.vscode/mcp.json](../.vscode/mcp.json)을 사용한다. 직접 도구를 호출할 때는 `python -B pipeline.py mcp call 도구이름 --args '{}'` 형식으로 등록된 인수를 넘긴다.

공유 구성은 GPU 1의 단일 35B와 `alpha.sock`을 사용한다. `chat.models.grpo.enabled=true`를 설정하고 두 모델의 소켓을 일치시킨다. 원격 MCP와 워커의 `KTL_CHAT_GRPO_RUN`에 채택된 실행 폴더를 지정하고 `KTL_CHAT_MODEL_ID`를 어댑터 SHA-256에 맞춘다. 운영 워커에서 [load_adapter(model)](remote/grpo_service.py)로 가중치를 확인하고, 독점 실행 구간에서 [SharedAdapter.select(mode)](remote/shared_worker.py)를 사용한다. `router`는 기본, `alpha`는 GRPO이며 응답에 실제 `adapter_enabled`와 `inference_ms`를 포함한다.

`/api/status`의 `model_workers.base`와 `model_workers.grpo`에서 `shared=true`와 같은 `worker_id`를 확인한다. GRPO의 `cycle`은 채택 기록에서 읽는다. 검증되지 않은 GRPO 요청을 기본 모델로 대체하지 않는다. 비교 화면은 `/api/chat`에 `kind=alpha`와 `model=base` 또는 `model=grpo`를 담아 두 번 요청한다. 응답의 `timing.gpu_queue_ms`와 `timing.gpu_inference_ms`는 각 요청 안의 누적값이다.

## 코드 위치

| 코드 | 담당 |
| --- | --- |
| [server.mjs](server.mjs), [bridge](bridge/) | PC의 요청 처리, SSH 연결과 진행 상태 전송 |
| [remote](remote/) | MCP 등록, 모델 연결, 원격과 PC 간 자료 요청 |
| [core](../core/), [serving](../serving/) | 실행계획 검증, 계산, 대화 기록, 근거 선택과 서술 |
| [tools](../tools/), [sources](sources/) | 공통 SQL 조회, PC 로컬 입출력과 Excel 작성 |
| [web](../web/) | 화면, 표, 차트, 보고서와 Apache ECharts 배포 고지 |

## 검증

저장소 루트에서 실행한다. `chat/tests`는 가상 입력과 메모리 DB로 대화 이력, 집계, 근거 연결, 문서 표시 및 내보내기를 검사한다. 실제 모델과 데이터가 필요한 질의 품질 평가는 별도로 수행한다.

```powershell
python -B -X utf8 -m unittest discover -s chat/tests
$tests = (Get-ChildItem chat/tests -Filter '*.test.mjs').FullName
node --test $tests
```
