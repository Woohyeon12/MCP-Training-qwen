# 공개 코드 실행과 단계별 검산

[전체 흐름](README.md) · [학습과 선택](training.md) · [실행 구조](runtime.md) · [실험 집계 검사](metrics/README.md)

## 1. 데이터 없이 실행할 수 있는 검사

저장소 루트에서 Python 3.12와 Node.js 22.12 이상을 사용한다. 가상환경에서 루트 의존성을 설치한다. 운영 서버 접속이나 실제 가중치 없이 실행할 수 있다.

```powershell
python -m pip install -r requirements.txt
python -B -X utf8 pipeline.py --help
python -B -X utf8 -m unittest discover -s tests
python -B -X utf8 -m unittest discover -s chat/tests
$tests = (Get-ChildItem chat/tests -Filter '*.test.mjs').FullName
node --test $tests
```

[공통 실행 테스트](../tests/test_sources.py)는 임시 SQLite에서 조회한 표와 고정 근거를 비교한다. [실행 기록 검사](../tests/test_execution.py)는 학습 재개 시 설정 변경과 저장 응답의 재채점을 검사한다. [주기 테스트](../tests/test_cycles.py)는 가상 가중치로 선발과 복구를 확인한다. 실제 GPU 추론과 원격 연결은 별도 환경에서 검증한다.

| 먼저 볼 검사 | 확인하는 조건 |
| --- | --- |
| [생성과 분할](../tests/test_pipeline.py) | 생성·검산·내보내기, 시험 문항 유입 거부, 검토 대기 표본 제외, 승격 기준 미달 시 SFT 유지 |
| [라우팅](../tests/test_routing.py) | 불필요한 DB 접속, 검색이 필요한 질문에 대한 일반 답변, 같은 표 재사용 |
| [실행 경로](../tests/test_trajectory.py) | 관찰 전 인수, 틀린 근거 위치, 다른 의존 관계, 중복, 조기 종료와 종료 누락 |
| [채팅 제약](../chat/tests/test_execution_constraints.py) | 계획과 조회 조건, 자료별 제한 |
| [채팅 근거](../chat/tests/test_synthesis.py) | 여러 조회의 종합과 근거 대조 |
| [화면](../chat/tests/presentation.test.mjs) | 응답을 표와 기사로 표현하는 과정 |

## 2. 한 건을 끝까지 따라가기

[가상 사례](../tests/test_trajectory.py)의 입력은 회사 가의 연도별 출원 표와 특정 기간의 전체 논문 수 표를 연도로 연결하는 구조다. 논문 표에는 기업 필터가 없다. 두 수치를 결합해도 해당 기업이 쓴 논문 수를 추론할 수 없다.

| 실행 턴 | 이번에 실행할 항목 | 직전 결과에서 사용하는 값 | 다음에 확인할 것 |
| --- | --- | --- | --- |
| 1 | r1 기업 명부, r3 연도별 논문 수 | 없음. 두 조회는 서로 독립 | 기업이 하나로 확인됐는가. 논문 표가 연도 열을 제공하는가 |
| 2 | r2 기업별 출원 | r1의 첫 행에서 확인된 기업 코드 | r3에서 받은 값을 출원인으로 쓰지 않는가 |
| 3 | r4 두 표의 내부 조인 | r2와 r3의 공통 연도 | 연도별로 행이 중복되어 건수가 불어나지 않는가 |
| 4 | r5 결합표 요약 | r4의 행 | 연결된 기간만 사용했는가 |
| 5 | 빈 호출 배열로 종료 | r5의 근거 위치 | 남아 있는 요청이나 미확인 호출이 없는가 |

계획 단계는 5개, 실행 깊이는 4, 종료를 포함한 정책 결정은 5회다. 깊이는 r1→r2→r4→r5의 길이다. 정책 턴, 원천 조회 수, 출력 단계 수가 각각 다르다.

다음 Python 코드는 해당 테스트에서 모델이 받는 관찰과 교사가 제시한 실행 순서를 확인한다. 전체 학습 데이터를 읽지 않는다.

```python
import json
import sys

sys.path.insert(0, "tests")
from test_trajectory import case, teacher

messages = teacher(case())
actions = [json.loads(m["content"]) for m in messages if m["role"] == "assistant"]
sequence = [a["update"]["execute"] for a in actions]
assert sequence == [["r1", "r3"], ["r2"], ["r4"], ["r5"], []]
assert actions[2]["tool_calls"][0]["arguments"]["right"] == 3
assert actions[-1]["update"]["remaining"] == []
assert actions[-1]["tool_calls"] == []
print(sequence)
```

두 번째 결정은 아래와 같다. `from`은 단계 번호다. `call_id`와 `pointer`는 확인한 실제 관찰과 그 안의 위치를 나타낸다.

```json
{
  "update": {
    "done": ["r1", "r3"],
    "remaining": ["r2", "r4", "r5"],
    "execute": ["r2"],
    "evidence": [
      {"requirement": "r1", "call_id": "t1_0", "pointer": "/rows/0/code"},
      {"requirement": "r3", "call_id": "t1_1", "pointer": "/rows"}
    ]
  },
  "tool_calls": [{"name": "filings", "arguments": {"from": 1}}]
}
```

관찰을 삭제하거나 경로를 바꾼 실패 대조군은 `test_no_observation_before_call`, `test_wrong_pointer`, `test_wrong_result`에서 확인할 수 있다.

## 3. 데이터와 모델이 있는 환경

| 수행할 작업 | 실행 환경과 준비물 | 시작점 |
| --- | --- | --- |
| 학습 자료 생성과 감사 | 읽기 전용 DB와 동결 분할. 교사 생성 시 승인된 생성 모델 접속점 | [생성 명령](../README.md#생성과-검산), [설정](../config/training.json), [검산](../generation/dataset.py) |
| SFT와 GRPO | 별도 학습 환경, CUDA 호환 PyTorch, 기본 모델·토크나이저, 출력 폴더 | [학습 의존성](../training/requirements.txt), [학습 명령](../README.md#학습과-평가) |
| 표준 입출력 MCP | 루트 MCP 1.x 환경과 모델 서버. 계획 모델과 서술 모델을 설정 | [서버](../serving/server.py), `python pipeline.py serve` |
| 브라우저 채팅 | PC의 Node·Python·OpenSSH, 읽기 전용 자료, 준비된 원격 추론 워커 | [채팅 실행 안내](../chat/README.md), [서버 의존성](../chat/remote/requirements.txt) |
| 별도 채팅 MCP 클라이언트 | 같은 채팅용 자료와 원격 워커 | [표준 입출력 진입점](../chat/mcp.mjs), `node chat/mcp.mjs` |

루트 MCP 1.x와 원격 채팅의 MCP 2.x 패키지는 가상환경을 나눈다. 학습 패키지와 서빙 패키지도 버전이 다를 수 있다. Python 패키지를 설치한 환경과 실제 실행 파일이 같은지 먼저 확인한다.

### 읽기 전용 사본 준비 이력

다음은 작업본에서 실제 자료를 준비한 절차다. 공개 저장소는 이미 준비된 사본을 읽는다.

1. 허가된 원천에서 문서, 명부, 출원인 연결과 연간 집계를 분리 추출했다. 기업 정보·재무·기술은 읽기 전용 반복 읽기 스냅샷으로 함께 수집하고 열과 행을 원본 순서로 다시 읽어 대조했다.
2. 종목과 사업자 연결을 확인한 뒤 기업·업종 색인을 만들었다. 종목 수, 고유 법인 수, 실제 출원인이 연결된 기업 수는 구분했다. 기업 규모 코드와 재무 금액 단위는 각각 대조했다.
3. 문서 날짜와 고유 식별자를 정규화하고 검색 색인, 연간 범위와 자료 버전을 기록했다. 문서 원문과 출원 집계는 수록 기간과 분모가 다르다. 기사, 특허, 논문에 동일한 기본 연도를 무조건 적용하지 않는다.
4. 후보 SQLite에 `integrity_check` 및 `foreign_key_check`를 적용했다. 교체 전후 문서 수, 기간, 대표 집계, 기업 지표와 사본 버전을 함께 점검한다. 기존 표를 재사용하는 요청은 교체 전 자료에 묶여 있을 수 있다.

자료 규모도 여러 차례 바뀌었다. 초기 시험은 기업 44곳, 중간 화면은 기업 480곳·특허 34,416건·뉴스 26,337건·논문 26,900편이었다. 대규모 로컬 사본의 한 시점에는 특허 문서 251,853건, 뉴스 231,126건, 논문 263,850편을 표시했다. 기업 명부 4,308곳과 화면의 4,771종목은 집계 단위까지 확인한 뒤 비교해야 한다. 버전이 바뀌면 같은 질문의 건수도 달라질 수 있다.

작업본의 관련 파일은 `snapshot/capture_business.py`, `snapshot/index_business.py`, `sources/build_local.py`, `sources/document_index.py`다. 공개 코드에서 읽기 계약은 [로컬 자료](../tools/store.py), [재무와 기술](../tools/business.py), [논문 소속](../tools/affiliations.py), [기사 속 관측값](../tools/news_values.py)으로 확인한다.

### 브라우저와 접속 위치

Windows의 기본 포트는 8766이다. 처음에는 [자동 설치](../chat/README.md#windows-자동-설치)로 설정한다. 아래는 환경변수를 직접 설정하고 [배포본 확인](../chat/README.md#모델-연결)을 마친 경우에 쓴다. 앱과 연결 설정이 같으면 기존 서버를 재사용한다.

```powershell
.\chat\Start-McpTest.ps1 -Port 8766
Invoke-RestMethod http://127.0.0.1:8766/api/app
```

`127.0.0.1`은 명령을 실행한 환경을 가리킨다. SSH 로그인 뒤의 같은 주소는 원격 환경을 가리킨다. Windows의 `curl.exe`와 Linux의 `curl`도 구분한다. PC에서 실행 중인 앱을 사용하려면 그 PC에서 주소와 포트를 확인한다. 공개 앱은 버전 3이고 후속 비교 앱은 버전 4다. 포트 번호로 모델을 판별할 수 없다.

## 4. 실험을 다시 시작하기 전에

- 입력 분할과 버전, 프롬프트, 도구 명세, 평가 규칙, 모델과 어댑터의 지문을 함께 기록한다. 사용자가 보낸 질문의 원문은 공개 결과물에서 제외한다.
- 직전 실행의 잠금과 진행 상태를 확인한다. 이미 실행 중인 학습이나 평가를 중복으로 시작하지 않는다. 중단된 경우에는 해당 실험의 재개 규칙을 따른다.
- 서버에서 독립 실행한 학습과 PC 자료를 읽는 실시간 평가는 실행 장소가 다르다. PC 전원이 꺼지면 PC 쪽 응답 수집은 중단된다. 다시 켜면 완료한 대화 단위와 저장된 심사 기록을 확인한 뒤 이어간다.
- 비교 창의 기존 어댑터와 최신 실험에서 선택한 어댑터를 구분한다. GPU가 학습 중이면 모델 대기를 별도 실행 상태로 분류한다. 사용 대기 시간을 정상 답변의 지연으로 해석하지 않는다.
- 검증용 집합과 프롬프트 조정에 사용한 질문을 보고서에 표시한다. 평가 답지를 교사 입력이나 오류 복구 데이터로 다시 사용하면 그 문항의 독립 시험 자격이 사라진다.
