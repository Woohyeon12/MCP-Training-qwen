# Qwen MCP 도구 호출 학습

Qwen3.5-35B-A3B가 사용자 요청을 MCP 호출로 나누고, 먼저 얻은 결과를 다음 조회에 연결해 작업을 마치도록 학습한 프로젝트다. GPT-OSS는 질문·학습 응답 작성과 알파 모델 오답 리뷰를 담당한다.

| 보고 싶은 내용 | 코드 |
|---|---|
| 사용자 질문과 교사 프롬프트 | [작성 지시](generation/questions/mcp_prompt_profiles.py) · [질문 생성](generation/questions/generate_questions.py) |
| 학습 응답 생성과 손실 마스킹 | [교사 작성기](generation/supervision/combined/author.py) · [학습 파일 구성](generation/supervision/combined/pack.py) |
| QLoRA 학습과 설정 | [학습 코드](training/qlora/trainer.py) · [파라미터](training/config/parameters.py) |
| 실제 오답으로 다음 학습 지시 개선 | [리뷰·프롬프트 수정](feedback/reviews/adaptive_review.py) · [학습 턴 교정](feedback/sampling/balanced_teacher.py) |
| GRPO 표본·보상·가중치 갱신 | [선발](training/grpo/cohort.py) · [보상](training/grpo/rules.py) · [학습](training/grpo/fit.py) |
| 동일 문항 재채점과 승자 비교 | [저장 응답 재채점](tools/score.py) · [호출 제약](evaluation/review/constraints.py) · [쌍별 비교](training/grpo/compare.py) |

[생성·학습 순서](docs/DATA_GENERATION.md) · [전체 파일 설명](FILES.md) · [비공개 학습·평가 데이터](https://github.com/Woohyeon12/MCP-Training-qwen-data)

## 공개 코드만으로 확인하기

Python 3.11 이상에서 아래 명령을 실행합니다. 별도 학습 데이터나 GPU 없이 코드 구조와 평가 로직을 확인할 수 있습니다.

~~~bash
python pipeline.py check
python -B -m unittest discover -s tests -t .
~~~

첫 명령은 공개 파일의 문법과 실행 단계의 연결을 검사합니다. 임시 폴더에 원래 실행 경로를 복원하고 각 복사본의 SHA-256을 원본과 대조한 뒤 폴더를 정리합니다.

두 번째 명령은 도구 호출 누락과 중복, 오답 교정 기록, 동시 요청 처리 등을 검증합니다. 경로 복원을 위해 저장소 최상위에서 `-t .`을 포함해 실행합니다. 학습 라이브러리나 Linux 전용 기능이 필요한 테스트는 해당 환경에서만 실행합니다. Windows에서는 임시 폴더가 같은 볼륨의 하드 링크를 지원해야 합니다.

## 별도 데이터로 저장된 응답 재채점하기

Python 3.11 이상에서 두 저장소를 내려받고 코드 저장소에서 실행한다. 아래 두 명령은 GPU 없이 동작한다.

~~~bash
python pipeline.py verify --data ../MCP-Training-qwen-data
python pipeline.py score --data ../MCP-Training-qwen-data
~~~

기본 재채점 대상은 저장된 알파 응답 전체다. 채점기는 실전형의 교정 답지를 적용하고 생성형은 기존 답지를 사용한다. 분모, 정답 수, 조기 종료, 금지·중복·선행관계 위반 문항 수를 출력한다. 후보 모델은 같은 문항 ID 전체를 담은 파일을 지정한다.

~~~bash
python pipeline.py score --data ../MCP-Training-qwen-data --predictions candidate.jsonl.gz
~~~

## 생성·학습 실행

복원은 원본 SHA-256과 평가기 고정 파일을 검사한다. 두 저장소 밖의 별도 디렉터리를 사용한다. 이미 동일한 파일은 재사용하고 기존 파일 내용이 다르면 중단한다.

~~~bash
python pipeline.py restore --data ../MCP-Training-qwen-data --work ../ktl-replay
python pipeline.py run --work ../ktl-replay --show questions -- --limit 1
python pipeline.py run --work ../ktl-replay --show qlora
python pipeline.py run --work ../ktl-replay --show feedback -- --cycles 1
python pipeline.py run --work ../ktl-replay --show grpo
~~~

`--show`는 실행될 명령만 출력한다. 실제 GPU 학습은 원래 Linux 호스트 배치 `/root/swh_works`, 지정된 Docker 이미지와 단일 GPU, 모델 가중치, 기준 어댑터 및 해당 단계의 선행 기록을 요구한다. 새 장비에서는 장비 UUID와 모델 경로를 확인한다. 서버 실행기의 자체 점검은 복원 후에도 적용된다.

실험 설정은 기준 알파 1,000건·2에포크·학습률 2e-5, 혼합 GRPO는 기존 정답 100건과 오답 100건이다. 개발 평가 1,500문항은 후보 비교에 반복 사용했다. 행동형 집계는 도구 행동 대리 지표다.

## 재현과 공개 범위

공개 경로는 역할별로 정리했다. [실행 경로표](tools/runtime.json)는 동일 소스가 필요했던 원래 위치들을 기록한다. 과거 실험 파일과 당시 전체 색인은 [정리 전 코드](https://github.com/Woohyeon12/MCP-Training-qwen/tree/47ac8a0e058ae6dd47c3ec569d7993223afb22e3)와 [정리 전 비공개 데이터](https://github.com/Woohyeon12/MCP-Training-qwen-data/tree/8b5c3134b38e25609325719b81901d503340e764)에서 조회할 수 있다. 공개 코드와 원천 텍스트의 중복은 다음 명령으로 검증한다.

~~~bash
python tools/audit_public.py --code . --data ../MCP-Training-qwen-data
~~~
