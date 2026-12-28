# MCP Training · Qwen

Qwen3.5-35B-A3B가 사용자 질문에 맞는 도구를 고르고, 조회 결과를 보고 다음 행동을 결정하도록 학습하고 테스트하는 프로젝트입니다. **아래에서 필요한 작업 하나를 선택하세요.**

| 하고 싶은 일 | 어디에서 실행하나요? | 시작하는 방법 |
| --- | --- | --- |
| [챗봇에 질문하고 조회 결과 확인하기](#windows에서-mcp-test-시작) | Windows PC | `MCP TEST.cmd` 더블클릭 |
| [Linux와 WSL에서 챗봇 실행하기](#linux와-wsl에서-mcp-test-시작) | Linux PC · WSL Ubuntu | 최초 `./setup.sh` · 이후 `./start.sh` |
| [SFT와 GRPO로 모델 학습하기](#ktl-서버에서-모델-학습) | KTL Linux GPU 서버 | [`python pipeline.py train` 실행 인수](#학습과-평가) |
| [채택한 GRPO를 챗봇에 연결하기](#학습한-모델을-mcp-test에-연결) | 서버 관리자와 PC 사용자 | 추론 워커 준비 후 모델 선택 활성화 |

**운영 인수인계서** [PDF로 보기](docs/KTL-MCP-handover.pdf) · [Word 원본](docs/KTL-MCP-handover.docx)

공유 워커 준비, 기본 35B와 GRPO 전환 및 비교, 검산과 장애 복구 절차를 담았습니다. 실제 서버 접속 정보와 운영 자료는 별도로 관리합니다.

Git에는 코드와 설정 예시, 가상 테스트 사례가 들어 있습니다. DB, 학습·시험 자료와 모델 가중치는 담당자에게 별도로 받으세요. SSH는 본인의 공개키를 등록해 사용하고 개인 키와 비밀번호는 저장소에 넣지 마세요.

## Windows에서 MCP TEST 시작

**질문만 해보려면 이 절만 따라 하세요.** PC의 SQLite에서 자료를 읽고 SSH로 연결한 KTL 서버에서 모델을 실행합니다. 질문과 분석에 필요한 조회 결과가 서버로 전달됩니다. PC에서는 CUDA 설치나 모델 학습이 필요 없습니다.

### 1. 접속 정보와 자료 준비

관리자에게 SSH 별칭, 서버 배포 폴더, 원격 Python 실행 파일 경로, 사용 가능한 배포 방식(`verify` 또는 `deploy`)을 확인하세요. KTL에는 [채팅 서버 환경과 35B 추론 워커](chat/README.md#수동-실행-조건)가 준비되어 있어야 합니다.

PC의 한 폴더에 아래 파일을 둡니다. 예시는 `D:\MCP-Data`입니다.

| 파일 | 필요한 경우 |
| --- | --- |
| `test.sqlite` | 필수. 문서 색인과 수록 범위를 포함한 조회용 DB |
| `companies.sqlite` | 기업 규모·재무·기술 정보 조회 |
| `finance_checks.json` | `companies.sqlite` 사용 시 필수. 재무 수치의 단위를 대조하는 파일 |

### 2. 코드 받기와 SSH 확인

Windows PowerShell에서 실행하세요. Git과 Windows OpenSSH 클라이언트가 필요합니다. 이미 저장소를 받았다면 해당 폴더에서 SSH 확인부터 진행하세요.

```powershell
git clone https://github.com/Woohyeon12/MCP-Training-qwen.git
cd MCP-Training-qwen
```

아래 `ktl`은 예시입니다. PC의 SSH 설정에 등록한 실제 별칭으로 바꾸세요. 첫 접속이라면 서버 지문을 관리자와 대조한 뒤 등록하세요.

```powershell
ssh ktl true
ssh -o BatchMode=yes ktl true
$LASTEXITCODE
```

마지막 값이 `0`이면 자동 접속할 수 있습니다. 실패하면 먼저 SSH 별칭과 키 등록을 확인하세요.

### 3. 최초 실행과 설정

저장소 맨 위의 [MCP TEST.cmd](MCP%20TEST.cmd)를 더블클릭하세요. 처음에는 [설정 예시](.env.example)를 복사한 `.env`가 메모장에 열립니다. 아래 예시에서 PC 경로와 KTL 서버 경로를 각자 환경에 맞게 바꿔 저장한 뒤 **실행 창으로 돌아가 Enter**를 누르세요.

```dotenv
MCP_DATA_DIR=D:\MCP-Data
MCP_FINANCE_CHECKS=
KTL_SSH_HOST=ktl
KTL_CHAT_REMOTE_DIR=/opt/mcp/chat/remote
KTL_CHAT_REMOTE_PYTHON=/opt/mcp/.venv/bin/python
KTL_RELEASE_MODE=verify
KTL_CHAT_PORT=8766
PYTHON_EXE=
```

- 위 예시의 `verify`는 관리자가 **같은 버전**을 이미 배포한 경우에 씁니다. [설정 파일](.env.example)의 기본값 `deploy`는 배포 권한이 있을 때 사용합니다. 필요한 서버 코드를 버전별 폴더에 설치하며 운영 링크나 모델을 교체하지 않습니다.
- `MCP_FINANCE_CHECKS`는 검증 파일이 다른 폴더에 있을 때만 파일 경로를 넣습니다. `PYTHON_EXE`는 Python 3.12 자동 탐색이 실패했을 때 지정합니다.
- 실행기는 필요하면 WinGet으로 Python 3.12와 Node.js 22.12 이상 설치를 시도합니다. Windows의 설치 승인이 필요할 수 있습니다. 이어서 PC용 `.venv`와 Excel 모듈을 준비하고 DB와 모델 상태를 확인합니다.

### 4. 정상 동작 확인

기본 브라우저에서 [MCP TEST](http://127.0.0.1:8766/)가 열립니다. 다음부터는 같은 `MCP TEST.cmd`를 더블클릭하면 됩니다. 포트를 변경했다면 아래 주소도 바꾸세요.

```powershell
$s = Invoke-RestMethod http://127.0.0.1:8766/api/status
$s.model_state
$s.model_worker.resident
$s.coverage.counts
```

`ready`, `True`와 데이터 건수가 보이면 채팅창에서 **“2022년 삼성전자 특허 출원 수를 알려줘”**라고 질문하세요. 실행 내역에서 기업과 연도 조건을 확인하고 결과 표에 건수가 표시되는지 보세요. 이어서 **“그다음 해와 비교해 줘”**라고 입력하면 이전 조건을 이어 쓰는지도 확인할 수 있습니다.

| 증상 | 먼저 확인할 내용 |
| --- | --- |
| SQLite 연결 실패 | `MCP_DATA_DIR`의 실제 파일명과 기업 DB·재무 검증 파일의 버전 |
| SSH는 되지만 `verify` 실패 | 관리자에게 현재 소스 버전의 배포 여부와 원격 경로 확인 |
| 다른 앱이 포트 사용 중 | `.env`에서 `KTL_CHAT_PORT=8786`으로 바꾼 뒤 재실행. 브라우저 탭을 닫아도 서버는 계속 실행됩니다. |
| `busy`, `loading`, `waiting_gpu` | 모델이 준비될 때까지 기다린 뒤 상태 재확인 |
| 모델이 오프라인이거나 첫 질문에서 오류 | 관리자에게 상주 워커와 서버 환경변수 `KTL_CHAT_MODEL_ID`, `KTL_CHAT_RESIDENT_DIR`, `KTL_BASE_MODEL` 확인 요청 |

터미널에서는 `.\chat\Start-McpTest.ps1 -Setup`으로 같은 과정을 실행할 수 있습니다. `-NoBrowser`를 추가하면 브라우저를 열지 않고 검사합니다. [.env를 사용하는 자동 설치와 수동 실행의 차이](chat/README.md#windows-자동-설치)를 확인하세요.

## Linux와 WSL에서 MCP TEST 시작

**처음에는 [`./setup.sh`](setup.sh), 다음부터는 [`./start.sh`](start.sh)를 실행합니다.** 아래 명령은 모두 **내 PC의 Bash 터미널**에서 실행하세요. WSL 사용자는 PowerShell에서 `wsl -d Ubuntu`로 들어갑니다.

PC에서 SQLite 자료를 읽고, 질문과 분석에 필요한 조회 결과를 SSH로 KTL 서버에 보냅니다. 35B 모델은 서버에서 실행하므로 PC에 GPU나 CUDA가 없어도 됩니다.

### 1. 설치 전 준비

관리자에게 다음 세 가지를 확인하세요. **실제 접속 정보와 데이터 파일은 Git에 포함되지 않습니다.**

- 이 저장소에 대한 GitHub 접근 권한과 KTL 서버에 로그인할 권한
- KTL 서버 주소, SSH 포트와 계정, 서버 지문, MCP 배포 기준 폴더와 서버 Python 실행 파일의 절대 경로
- 조회용 `test.sqlite` 파일과 기업 재무 조회에 필요한 추가 파일 두 개(3단계)

Ubuntu 22.04 이상 또는 Python 3.10 이상을 지원하는 Debian 계열에서 아래 명령으로 기본 도구를 준비합니다.

```bash
sudo apt-get update
sudo apt-get install -y git openssh-client nano curl python3 python3-venv xdg-utils
python3 --version
```

### 2. KTL 서버에 SSH로 자동 접속하기

**이미 접속 가능한 SSH 별칭이 있다면** 아래 연결 검사부터 진행하고, 이후 `ktl`을 그 별칭으로 바꾸세요. GitHub와 KTL은 각각 인증합니다.

처음이라면 본인 계정으로 키를 만듭니다. 같은 이름의 키가 이미 있다면 덮어쓰지 마세요. 키를 만들 때 암호를 설정하면 아래에서 SSH 에이전트에 등록할 수 있습니다.

```bash
mkdir -p ~/.ssh
chmod 700 ~/.ssh
ssh-keygen -t ed25519 -C "mcp-client" -f ~/.ssh/id_ed25519_ktl
cat ~/.ssh/id_ed25519_ktl.pub
```

마지막 명령이 출력한 **공개키(`.pub`)만** 관리자에게 전달해 KTL 계정에 등록합니다. 개인키는 PC에 보관합니다. 아래 명령으로 SSH 설정을 여세요.

```bash
nano ~/.ssh/config
```

기존 설정을 유지하고 아래 블록을 추가합니다. `HostName`, `User`, `Port`를 관리자가 알려준 값으로 바꾸세요. `Host ktl`의 `ktl`이 5단계에서 사용할 별칭입니다.

```sshconfig
Host ktl
    HostName server.example.invalid
    User your_account
    Port 22
    IdentityFile ~/.ssh/id_ed25519_ktl
    IdentitiesOnly yes
```

nano에서 `Ctrl+O` → `Enter` → `Ctrl+X` 순서로 저장하고 닫습니다.

```bash
chmod 600 ~/.ssh/config ~/.ssh/id_ed25519_ktl
```

키에 암호를 설정했다면 현재 터미널에서 다음 명령을 실행합니다. 이미 SSH 에이전트가 실행 중이면 `ssh-add`만 실행하세요.

```bash
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519_ktl
```

**연결 검사**에서 처음 표시되는 서버 지문을 관리자에게 받은 지문과 대조하고 일치할 때만 승인하세요. 첫 명령은 연결을 확인하고 바로 돌아옵니다.

```bash
ssh ktl true
ssh -T -o BatchMode=yes ktl 'echo KTL_CONNECTED'
```

두 번째 명령에서 추가 입력 없이 `KTL_CONNECTED`가 표시되면 다음 단계로 넘어갑니다. 실행기도 이 방식으로 접속합니다.

### 3. PC에 SQLite 데이터 놓기

파일을 `~/Downloads`에 전달받은 경우의 예시입니다. 실제 다운로드 폴더가 다르면 복사할 원본 경로를 바꾸세요. 데이터는 저장소 밖에 둡니다.

```bash
mkdir -p ~/MCP-Data
chmod 700 ~/MCP-Data
cp -i ~/Downloads/test.sqlite ~/MCP-Data/
```

기업 규모·재무·기술 정보도 조회하려면 **같은 버전으로 제공된 두 파일**을 함께 복사합니다. `companies.sqlite`가 있으면 실행 시 `finance_checks.json`도 검사합니다.

```bash
cp -i ~/Downloads/companies.sqlite ~/Downloads/finance_checks.json ~/MCP-Data/
```

`ls -lh ~/MCP-Data/`로 파일명과 크기를 확인하세요.

```text
~/MCP-Data/
├── test.sqlite           필수 · 기업 명부, 특허, 뉴스, 논문
├── companies.sqlite      선택 · 기업 규모, 재무, 기술 정보
└── finance_checks.json   기업 DB 사용 시 필수 · 재무 단위 검증
```

WSL에서 Windows의 `C:\MCP-Data`에 있는 자료를 바로 읽으려면 복사를 생략하고 5단계에서 `MCP_DATA_DIR=/mnt/c/MCP-Data`로 지정하세요.

### 4. Git에서 코드 받고 설치 시작하기

아래 명령은 HTTPS로 Linux 홈 폴더에 복제합니다. 이미 내려받았다면 저장소 폴더에서 `./setup.sh`만 실행하세요.

```bash
cd ~
git clone https://github.com/Woohyeon12/MCP-Training-qwen.git
cd MCP-Training-qwen
./setup.sh
```

실행기가 `.venv-linux`에 Python 가상환경과 Excel 모듈을 준비합니다. Node.js 22.12 이상이 없으면 x64 또는 ARM64용 공식 바이너리를 내려받아 SHA-256을 확인합니다. 설치 중 누락된 시스템 패키지에 대해 `sudo` 암호를 요청할 수 있습니다.

### 5. 자동으로 열린 `.env.linux` 수정하기

처음 실행하면 [설정 예시](.env.linux.example)를 `.env.linux`로 복사해 편집기로 엽니다. 아래는 예시입니다. **2단계의 별칭과 3단계의 폴더를 그대로 썼다면 우선 서버 경로 두 줄을 관리자에게 받은 값으로 바꾸세요.**

```dotenv
MCP_DATA_DIR=~/MCP-Data
MCP_FINANCE_CHECKS=
KTL_SSH_HOST=ktl
KTL_CHAT_REMOTE_DIR=/opt/mcp/chat/remote
KTL_CHAT_REMOTE_PYTHON=/opt/mcp/.venv/bin/python
KTL_RELEASE_MODE=verify
KTL_CHAT_PORT=8766
```

| 항목 | 입력할 값 |
| --- | --- |
| `MCP_DATA_DIR` | **내 PC**에서 `test.sqlite`가 들어 있는 폴더. `~/` 또는 절대 경로를 쓰세요. `$HOME`은 자동 치환되지 않습니다. |
| `MCP_FINANCE_CHECKS` | 같은 폴더라면 빈칸 유지. 다른 곳에 있으면 `finance_checks.json` 파일까지 포함한 경로를 씁니다. |
| `KTL_SSH_HOST` | 2단계에서 확인한 `Host` 별칭. 계정과 포트는 `~/.ssh/config`에 둡니다. |
| `KTL_CHAT_REMOTE_DIR` | **KTL 서버**의 배포 기준 폴더. 실행기가 `releases/버전`을 붙이므로 해당 부분을 제외합니다. |
| `KTL_CHAT_REMOTE_PYTHON` | **KTL 서버**의 [35B 워커 설정](chat/README.md#수동-실행-조건)을 읽는 Python 실행 파일. 두 서버 경로 모두 공백 없는 절대 경로를 씁니다. |
| `KTL_RELEASE_MODE` | 기본 `verify`로 동일 버전이 배포되었는지 확인합니다. 해당 버전이 없고 배포 권한이 있을 때만 `deploy`를 사용하세요. |
| `KTL_CHAT_PORT` | 내 PC의 웹 포트. 기본 `8766`이 사용 중이면 `8786` 등 빈 포트를 씁니다. |

한 줄에 `이름=값`을 씁니다. **비밀번호, 개인키, 토큰은 넣지 마세요.** Windows용 `.env`와 Linux용 `.env.linux`는 별도입니다. `source`로 실행하거나 `KTL_LOCAL_PYTHON`을 추가할 필요가 없습니다.

저장 후 편집기를 닫으면 SQLite와 KTL 연결을 검사하고 브라우저를 엽니다. 편집기가 열리지 않았다면 `nano .env.linux`로 수정한 뒤 `./start.sh`를 실행하세요. 기존 설정 파일은 자동으로 덮어쓰지 않습니다.

### 6. 첫 조회 확인과 다음 실행

Linux에서는 기본 브라우저, WSL에서는 Windows 브라우저가 열립니다. 직접 접속할 때는 터미널에 표시된 주소를 사용하세요. 기본 주소는 [8766](http://127.0.0.1:8766/)이고, 포트를 바꾼 경우 [8786](http://127.0.0.1:8786/) 등으로 접속합니다.

1. 상단에 **KTL 연결됨**이 표시되고 하단에 모델 준비 상태와 로컬 자료 건수가 보이는지 확인합니다.
2. **“2022~2023년 삼성전자 특허 출원 수를 연도별로 알려줘”**를 입력해 두 해의 건수가 표시되는지 확인합니다.
3. 같은 대화에서 **“이 표에서 전년 대비 증감과 증감률을 계산해 줘”**를 입력해 직전 결과가 이어지는지 확인합니다.

다음부터는 새 터미널에서 아래 두 줄만 실행하세요. 같은 설정의 서버가 이미 있으면 재사용합니다.

```bash
cd ~/MCP-Training-qwen
./start.sh
```

브라우저 없이 검사하려면 `./start.sh --no-browser`를 사용하세요. 첫 설치부터 `./setup.sh --no-browser`를 쓰면 설정 파일이 없을 때 예시를 복사하고 멈춥니다. 값을 저장한 뒤 `./start.sh --no-browser`를 실행하세요.

### 7. 실행이 안 될 때

| 증상 | 확인 방법 |
| --- | --- |
| Git 복제 실패 | 해당 저장소의 접근 권한과 GitHub 인증을 확인합니다. KTL에 공개키를 등록해도 GitHub 권한은 생기지 않습니다. |
| SSH 접속 실패 | `Could not resolve hostname`은 별칭과 주소, `Permission denied (publickey)`는 계정·키 등록·`ssh-add`를 확인하고 2단계 연결 검사를 반복합니다. |
| SQLite 연결 실패 | `ls -lh ~/MCP-Data/`로 필수 파일과 권한을 확인합니다. 기업 DB를 쓰면 재무 검증 파일의 위치와 버전도 대조합니다. |
| `verify` 실패 또는 `Invalid release directory` | 서버 배포 기준 폴더와 Python 경로, 해당 저장소 버전의 배포 여부를 관리자에게 확인합니다. |
| 포트 사용 중 | 탭을 닫아도 서버가 남습니다. `nano .env.linux`로 빈 포트를 지정하고 `./start.sh`를 다시 실행합니다. |
| 35B 응답 대기 또는 연결 실패 | `busy`, `loading`, `waiting_gpu`는 준비를 기다립니다. 계속 실패하면 관리자에게 상주 워커와 비대화식 SSH의 `KTL_CHAT_MODEL_ID`, `KTL_CHAT_RESIDENT_DIR`, `KTL_BASE_MODEL` 설정 확인을 요청합니다. |

서버가 시작된 뒤의 로그는 저장소 폴더에서 `tail -n 100 .venv-linux/server-8766.log`로 확인합니다. 포트 번호는 설정값에 맞추세요. 로그를 공유하기 전에 접속 정보와 질문·조회 내용을 가리세요.

## KTL 서버에서 모델 학습

이 절의 명령은 **KTL Linux 서버의 Bash**에서 실행합니다. Windows 실행기의 `.env`는 학습에 적용되지 않습니다. 서버에서 소스를 받을 권한, 배정된 GPU 한 장, 로컬 모델과 토크나이저, 학습 자료 및 결과를 저장할 공간이 필요합니다.

### 학습 환경 준비

먼저 PC에서 `ssh ktl`로 로그인하세요. 아래의 `git clone`과 `cd`는 서버에 처음 코드를 받을 때 실행합니다. 이후 모든 명령은 `pipeline.py`가 있는 저장소 루트에서 실행하세요.

```bash
git clone https://github.com/Woohyeon12/MCP-Training-qwen.git
cd MCP-Training-qwen
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r training/requirements.txt
nvidia-smi
```

[학습 패키지 목록](training/requirements.txt)은 학습 워커에서 사용한 버전입니다. 설치 전에 서버의 CUDA와 호환되는 PyTorch 빌드인지 확인하세요. 원격 채팅 서버는 [별도 의존성](chat/remote/requirements.txt)을 사용하므로 가상환경을 분리하세요.

아래 `0`은 예시입니다. 관리자에게 배정받은 GPU 번호를 넣고 **표시되는 GPU 수가 1개이며 BF16을 지원하는지** 확인하세요. 이미 컨테이너에서 GPU 한 장만 보이게 설정했다면 아래 첫 줄을 생략하세요.

```bash
export CUDA_VISIBLE_DEVICES=0
python -c "import torch; print(torch.cuda.device_count(), torch.cuda.is_bf16_supported())"
python pipeline.py train --help
```

### 입력 파일 준비

아래는 명령에서 사용할 경로 예시입니다. 실제 자료가 다른 곳에 있으면 이후 명령의 경로를 함께 바꾸세요. `private/run`은 학습 결과를 쓸 새 폴더입니다.

```text
models/qwen/                 Qwen3.5-35B-A3B 가중치, config.json, 토크나이저
private/
├── splits/
│   ├── train.json.gz        SFT 학습 3,000건
│   ├── validation.json.gz   검증 300건
│   ├── pool.json.gz         GRPO 후보 탐색 6,000건
│   ├── unseen.json.gz       다른 조합에서 성능 저하 확인 200건
│   └── manifest.json        데이터 버전과 검증 정보
└── test.json.gz             최종 비교용 고정 시험 500건
```

**위 파일을 모두 받았다면 생성 단계를 건너뛰고 아래의 `audit`부터 실행하세요.** 각 `.json.gz`는 조회 결과를 고정한 JSON 배열입니다. 이 자료를 재생해 학습할 때는 SQLite와 질문 생성 서버가 필요 없습니다.

### 생성과 검산

<details>
<summary>학습 자료를 새로 만들어야 할 때만 펼치세요</summary>

`generate`는 기본 설정에서 4개 분할용 입력 9,500건을 받아 `private/splits`를 만듭니다. `private/test.json.gz` 500건은 미리 별도로 준비하세요. 시험 문항은 생성 입력에 넣지 않습니다.

- `private/briefs.jsonl`의 한 줄마다 `split`, `stratum`, `depth`와 생성 지시인 `brief` 또는 검토한 `question`·`steps`를 넣습니다. 후속 질문에는 직전 표를 만드는 `setup` 배열도 필요합니다.
- [분포 설정](config/training.json)의 `sizes`와 `by_depth`를 맞추세요. 깊이는 가장 긴 선행 경로를 뜻합니다. 조회가 없는 질문은 깊이 0입니다.
- `brief`로 질문을 생성할 때는 서버의 `127.0.0.1:8001/v1/completions`에 설정된 생성 모델(기본 `gpt-oss-120b`)을 준비하세요. 기사 속 지표를 검산하는 `news_values`에는 [작성 모델 설정](config/model.json)의 `serve.writer`도 필요합니다.

아래 두 줄은 입력 형식 예시입니다. 실제 생성에는 설정된 분량 전체가 필요합니다.

```jsonl
{"split":"train","stratum":"route","depth":0,"brief":"조회가 필요 없는 업무 문서 작성 요청"}
{"split":"pool","stratum":"user","depth":1,"question":"2022년부터 2024년까지 연도별 특허 출원 건수","steps":[{"op":"patent_count","years":[2022,2024]}]}
```

서버의 `MCP_DATA_DIR`에 읽기 전용 SQLite 자료가 있는 폴더를 지정합니다. 기업 지표를 쓰면 기업 DB와 단위 검증 파일도 준비하세요.

```bash
export MCP_DATA_DIR=/path/to/mcp-data
python pipeline.py generate --briefs private/briefs.jsonl --data private/splits --test private/test.json.gz
```

중단된 생성은 입력과 설정을 유지하고 같은 명령으로 재개합니다. `manifest.json`이 이미 생성된 폴더는 보존하고 새 데이터에는 새 경로를 쓰세요. 다음 데이터 생성에 `--feedback private/run/probes.jsonl`을 추가하면 이전 학습 후보의 오류 유형별 빈도를 반영합니다.

</details>

기존 자료를 받았거나 새로 만들었다면 다음 명령으로 분할별 수량과 문항 중복 등을 검사하세요. 오류가 나오면 먼저 자료와 [학습 설정](config/training.json)을 대조하세요. 학습 시작 시에는 `manifest.json`과 실제 파일의 일치 여부도 확인합니다.

```bash
python pipeline.py audit --data private/splits --test private/test.json.gz
```

학습 메시지를 따로 검토하려면 `python pipeline.py export --data private/splits --test private/test.json.gz --output private/messages`를 실행합니다. 바로 학습할 경우 생략하세요.

### 학습과 평가

지도 미세조정(SFT)부터 강화학습(GRPO)과 최종 평가까지 실행하려면 다음 명령 **한 개만** 사용하세요. SFT가 정상 종료되면 같은 실행 폴더에서 GRPO 후보 탐색을 시작합니다. 장시간 실행할 때는 SSH 연결이 끊겨도 유지되는 서버 작업 세션을 사용하세요.

```bash
python pipeline.py train --data private/splits --test private/test.json.gz --base models/qwen --run private/run
```

| 단계 | 기본 설정과 진행 조건 |
| --- | --- |
| SFT | 기본 모델을 NF4로 불러와 LoRA를 1 epoch 학습합니다. 학습률 `1e-5`, rank 16, alpha 32, 최대 길이 16,384입니다. 사용자 질문과 도구 관찰은 손실에서 제외합니다. |
| 후보 탐색 | 후보당 8회 시도한 뒤 성공이 없으면 16회, 성공이 1~2회면 8회 더 탐색합니다. 복구 가능한 오류 320건과 유지할 정답 80건이 부족하면 GRPO 갱신을 중지합니다. |
| GRPO | 기본 10주기, 학습률 `2e-6`, 그룹 크기 8입니다. 주기별로 오류 32건과 정답 8건을 배정합니다. 누적 16·32·64·100회에서 갱신 가능 여부를 확인하고 경로 및 턴별 보상을 사용합니다. |
| 검증과 최종 시험 | 주기별 30건으로 다음 가중치를 정하고 전체 검증과 별도 조합 검사를 거쳐 채택 여부를 결정합니다. 이후 기본 모델·SFT·GRPO를 같은 시험 500건으로 비교합니다. |

<details>
<summary>SFT만 실행하거나 완료된 SFT에서 GRPO를 시작하려면</summary>

SFT만 실행합니다.

```bash
python pipeline.py sft --data private/splits --test private/test.json.gz --base models/qwen --run private/run
```

같은 실행 폴더에 `job.json`과 `sft/adapter/fit-report.json`이 있고 SFT가 완료된 경우에만 GRPO를 시작합니다.

```bash
python pipeline.py grpo --data private/splits --test private/test.json.gz --base models/qwen --run private/run
```

기존 실험을 이어갈 때는 모델·데이터·학습 설정과 경로를 유지하세요. 조건을 바꾼 새 실험에는 비어 있거나 새로 만들 `--run` 폴더를 지정합니다.

</details>

### 진행 상황과 결과 확인

서버의 다른 터미널에서 같은 저장소 폴더로 이동한 뒤 실행하세요.

```bash
source .venv/bin/activate
python pipeline.py status --run private/run
python pipeline.py status --run private/run --compare
```

첫 상태 파일이 생기기 전에는 `No status available`이 표시될 수 있습니다. `--compare`는 진행 중에는 주기별 검증을, 완료 후에는 최종 비교도 보여 줍니다. `--run`을 생략하면 Docker에서 `mcp.run` 라벨로 실행 폴더를 찾습니다. 다른 라벨을 쓰면 `MCP_RUN_LABEL`을 설정하세요.

| `private/run/` 아래 파일 | 확인할 내용 |
| --- | --- |
| `sft/adapter/fit-report.json` | SFT 완료와 검증 손실 |
| `selection.json`, `review-queue.json` | 후보 선별 현황과 추가 검토가 필요한 문항 |
| `validation.json` | 전체 검증 결과와 채택 근거 |
| `comparison.md`, `comparison.json` | 세 모델의 최종 시험 결과, 문항별 정오 변화와 누락 |
| `status.json` | 전체 종료 시 `stage=complete`. `decision.selected`에서 `sft` 또는 `grpo` 확인 |

이 평가는 도구 호출, 인수, 결과, 근거 연결과 종료를 검사합니다. 최종 서술의 품질은 실제 챗봇에서 별도로 확인하세요. **학습 완료 후에도 운영 모델은 자동으로 변경되지 않습니다.**

## 학습한 모델을 MCP TEST에 연결

PC와 서버에 같은 배포본을 사용하세요. `node chat/ops/release.mjs id`가 서버의 `releaseId`와 다르면 관리자에게 일치하는 배포본을 요청하세요.

기본 35B로만 질문할 때는 이 절을 건너뛰세요. 서버 관리자가 먼저 [원격 채팅 환경](chat/README.md#수동-실행-조건)을 준비합니다. 학습 환경과 채팅 서버는 Transformers와 MCP 패키지 버전이 달라 각각 별도 가상환경을 사용합니다.

1. [채택 기록 검사](chat/remote/grpo_service.py)는 완료된 실행만 허용합니다. 현재 형식은 `status.json`의 `decision.selected=grpo`와 `grpo/`를, 주기별 형식은 `selection.json`과 선택된 `cycle-NN/receipt.json` 및 `cycle-NN/adapter/`의 가중치를 대조합니다.
2. 원격 MCP와 GPU 워커 양쪽에 `KTL_CHAT_GRPO_RUN`을 설정합니다. 값은 `status.json`이 있는 실행 폴더의 절대 경로입니다. 서버에서 `KTL_CHAT_MODEL_ID`를 채택된 어댑터의 SHA-256으로 맞추고, 비대화식 SSH에서도 읽을 수 있게 합니다.
3. 서버 관리자가 GPU 1의 기본 35B에 채택한 어댑터를 한 번 적재하고 [공유 모듈](chat/remote/shared_worker.py)로 모드를 전환합니다. 기본 요청에서는 어댑터를 끄고 GRPO 요청에서는 켭니다. 워커 실행 서비스는 서버에서 별도로 관리합니다. PC 설치 스크립트는 모델을 교체하지 않습니다.
4. [모델 설정](config/model.json)에서 `chat.models.grpo.enabled=true`이고 두 모델의 `socket`이 `alpha.sock`인지 확인합니다. [동일 버전 배포 및 연결 검사](chat/README.md#모델-연결) 후 PC 앱을 다시 실행합니다.
5. 화면 아래에서 **기본 35B**, **GRPO**, **비교** 중 하나를 선택합니다. 비교는 같은 질문을 두 모델에 보내고 결과를 따로 표시합니다. GPU는 추론 요청을 한 번에 하나씩 처리합니다. 응답 시간 상세에서 GPU 대기와 모델 추론 시간을 구분해 비교하세요.

## 개발자 참고

### 코드만 검증하기

실제 모델과 DB가 없어도 가상 사례로 회귀 테스트를 실행할 수 있습니다. Python 3.12, Node.js 22.12 이상과 루트 [requirements.txt](requirements.txt)가 설치된 별도 개발 환경을 사용하세요.

```bash
python -B -X utf8 -m unittest discover -s tests
python -B -X utf8 -m unittest discover -s chat/tests
node --test chat/tests/*.test.mjs
```

### 저장한 응답 다시 채점하기

```bash
python pipeline.py evaluate --panel private/test.json.gz --baseline private/run/scores/base-locked.json --candidate private/run/scores/grpo-locked.json
```

[오프라인 재채점](evaluation/runner.py)은 문항과 기존 응답의 ID를 맞춰 도구 호출과 종료를 다시 검사합니다. 모델을 새로 실행하지 않으므로 응답 시간은 최초 측정값입니다.

### MCP 실행

브라우저를 쓰는 경우 [Windows](#windows에서-mcp-test-시작) 또는 [Linux·WSL](#linux와-wsl에서-mcp-test-시작) 실행 절차를 사용하세요. [웹과 같은 SSH 연결을 쓰는 명령줄 도구](chat/README.md#모델-연결)는 `python pipeline.py mcp status`로 확인합니다. 이 명령은 터미널에 직접 설정한 환경변수를 읽습니다.

별도의 [표준 입출력 MCP 서버](serving/server.py)는 아래 명령으로 시작합니다. 브라우저는 열리지 않습니다. 클라이언트의 실행 파일을 `python`으로, 인수를 `/절대경로/pipeline.py serve`로 지정합니다.

```bash
python pipeline.py serve
```

- `MCP_DATA_DIR` 기본값은 저장소 아래 `data`입니다. 재무 단위 검증 파일의 별도 경로는 `MCP_FINANCE_CHECKS`로 지정합니다. 유사도 검색은 로컬 `MCP_EMBED_MODEL`(기본 `models/bge-m3`)과 PyTorch, Transformers를 사용합니다.
- `capabilities`로 도구 인수를, `coverage`로 수록 범위를 확인합니다. `ask`는 자연어 질문을 받고 `analyze_records`는 JSON 계획을 실행합니다. 이전 표를 쓰면 `reportKey`, 이전 답변을 요약하면 `recapKey`를 `context`로 보냅니다.
- 자연어 질문에는 별도 모델 서버가 필요합니다. `serve.port`의 `/v1/chat/completions`에 `serve.planner`와 `serve.writer`에서 지정한 모델을 준비합니다. 기본 모델 하나로 시험할 때는 두 이름을 같게 하고 `serve.mode`를 `steps`로 설정합니다.

### 질문 처리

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

[라우터](serving/routing.py)가 정책 출력을 읽고 [서버](serving/server.py)가 답변 경로를 실행합니다. 일반 대화와 조건 확인에는 SQLite를 열지 않습니다. 잘못된 계획을 임의의 일반 답변으로 바꾸지 않습니다. 결과의 `route`, `state`, `timing.source_reads`, `trace`로 분기와 실제 읽기 횟수를 구별할 수 있습니다.

[config/model.json](config/model.json)의 `serve.mode`로 표준 입출력 서버의 입력 형식을 정합니다. 브라우저의 모델 선택은 `chat.models`에서 설정합니다.

| 모드 | 첫 결정 | 후속 행동 |
| --- | --- | --- |
| `trajectory` | 학습한 모델이 `plan`, `update`, `tool_calls`를 출력 | 관찰 결과의 식별자와 필드 경로를 확인하고 다음 호출을 작성합니다. 완료 시 빈 호출 배열로 끝냅니다. |
| `steps` | 기본 모델이 `{"route":"answer"}`, `{"route":"clarify","reason":"…"}` 또는 `{"steps":[…]}` 중 하나를 출력 | 명시한 계획을 검증하고 실행합니다. 오류가 있으면 한 번 다시 요청합니다. |

`trajectory`에서 `answer`와 `clarify`는 독립된 제어 동작입니다. 정책은 결정과 종료를 학습하고, 답변 본문은 별도의 `writer`가 작성합니다. 결과를 계산할 때는 반환된 표 전체를 사용합니다. 모델이 관찰하는 미리보기에는 최대 12행과 생략 여부가 포함됩니다.

### 공통 실행기와 설정

[계획 검증](core/schema.py)에서 도구 인수와 참조 순서를 검사하고 [공통 실행기](core/executor.py)에서 선행 결과를 인수에 연결합니다. [학습 자료 생성](generation/dataset.py)은 조회 근거를 고정하고 [학습과 평가](core/replay.py)는 고정한 근거로 같은 연산을 다시 실행합니다. [서비스](serving/engine.py)는 읽기 전용 자료를 조회하고 표시용 표와 설명을 작성합니다. 도구를 추가할 때는 [조회 조건 연결](tools/query.py), [저장소](tools/store.py), [MCP 등록](serving/tools.py)과 [경로 비교 테스트](tests/test_sources.py)를 함께 확인합니다.

| 변경할 내용 | 파일 |
| --- | --- |
| 모델, 로컬 포트, SSH 경로, 브라우저 모델 선택 | [model.json](config/model.json) |
| 생성 분포, 깊이, SFT, GRPO 후보와 주기 | [training.json](config/training.json) |
| 채점 가중치, 부분점수와 난도 기준 | [evaluation.json](config/evaluation.json) |
| 최대 단계, 미리보기, 토큰 예산, 캐시와 시간 제한 | [execution.json](config/execution.json) |
| 자료 파일명, 조회 한도, 임베딩 | [tools.json](config/tools.json) |
| 생성, 경로 선택, 실행계획, 근거 판별과 요약 지시 | [prompts](prompts/) |

### 코드 위치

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

## 개발 기록

**[전체 파이프라인과 개발 기록](docs/README.md)** · [학습](docs/training.md) · [MCP 실행](docs/runtime.md) · [성능 평가](docs/evaluation.md) · [실험 이력](docs/history.md) · [실패 사례](docs/failures.md) · [집계 CSV](docs/metrics/README.md)

실험 기록에는 후속 실험 환경의 결과도 포함됩니다. 설치와 재현은 [현재 저장소의 실행 안내](docs/reproduce.md)를 기준으로 확인하세요.
