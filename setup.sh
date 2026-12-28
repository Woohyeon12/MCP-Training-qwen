#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
umask 077

# Install only missing system tools. Node and the web client's Python packages stay in this checkout.
missing=()
command -v ssh >/dev/null || missing+=(openssh-client)
command -v curl >/dev/null || missing+=(curl)
if ! python3 -I -c 'import ensurepip, sqlite3, venv' 2>/dev/null; then
    missing+=(python3 python3-venv)
fi
if ((${#missing[@]})); then
    if ! command -v apt-get >/dev/null; then
        echo "다음 패키지를 설치한 뒤 재실행하세요: ${missing[*]}" >&2
        exit 1
    fi
    admin=()
    if ((EUID != 0)); then admin=(sudo); fi
    "${admin[@]}" apt-get update
    "${admin[@]}" apt-get install -y "${missing[@]}" ca-certificates
fi

echo '[1/4] Linux 전용 Python 가상환경 준비'
python3 -I -c 'import sys; sys.version_info >= (3, 10) or sys.exit("Python 3.10 이상이 필요합니다.")'
if [[ ! -x .venv-linux/bin/python ]]; then
    python3 -I -m venv .venv-linux
fi
.venv-linux/bin/python -I -m pip install --disable-pip-version-check --quiet XlsxWriter==3.2.9

echo '[2/4] Node.js 확인'
export PATH="$PWD/.venv-linux/bin:$PATH"
if ! node -e 'const [a,b]=process.versions.node.split(".").map(Number);process.exit(a>22 || a===22 && b>=12 ? 0 : 1)' 2>/dev/null; then
    # Pinned binaries from nodejs.org/dist/v24.24.0/SHASUMS256.txt
    version=v24.24.0
    case "$(uname -m)" in
        x86_64) arch=x64; sha=dde10a3a9dc4b3a942ecd0aef322dd9ed3ad869eebe7988cfba8101efd6ea937 ;;
        aarch64|arm64) arch=arm64; sha=b6f6681e3560e4d61ffbcd6686e25640624276f4b6b28015647bbeee0fb9a5a8 ;;
        *) echo 'Node.js 22.12 이상을 설치하고 재실행하세요.' >&2; exit 1 ;;
    esac
    dist="node-$version-linux-$arch"
    temp=$(mktemp -d .venv-linux/node.XXXXXXXX)
    trap 'rm -f -- "$temp/node.tar.gz" "$temp/node"; rmdir -- "$temp"' EXIT
    curl -fsS --retry 2 --connect-timeout 15 "https://nodejs.org/dist/$version/$dist.tar.gz" -o "$temp/node.tar.gz"
    printf '%s  %s\n' "$sha" "$temp/node.tar.gz" | sha256sum --check -
    tar -xzf "$temp/node.tar.gz" -C "$temp" --strip-components=2 "$dist/bin/node"
    "$temp/node" --version
    mv -- "$temp/node" .venv-linux/bin/node
fi

bash ./start.sh "$@"
