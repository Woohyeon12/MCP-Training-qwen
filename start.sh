#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
umask 077
if (( $# > 1 )) || [[ -n "${1:-}" && "$1" != --no-browser ]]; then
    echo '사용법: ./start.sh [--no-browser]' >&2
    exit 2
fi
if [[ ! -e .env.linux ]]; then
    (set -C; cat .env.linux.example > .env.linux)
    echo '처음 실행합니다. .env.linux에 자료 폴더와 KTL 접속 설정을 저장하세요.'
    editor=${EDITOR:-}
    if [[ -z "$editor" ]]; then
        editor=$(command -v nano || command -v editor || command -v vi || true)
    fi
    if [[ -t 0 && -t 1 && $# == 0 && -n "$editor" ]]; then
        "$editor" .env.linux
    else
        echo '설정을 저장한 다음 ./start.sh를 다시 실행하세요.' >&2
        exit 1
    fi
fi
export PATH="$PWD/.venv-linux/bin:$PATH"
if [[ ! -x .venv-linux/bin/python ]] || ! command -v node >/dev/null; then
    echo '먼저 ./setup.sh로 Linux 실행 환경을 준비하세요.' >&2
    exit 1
fi
exec node chat/ops/start.mjs "$@"
