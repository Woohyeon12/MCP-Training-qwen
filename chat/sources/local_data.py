"""Serve the public read-only tools over the desktop bridge's JSON-lines protocol."""

import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path


def serve(store):
    for line in sys.stdin:
        request_id = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("조회 요청은 JSON 객체여야 합니다.")
            request_id = request.get("id")
            data = store(request["name"], request["args"])
        except ValueError as exc:
            data = {"error": str(exc)[:200]}
        except (KeyError, TypeError, sqlite3.Error):
            data = {"error": "로컬 조회 조건 또는 자료 파일을 확인하세요."}
        print(
            json.dumps({"id": request_id, "data": data}, ensure_ascii=False, separators=(",", ":")),
            flush=True,
        )


def main():
    # Python -I ignores PYTHONPATH. Import only from this checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.config import TOOLS

    os.environ.setdefault("MCP_DATA_DIR", TOOLS["desktop_data_dir"])
    from tools.store import Store

    store = Store()
    with closing(store.db):
        serve(store)


if __name__ == "__main__":
    main()
