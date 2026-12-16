"""Socket client for a separately managed model worker."""
import contextlib
import json
import os
from pathlib import Path
import socket
import time


APP = Path(__file__).resolve().parent
ALPHA_SHA = os.environ.get("KTL_CHAT_MODEL_ID", "")
RUNTIME = Path(os.environ.get("KTL_CHAT_RESIDENT_DIR", APP / "run"))
SOCKET = RUNTIME / "alpha.sock"


class Busy(RuntimeError):
    pass


def send(stream, message):
    stream.write((json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    stream.flush()


def read(stream, limit):
    line = stream.readline(limit + 1)
    if not line:
        raise ConnectionError("35B 상주 모델과의 연결이 끊겼습니다.")
    if len(line) > limit or not line.endswith(b"\n"):
        raise ValueError("35B 상주 모델의 메시지 길이가 잘못됐습니다.")
    value = json.loads(line)
    if not isinstance(value, dict):
        raise ValueError("35B 상주 모델 응답의 형식이 잘못됐습니다.")
    return value


@contextlib.contextmanager
def connection(path=SOCKET):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(3)
        sock.connect(str(path))
        with sock.makefile("rwb") as stream:
            yield sock, stream


def status(path=SOCKET):
    try:
        with connection(path) as (_, stream):
            send(stream, {"op": "status"})
            info = read(stream, 4096)
            if ALPHA_SHA and info.get("adapter") == ALPHA_SHA:
                return info
    except (OSError, ValueError):
        pass
    return {"state": "offline", "resident": False}


class Session:
    def __init__(self, sock, stream, info, deadline):
        self.sock, self.stream, self.info, self.deadline = sock, stream, info, deadline

    def generate(self, tokens, budget=3072, mode="alpha"):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("35B 응답 대기 시간이 초과됐습니다.")
        self.sock.settimeout(min(630, remaining))
        send(self.stream, {"prompt": tokens, "max_new_tokens": budget, "mode": mode})
        response = read(self.stream, 200000)
        if response.get("error"):
            raise RuntimeError(response["error"])
        return response


@contextlib.contextmanager
def session(deadline, path=SOCKET):
    with connection(path) as (sock, stream):
        send(stream, {"op": "session"})
        info = read(stream, 4096)
        if info.get("state") in {"busy", "waiting_gpu", "loading"}:
            gpu = f"GPU {info['gpu']}번" if info.get("gpu") is not None else "모델용 GPU"
            raise Busy({"busy": "35B가 다른 질문을 처리하고 있습니다.", "waiting_gpu": f"{gpu}을 다른 작업이 사용 중입니다.",
                        "loading": f"{gpu}에 35B를 적재하고 있습니다."}[info["state"]])
        if not ALPHA_SHA or info.get("state") != "ready" or info.get("adapter") != ALPHA_SHA or not info.get("resident"):
            raise RuntimeError("상주 모델과 KTL_CHAT_MODEL_ID 설정을 확인하세요.")
        yield Session(sock, stream, info, deadline)
