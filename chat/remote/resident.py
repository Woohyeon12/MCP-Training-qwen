"""Socket client for a separately managed model worker."""

import contextlib
import json
import os
import socket
import time
from pathlib import Path
from threading import Lock

from grpo_service import selected_adapter

from settings import HOME
from settings import read as read_json

APP = Path(__file__).resolve().parent
CONFIG = read_json(HOME / "config/model.json")
MODELS = CONFIG["chat"]["models"]
GENERATION = CONFIG["chat"]["generation"]
ALPHA_SHA = os.environ.get("KTL_CHAT_MODEL_ID", "")
RUNTIME = Path(os.environ.get("KTL_CHAT_RESIDENT_DIR", APP / "run"))
SOCKET = RUNTIME / MODELS["base"]["socket"]
ACTIVE = ("base", "grpo") if MODELS["grpo"]["enabled"] is True else ("base",)
SHARED = "grpo" in ACTIVE and MODELS["base"]["socket"] == MODELS["grpo"]["socket"]
_locks = {"base": Lock()}
if "grpo" in ACTIVE:
    _locks["grpo"] = _locks["base"] if SHARED else Lock()


class Busy(RuntimeError):
    pass


def worker(model):
    if model not in ACTIVE:
        raise ValueError("사용할 수 없는 모델입니다.")
    if model == "base":
        return SOCKET, ALPHA_SHA
    return RUNTIME / MODELS[model]["socket"], selected_adapter()["parent_sha256"]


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


def status(path=SOCKET, expected=ALPHA_SHA):
    try:
        with connection(path) as (_, stream):
            send(stream, {"op": "status"})
            info = read(stream, 4096)
            if expected and info.get("adapter") == expected:
                return info
    except (OSError, ValueError):
        pass
    return {"state": "offline", "resident": False}


def model_status(model):
    try:
        info = status(*worker(model))
        if SHARED and model == "grpo" and not info.get("shared"):
            return {"state": "unverified", "resident": False}
        if model == "grpo":
            info["cycle"] = selected_adapter()["cycle"]
        return info
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        # A missing or rejected comparison checkpoint must not block the base worker.
        return {"state": "unverified", "resident": False}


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
        if self.info.get("shared") and response.get("adapter_enabled") is not (mode == "alpha"):
            raise RuntimeError("응답의 실제 어댑터 상태가 선택한 모델과 다릅니다.")
        return response


@contextlib.contextmanager
def session(deadline, path=SOCKET, expected=ALPHA_SHA):
    with connection(path) as (sock, stream):
        send(stream, {"op": "session"})
        info = read(stream, 4096)
        if info.get("state") in {"busy", "waiting_gpu", "loading"}:
            gpu = f"GPU {info['gpu']}번" if info.get("gpu") is not None else "모델용 GPU"
            raise Busy(
                {
                    "busy": "35B가 다른 질문을 처리하고 있습니다.",
                    "waiting_gpu": f"{gpu}을 다른 작업이 사용 중입니다.",
                    "loading": f"{gpu}에 35B를 적재하고 있습니다.",
                }[info["state"]]
            )
        if (
            not expected
            or info.get("state") != "ready"
            or info.get("adapter") != expected
            or not info.get("resident")
        ):
            raise RuntimeError("상주 모델과 선택된 가중치 식별자를 확인하세요.")
        yield Session(sock, stream, info, deadline)


def generate(model, ids, budget, metrics=None):
    """Serialize requests per worker and never substitute one model for another."""
    if len(ids) + budget > GENERATION["context_tokens"]:
        raise ValueError("요약에 사용할 문서 수를 줄여 주세요.")
    path, expected = worker(model)
    lock = _locks[model]
    queued = time.monotonic()
    if not lock.acquire(timeout=GENERATION["queue_seconds"]):
        raise Busy("모델 요청이 밀려 있습니다. 잠시 뒤 다시 시도하세요.")
    try:
        # Other PCs share the worker lease but not this process's socket lock.
        queue_end = queued + GENERATION["queue_seconds"]
        while True:
            try:
                deadline = time.monotonic() + GENERATION["timeout_seconds"]
                with session(deadline, path, expected) as proc:
                    if model == "grpo" and SHARED and not proc.info.get("shared"):
                        raise RuntimeError("공유 워커의 GRPO 전환 기능을 확인하세요.")
                    mode = "router" if model == "base" else "alpha"
                    started = time.monotonic()
                    response = proc.generate(ids, budget, mode=mode)
                    if metrics is not None:
                        metrics["gpu_queue_ms"] += round((started - queued) * 1000)
                        metrics["gpu_inference_ms"] += response.get(
                            "inference_ms", round((time.monotonic() - started) * 1000)
                        )
                        if proc.info.get("shared"):
                            metrics["adapter_enabled"] = response["adapter_enabled"]
                            metrics["worker_id"] = proc.info["worker_id"]
                    return response
            except Busy:
                remaining = queue_end - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(remaining, GENERATION["retry_seconds"]))
    finally:
        lock.release()
