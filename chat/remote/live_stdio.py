"""SSH stdio multiplexer. Keep database replies out of MCP's input stream."""

import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path
from queue import Empty, Queue

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from settings import EXECUTION

PREFIX = b"!ktl-read "


def relay():
    parent, rpc = socket.socketpair()
    gpu = os.getenv("KTL_CHAT_EMBED_GPU", "")
    worker = subprocess.Popen(
        [sys.executable, "-B", "-u", str(Path(__file__).with_name("live_mcp.py"))],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT), os.getenv("PYTHONPATH")))),
            "KTL_DATA_FD": str(rpc.fileno()),
            "CUDA_VISIBLE_DEVICES": gpu,
            **({"MCP_EMBED_DEVICE": "auto"} if gpu and "MCP_EMBED_DEVICE" not in os.environ else {}),
        },
        pass_fds=(rpc.fileno(),),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    rpc.close()
    lock = threading.Lock()

    def forward(stream, prefix):
        for line in stream:
            with lock:
                sys.stdout.buffer.write(prefix + line)
                sys.stdout.buffer.flush()

    def read_client():
        try:
            for line in sys.stdin.buffer:
                if line.startswith(PREFIX):
                    parent.sendall(line[len(PREFIX) :])
                else:
                    worker.stdin.write(line)
                    worker.stdin.flush()
        finally:
            worker.stdin.close()
            if worker.poll() is None:
                worker.terminate()

    threading.Thread(target=read_client, daemon=True).start()
    threading.Thread(target=forward, args=(parent.makefile("rb"), PREFIX), daemon=True).start()
    forward(worker.stdout, b"")
    return worker.wait()


class Reader:
    def __init__(self):
        self.socket = socket.socket(fileno=int(os.environ["KTL_DATA_FD"]))
        self.stream = self.socket.makefile("rb")
        self.lock = threading.Lock()
        self.counter = 0
        self.pending = {}
        threading.Thread(target=self.receive, daemon=True).start()

    def receive(self):
        try:
            for line in self.stream:
                reply = json.loads(line)
                with self.lock:
                    target = self.pending.get(reply.get("id"))
                if target:
                    target.put(reply["data"])
        finally:
            with self.lock:
                for target in self.pending.values():
                    target.put({"error": "PC 자료 연결이 종료되었습니다."})

    def __call__(self, name, args):
        channel = Queue()
        with self.lock:
            self.counter += 1
            uid = self.counter
            request = {"name": name, "args": args, "id": uid}
            self.pending[uid] = channel
        try:
            with self.lock:
                self.socket.sendall(json.dumps(request).encode() + b"\n")
            result = channel.get(timeout=EXECUTION["read_timeout_seconds"])
            if result.get("error"):
                raise ValueError(result["error"])
            if result.get("read_only") is not True or result.get("origin") != "pc_sqlite":
                raise ValueError("이 챗봇은 PC에 보관한 테스트 자료만 허용합니다.")
            return result
        except Empty as exc:
            raise ValueError("로컬 조회 응답 시간이 초과됐습니다.") from exc
        finally:
            with self.lock:
                self.pending.pop(uid, None)


if __name__ == "__main__":
    sys.exit(relay())
