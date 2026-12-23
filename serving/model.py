"""OpenAI-compatible loopback client. A planner adapter and a writer can share one GPU."""

import json
import urllib.request

from settings import EXECUTION


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("Local model redirects are disabled")


def post(port, endpoint, payload):
    if type(port) is not int or not 0 < port < 65536:
        raise ValueError("Invalid local model port")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/{endpoint}",
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with client.open(request, timeout=EXECUTION["model_timeout_seconds"]) as result:
        return json.load(result)


def complete(messages, model, budget, port):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": budget,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    item = post(port, "chat/completions", payload)["choices"][0]
    text = item["message"].get("content")
    if item["finish_reason"] != "stop" or not isinstance(text, str) or not text.strip():
        raise ValueError("모델 응답이 비어 있거나 잘렸습니다.")
    return text.strip()
