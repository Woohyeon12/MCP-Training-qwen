"""Read sanitized briefs and ask GPT-OSS for new questions and plans on a loopback endpoint."""

import json
import time
from hashlib import sha256

from serving.model import post

PREFIX = '{"q":"'


def digest(value):
    return sha256(value.encode("utf-8")).hexdigest()


def generate(job, options):
    # Feed only type-level slots, error classes and tool contracts. No evaluated prompts or source records.
    prompt = (
        "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
        "Reasoning: low\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message."
        "<|end|><|start|>developer<|message|>"
        + job["instructions"]
        + "<|end|><|start|>user<|message|>"
        + job["brief"]
        + "<|end|><|start|>assistant<|channel|>final<|message|>"
        + PREFIX
    )
    if "<|" in job["instructions"] + job["brief"]:
        raise ValueError("Unexpected control token in brief")
    payload = {
        "model": job["model"],
        "prompt": prompt,
        "max_tokens": options["max_tokens"],
        "temperature": options["temperature"],
        "top_p": options["top_p"],
        "seed": job["seed"],
        "add_special_tokens": False,
        "stop": ["<|return|>", "<|end|>", "\n\n"],
    }
    attempts = options["request_attempts"]
    if type(attempts) is not int or attempts < 1:
        raise ValueError("Invalid generation.request_attempts")
    for attempt in range(attempts):
        try:
            result = post(options["port"], "completions", payload)
            break
        except OSError:
            if attempt + 1 == attempts:
                raise
            time.sleep(options["backoff_seconds"] * (attempt + 1))
    choice = result["choices"][0]
    text = PREFIX + choice["text"].strip()
    event = {
        "id": job["id"],
        "model": job["model"],
        "prompt_sha256": digest(prompt),
        "request": result["id"],
        "seed": job["seed"],
        "tokens": result["usage"]["completion_tokens"],
        "status": choice["finish_reason"],
        "raw_sha256": digest(text),
    }
    if event["status"] == "stop":
        try:
            draft = json.loads(text)
            if type(draft) is dict and type(draft.get("q")) is str:
                event["draft"] = draft
        except ValueError:
            event["status"] = "invalid_json"
    return event
