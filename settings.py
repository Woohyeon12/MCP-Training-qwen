"""Paths, validation and run records shared by MCP stages."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

HOME = Path(__file__).resolve().parent
CONFIG = HOME / "config"


def data_dir():
    return Path(os.getenv("MCP_DATA_DIR", HOME / "data")).expanduser().resolve()


def read(path):
    path = Path(path)
    if path != CONFIG:
        return json.loads(path.read_text(encoding="utf-8"))

    merged = {}
    for name in ("model", "training", "evaluation", "execution", "tools"):
        part = read(path / f"{name}.json")
        if not isinstance(part, dict) or merged.keys() & part.keys():
            raise ValueError(f"Invalid or duplicate settings in {name}.json")
        merged.update(part)
    return merged


EXECUTION = read(CONFIG / "execution.json")["execution"]
for key, value in EXECUTION.items():
    if type(value) is not int or value < 1:
        raise ValueError(f"Invalid execution limit: {key}")


def prompt(name):
    return (HOME / "prompts" / f"{name}.txt").read_text(encoding="utf8")


def write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            pending = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def checksum(path):
    dig = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            dig.update(chunk)
    return dig.hexdigest()


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()
