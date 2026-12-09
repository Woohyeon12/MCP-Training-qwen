"""Access private teacher wording without embedding training text in the public code."""
import json
import os
from functools import lru_cache
from pathlib import Path


def loader(filename, relative):
    script = Path(filename).resolve()

    @lru_cache(maxsize=1)
    def read():
        sidecar = script.with_name(script.name + ".wording.json")
        if sidecar.is_file():
            return json.loads(sidecar.read_bytes())
        setting = os.environ.get("MCP_PRIVATE_DATA")
        if not setting:
            raise FileNotFoundError("Restore the private release or set MCP_PRIVATE_DATA to its checkout.")
        root = Path(setting)
        current = root / relative
        if current.is_file():
            return json.loads(current.read_bytes())
        # Releases before the directory cleanup stored the sidecar beside its original script.
        public = Path(__file__).resolve().parents[1]
        aliases = json.loads((public / "tools/runtime.json").read_bytes())["sources"]
        for native in aliases[script.relative_to(public).as_posix()]:
            fallback = root / (native + ".wording.json")
            if fallback.is_file():
                return json.loads(fallback.read_bytes())
        raise FileNotFoundError(f"Missing private wording: {relative}")

    return read
