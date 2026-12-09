"""Run the hash-pinned benchmark with the corrected decision parser and original prompts."""
import importlib.util
import sys
from pathlib import Path

from benchmark1500 import EVAL_SHA, ORIGINAL
from common import digest
from policy_decisions import VERSION, install


def main():
    script = ORIGINAL / "run_eval.py"
    if digest(script) != EVAL_SHA:
        raise ValueError("The historical evaluation runner changed")
    sys.path.insert(0,str(ORIGINAL))
    spec = importlib.util.spec_from_file_location("ktl_frozen_policy_runner",script)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    install(engine)
    save = engine.save
    def save_run_record(path, value):
        if path.name == "run_config.json":
            value = {**value,"decision_parser_version":VERSION,
                     "decision_parser_sha256":digest(Path(__file__).with_name("policy_decisions.py"))}
        save(path,value)
    engine.save = save_run_record
    engine.main()


if __name__ == "__main__":
    main()
