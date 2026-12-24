"""Script model replies while exercising the production planner and its retry prompt."""

import json

from serving.planner import propose


def plan(question, proposal, *, rejected=None, previous=None):
    """Use the chat planner with scripted model replies, including a single retry."""
    timing = {"router_calls": 0}

    def generate(prompt, budget):
        if "plan_retry" in timing:
            retry = prompt[-1]["content"]
            if question not in retry or timing["plan_retry"] not in retry:
                raise AssertionError("The retry must include the request and the validation error")
        elif rejected is not None:
            return json.dumps(rejected, ensure_ascii=False)
        return json.dumps(proposal, ensure_ascii=False)

    steps, _, _ = propose(question, {}, previous, "", generate, timing)
    if ("plan_retry" in timing) != (rejected is not None):
        raise AssertionError(f"Unexpected retry behavior for {question}")
    return steps
