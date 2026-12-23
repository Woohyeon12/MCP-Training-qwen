"""Sample complete turn-by-turn interactions from the active policy."""

import warnings

from settings import fingerprint
from training.reward import grade


def response(draw):
    return [e["raw"] for e in draw["events"]], all(e["finished"] for e in draw["events"])


def score_draw(draw, case, cfg):
    raw, end = response(draw)
    score = grade(case, raw, end, cfg["reward"])
    draw["result"].update(score)
    if "turn_rewards" in score:
        for event, value in zip(draw["events"], score["turn_rewards"], strict=True):
            event["reward"] = value
    return draw


def cut_at_eos(ids, ends):
    for i, token in enumerate(ids, 1):
        if token in ends:
            return ids[:i], True
    return ids, False


class TrajectoryActor:
    """Sample independent continuations. Each receives only its own observations."""

    batch_enabled = True

    def __init__(self, model, tok, options):
        self.model, self.tok = model, tok
        self.options = options
        eos = model.generation_config.eos_token_id or tok.eos_token_id
        self.ends = {eos} if isinstance(eos, int) else set(eos)

    def siblings(self, case, seeds):
        import torch

        if self.batch_enabled and len(seeds) > 1:
            try:
                return self._batch(case, seeds)
            except (
                RuntimeError,
                ValueError,
                TypeError,
                AssertionError,
                IndexError,
                NotImplementedError,
            ) as exc:
                # Some releases of the fused recurrent kernel only support a single sequence.
                warnings.warn(f"Using single-prompt rolls after batch error: {str(exc)[:250]}")
                self.batch_enabled = False
            torch.cuda.empty_cache()
        return [self.run(case, None, seed) for seed in seeds]

    def _generate(self, uid, prefixes, seeds):
        import torch

        cfg = self.options
        width = max(map(len, prefixes))
        budget = min(cfg["plan_tokens"], cfg["context_tokens"] - width)
        if budget < 32:
            raise ValueError("Question exceeds the rollout context")
        sample = seeds is not None
        if sample:
            torch.manual_seed(int(fingerprint(seeds)[:12], 16))
        inputs = torch.full(
            (len(prefixes), width), self.tok.pad_token_id, device="cuda", dtype=torch.long
        )
        mask = torch.zeros_like(inputs)
        for i, p in enumerate(prefixes):
            inputs[i, -len(p) :] = torch.tensor(p, device="cuda")
            mask[i, -len(p) :] = 1
        learn = sample and not cfg.get("probe_only")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            batch = self.model.generate(
                input_ids=inputs,
                attention_mask=mask,
                use_cache=True,
                do_sample=sample,
                max_new_tokens=budget,
                temperature=cfg["temperature"] if sample else None,
                top_k=0 if sample else None,
                top_p=cfg.get("sampling_top_p", 1.0) if sample else None,
                repetition_penalty=1.0,
                pad_token_id=self.tok.pad_token_id,
                eos_token_id=sorted(self.ends),
                return_dict_in_generate=True,
                output_scores=learn,
            )
            outputs = batch.sequences[:, width:]
            if len(outputs) != len(prefixes) or not outputs.shape[1]:
                raise ValueError("Empty or partial batch")
            if learn:
                # The behavior policy must be the distribution after temperature warping.
                def selected(scores, token):
                    logits = scores.float()
                    return logits.gather(1, token[:, None]).squeeze(1) - logits.logsumexp(-1)

                logps = torch.stack(
                    [selected(scores, y) for scores, y in zip(batch.scores, outputs.T, strict=True)], 1
                )
                logps = logps.tolist()
            result = []
            for i, tokens in enumerate(outputs.tolist()):
                action, finished = cut_at_eos(tokens, self.ends)
                raw = self.tok.decode(action, skip_special_tokens=True)
                turns = []
                if learn:
                    import math

                    behavior = logps[i][: len(action)]
                    if not all(math.isfinite(x) for x in behavior):
                        raise ValueError("Nonfinite log probability")
                    turns.append({"prompt": prefixes[i], "action": action, "behavior": behavior})
                result.append(
                    {
                        "id": uid,
                        "result": {},
                        "events": [{"raw": raw, "finished": finished}],
                        "turns": turns,
                    }
                )
            return result

    def run(self, case, catalog=None, seed=None):
        return self._batch(case, None if seed is None else [seed])[0]

    def _batch(self, case, seeds):
        from core.schema import MAX_STEPS
        from core.trajectory import Session
        from core.validator import Fault

        count = 1 if seeds is None else len(seeds)
        sessions = [Session(case) for _ in range(count)]
        draws = [
            {"id": case["id"], "protocol": "trajectory", "result": {}, "events": [], "turns": []}
            for _ in sessions
        ]
        active = list(range(count))
        for turn in range(MAX_STEPS + 1):
            prefixes = []
            ready = []
            for i in active:
                text = self.tok.apply_chat_template(
                    sessions[i].history,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                ids = self.tok(text, add_special_tokens=False)["input_ids"]
                if self.options["context_tokens"] - len(ids) < 32:
                    if draws[i]["events"]:
                        draws[i]["events"][-1]["finished"] = False
                    continue
                prefixes.append(ids)
                ready.append(i)
            if not ready:
                break
            turn_seeds = None if seeds is None else [[seeds[i], turn] for i in ready]
            batch = self._generate(case["id"], prefixes, turn_seeds)
            active = []
            for i, part in zip(ready, batch, strict=True):
                event = part["events"][0]
                draws[i]["events"].append(event)
                draws[i]["turns"].extend(part["turns"])
                try:
                    sessions[i].issue(event["raw"], event["finished"])
                except Fault:
                    continue
                if not sessions[i].closed:
                    active.append(i)
        return draws
