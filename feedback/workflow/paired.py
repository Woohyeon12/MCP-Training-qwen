"""동결된 동일 문항에서만 개선·회귀를 비교한다. GPU나 scipy 없이 재채점할 수 있다."""
import gzip
import json
import math
import re
from functools import lru_cache

from shared import RUN, digest, read
from common import round_dir, trial_dir
from benchmark1500 import CASE_SHA, EVAL_SHA, GROUPS, LEGACY_PROTOCOL, PROTOCOL, cases, group

GATE = {"minimum_net_of_1500": 15, "minimum_practical_net": 0,
        "max_additional_early": 0, "max_additional_post_complete_cases": 0}


def excess(case, row):
    """최종 근거를 이미 갖춘 다음 턴에서 시도한 호출 수. 같은 병렬 배치는 앞선 근거로 보지 않는다."""
    required = {g["id"] for g in case["gold_calls"]}
    audit = row["equivalence_audit"]
    if required != {e["gold_id"] for e in audit}:
        return 0
    initial = {c["id"]: -1 for c in case.get("initial_observations", [])}
    at = dict(initial)
    for c in row["actual_calls"]:
        at[c["id"]] = int(re.fullmatch(r"policy_(\d+)_\d+", c["id"])[1])
    complete = max((at[e["actual_id"]] for e in audit), default=-1)
    return sum(len(d.get("parsed_calls") or []) for d in row["decisions"] if d["round"] > complete)


def episode_path(m):
    return trial_dir(round_dir(m["round"]), m["slot"]) / "policy1500"


def verified_rows(m, panel, prompts):
    folder = episode_path(m)
    proof, binding = read(folder/"summary.json"), read(folder/"binding.json")
    archive = folder/"episodes.jsonl.gz"
    if (proof["adapter_sha256"] != m["adapter_sha256"] or binding["adapter_sha256"] != m["adapter_sha256"]
            or binding["cases_sha256"] != CASE_SHA or binding["evaluator_sha256"] != EVAL_SHA
            or digest(archive) != proof["predictions_sha256"]):
        raise ValueError("Panel, evaluator or prediction archive identity changed")
    seen = set()
    normalize=(m.get("metric_protocol")==PROTOCOL and proof["summary"]["metric_protocol"]==LEGACY_PROTOCOL)
    if normalize:
        from policy_decisions import regrade
        from score_replay import inputs
        _,_,parser,grade=inputs()
    with gzip.open(archive, "rt", encoding="utf8") as stream:
        for row in map(json.loads, stream):
            k = row["id"]
            if (k in seen or k not in panel or row["model"] != binding["model"] or
                    row["decisions"][0]["prompt_sha256"] != prompts[k]):
                raise ValueError("Unmatched case, model or initial prompt")
            seen.add(k)
            if normalize:row,_=regrade(panel[k],row,parser,grade)
            yield k, row
    if seen != set(panel) or len(seen) != 1500:
        raise ValueError("Incomplete 1500-item comparison")


@lru_cache(maxsize=12)
def compact(round_no, slot, sha):
    panel = {r["id"]:r for r in cases()}
    prompts = read(RUN/"provenance/policy1500/initial-prompt-sha.json")
    m = read(trial_dir(round_dir(round_no),slot)/"metrics.json")
    if m["adapter_sha256"] != sha:
        raise ValueError("Unbound score")
    rows = {k:(group(panel[k]), r["policy_success"], r["premature_finish"], excess(panel[k],r))
            for k,r in verified_rows(m,panel,prompts)}
    if (sum(v[1] for v in rows.values()),sum(v[2] for v in rows.values())) != (m["correct"],m["premature"]):
        raise ValueError("Per-case scores differ from official metrics")
    return rows


def binom_cdf(k, n, p):
    if k < 0 or p == 1 and k < n: return 0.
    if k >= n or p == 0: return 1.
    log_n = math.lgamma(n+1)
    return min(1.,sum(math.exp(log_n-math.lgamma(i+1)-math.lgamma(n-i+1)+i*math.log(p)+(n-i)*math.log1p(-p))
                      for i in range(k+1)))


def inverse_cdf(k, n, target):
    lo, hi = 0., 1.
    for _ in range(52):
        mid = (lo+hi)/2
        if binom_cdf(k,n,mid) > target: lo = mid
        else: hi = mid
    return (lo+hi)/2


def odds(p):
    return p/(1-p) if p < 1 else None


def table(before, after, keys):
    keys = list(keys)
    if not keys: raise ValueError("Empty comparison")
    b = sum(not before[k][1] and after[k][1] for k in keys)
    c = sum(before[k][1] and not after[k][1] for k in keys)
    rr = sum(before[k][1] and after[k][1] for k in keys)
    n, d = len(keys), b+c
    lo = inverse_cdf(b-1,d,.975) if b else 0.
    hi = inverse_cdf(b,d,.025) if c else 1.
    def changes(i, binary):
        old = sum((v>0 if binary else v) for v in (before[k][i] for k in keys))
        new = sum((v>0 if binary else v) for v in (after[k][i] for k in keys))
        return [old,new]
    return dict(n=n,both_correct=rr,both_wrong=n-d-rr,fixed=b,regressed=c,net=b-c,
                delta_pp=100*(b-c)/n,matched_odds=b/c if c else None,
                odds_state="finite" if c else "infinite" if b else "undefined",
                odds_ci95=[odds(lo),odds(hi)] if d else None,
                exact_mcnemar_p=min(1.,2*binom_cdf(min(b,c),d,.5)) if d else 1.,
                early=changes(2,True),post_complete_cases=changes(3,True),post_complete_calls=changes(3,False))


def compare(old, new):
    if old.get("metric_protocol") != new.get("metric_protocol"):
        raise ValueError("Compare both candidates under the same scoring protocol")
    left, right = [compact(m["round"],m["slot"],m["adapter_sha256"]) for m in (old,new)]
    if left.keys()!=right.keys() or any(left[k][0]!=right[k][0] for k in left):
        raise ValueError("Candidates have different case assignments")
    groups = {g:table(left,right,[k for k in left if left[k][0]==g]) for g in GROUPS}
    if any(groups[g]["n"]!=n for g,n in GROUPS.items()): raise ValueError("Wrong stratum denominator")
    groups["practical500"] = table(left,right,[k for k in left if left[k][0]!="generated"])
    groups["all1500"] = table(left,right,left)
    return groups


def qualifies(groups):
    all_ = groups["all1500"]
    return (all_["net"] >= GATE["minimum_net_of_1500"]
            and groups["practical500"]["net"] >= GATE["minimum_practical_net"]
            and all_["early"][1]-all_["early"][0] <= GATE["max_additional_early"]
            and all_["post_complete_cases"][1]-all_["post_complete_cases"][0] <= GATE["max_additional_post_complete_cases"])


def holm(values):
    """동일 대조군과 비교한 세 설명 조건의 보정 p값. 승격의 실무 기준과 별도로 보고한다."""
    ordered = sorted(values,key=values.get)
    out = {}; previous = 0.
    for i,key in enumerate(ordered):
        previous = max(previous, min(1.,(len(ordered)-i)*values[key]))
        out[key] = previous
    return out

