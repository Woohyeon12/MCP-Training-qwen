"""Independently replay every proposed query, check holdouts and nested balance."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import sys

N = Path(__file__).resolve().parent
W = N.parent
P = W / 'mcp-evidence-linked-qlora-1000-20261113'
sys.path.insert(0, str(P))
spec = importlib.util.spec_from_file_location('independent_source_replay', P / 'prepare_masked.py')
checker = importlib.util.module_from_spec(spec); spec.loader.exec_module(checker)
rows = lambda p: [json.loads(s) for s in p.read_text().split('\n') if s.strip()]
sources = rows(N / 'expansion/source/train.jsonl')
assert len(sources) == 3000
heldout = {key: set() for key in checker.IDS}
for row in rows(W / 'mcp-trajectory-qlora-20261110/evaluation/cases.private.jsonl'):
    checker.gather(row, heldout)
for row in rows(W / 'mcp-cot-compressed-1000-20261113/delivery/val.messages.jsonl'):
    checker.gather(row, heldout)


def signature(row):
    nodes = {n['id']: n for n in row['trace']['calls']}
    cache = {}
    def node(key):
        if key not in cache:
            n = nodes[key]
            cache[key] = checker.sha([checker.call_key(n), bool(n.get('optional_skip')), sorted(node(p) for p in n['depends_on'])])
        return cache[key]
    return checker.sha(sorted(node(key) for key in nodes))


old = rows(P / 'source/train.jsonl') + rows(W / 'mcp-cot-scale-20261116/expansion/source/train.jsonl')
old_signatures = {signature(r) for r in old}
seen = set(); checked_calls = 0; families = defaultdict(Counter); case_audits = []
for i, record in enumerate(sources):
    cid = record['input']['id']
    cohort = int(cid.split('-')[1]); assert cohort in [0, 1, 2]
    families[cohort]['source_' + str(record['input']['source_count'])] += 1
    families[cohort][record['input']['graph_family']] += 1
    fingerprint = signature(record)
    assert fingerprint not in old_signatures and fingerprint not in seen, (cid, 'duplicate graph')
    seen.add(fingerprint)
    known = {key: set() for key in checker.IDS}; checker.gather(record['trace']['calls'], known)
    assert not any(known[k] & heldout[k] for k in known), (cid, 'holdout identifiers')
    question = '\n'.join(m['content'] for m in record['input']['messages'] if m['role'] == 'user')
    nodes = {n['id']: n for n in record['trace']['calls']}
    for node in nodes.values():
        if node.get('optional_skip'):
            parent = nodes[node['absence_parent']]
            assert parent['output'].get('rows') == []
            continue
        assert checker.sha(node['output']) == node['output_sha256'], (cid, node['id'], 'stored output checksum')
        assert checker.actual_replay(node) == checker.sha(checker.clean(node['output'])), (cid, node['id'], 'actual replay mismatch')
        checked_calls += 1
        for dependency in node['depends_on']:
            assert dependency in nodes and nodes[dependency]['level'] < node['level']
        if node['name'] == 'search_papers':
            arguments = node['arguments']
            assert f"{arguments['year_from']}~2026년" in question
            assert f"피인용 {arguments['min_citations']} 이상" in question
    case_audits.append({'id': cid, 'passed': True, 'normalized_graph_sha256': fingerprint})
    if (i + 1) % 100 == 0:
        (N / 'expansion/INDEPENDENT_SOURCE_PROGRESS.json').write_text(json.dumps({'completed': i + 1, 'target': 3000, 'unique_replays': len(checker.REPLAY_CACHE)}))
for cohort, counts in families.items():
    assert set(counts.values()) == {250}, (cohort, counts)
report = {'passed': True, 'utc': datetime.now(timezone.utc).isoformat(), 'n': 3000,
          'actual_query_checks': checked_calls, 'unique_actual_replays': len(checker.REPLAY_CACHE),
          'new_graphs': len(seen), 'existing_2000_graph_overlap': 0, 'holdout_identifier_overlap': 0,
          'question_paper_conditions_match_actual_arguments': True,
          'cohorts': {str(k): dict(v) for k, v in families.items()},
          'source_sha256': hashlib.sha256((N / 'expansion/source/train.jsonl').read_bytes()).hexdigest(),
          'case_audits': case_audits}
(N / 'expansion/INDEPENDENT_SOURCE_AUDIT.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
print(json.dumps({k: v for k, v in report.items() if k != 'case_audits'}, ensure_ascii=False))
