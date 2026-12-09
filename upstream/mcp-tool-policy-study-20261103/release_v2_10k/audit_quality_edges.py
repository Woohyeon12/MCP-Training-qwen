"""Check that source-title exemptions cannot excuse a new live-data demand."""
import json
from pathlib import Path
from generate_questions import check, load_plans

ROOT = Path(__file__).resolve().parent


def main():
    plans = load_plans(ROOT / 'private_10k', ROOT / 'private')
    checks = []
    for row in plans:
        literals = [n['arguments_spec'].get('query') for n in row['nodes']]
        if not any(isinstance(v, str) and '실시간' in v for v in literals):
            continue
        q = json.loads((ROOT / 'generation_10k/questions' / (row['id'] + '.json')).read_text())
        normal = check(row, q, 20261105)
        mutation = check(row, {'question': q['question'] + ' 실시간 자료도 조회해 주세요.'}, 20261105)
        checks.append({'id': row['id'], 'supplied_title_not_a_live_request':
                       'unsupported_or_live_claim' not in normal,
                       'new_live_request_rejected': 'unsupported_or_live_claim' in mutation})
    assert checks
    result = {'cases': len(checks), 'all_passed': all(
        c['supplied_title_not_a_live_request'] and c['new_live_request_rejected'] for c in checks),
        'question_text_modified': False, 'checks': checks,
        'scope': 'Narrow regression controls for exact source-title masking, not a population error estimate.'}
    (ROOT / 'quality_rule_edge_checks.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'checks'}))
    assert result['all_passed']


if __name__ == '__main__':
    main()
