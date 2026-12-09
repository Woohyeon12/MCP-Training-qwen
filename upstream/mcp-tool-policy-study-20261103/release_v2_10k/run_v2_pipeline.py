"""Resumable balanced 10k generation, consistency review, repair, and export."""
import collections
import datetime as dt
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parent
PYTHON=Path('/root/swh_works/.venv/bin/python')
EXPECTED=10000
GEN=ROOT/'generation_10k'
PROGRESS=ROOT/'pipeline_progress.json'

def update(stage,**extra):
    value={'stage':stage,'expected':EXPECTED,'updated_at':dt.datetime.now(dt.timezone.utc).isoformat(),**extra}
    temp=PROGRESS.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(PROGRESS)
    print(json.dumps(value,ensure_ascii=False),flush=True)

def run(script,*args):
    subprocess.run([str(PYTHON),str(ROOT/script),*args],cwd=ROOT,check=True)

def question_ids():
    from generate_questions import load_plans,requirements,check,normalized_question
    if not hasattr(question_ids,'plans'):question_ids.plans={r['id']:r for r in load_plans(ROOT/'private_10k',ROOT/'private')}
    result=set()
    seen=set()
    for path in (GEN/'questions').glob('*.json'):
        try:
            q=json.loads(path.read_text());r=question_ids.plans[q['id']];key=normalized_question(q['question'])
            if key not in seen and q['requirements']==requirements(r) and not check(r,q,20261105):result.add(q['id']);seen.add(key)
        except (json.JSONDecodeError,KeyError):pass
    return result

def main():
    # A supervisor may be replaced without cancelling its in-flight producer.
    while True:
        active=[]
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():continue
            try:
                argv=[s.decode() for s in (proc/'cmdline').read_bytes().split(b'\0') if s]
                if (proc/'cwd').resolve()==ROOT and len(argv)>1 and Path(argv[1]).name=='generate_questions.py' and (proc/'stat').read_text().split()[2]!='Z':active.append(int(proc.name))
            except (FileNotFoundError,PermissionError,ProcessLookupError):pass
        if not active:break
        update('adopting_active_generation',producer_pids=active)
        time.sleep(15)
    expected=set()
    for split in ('train','val','test'):
        expected.update(json.loads(l)['id'] for l in (ROOT/'private_10k'/f'{split}.plans.jsonl').read_text().splitlines() if l.strip())
    assert len(expected)==EXPECTED
    common=('--concurrency','96','--batch-size','3','--max-tokens','2200','--port','8000')
    review_args=('--concurrency','192','--batch-size','3','--port','8000')
    for review_round in range(1,9):
        for attempt in range(1,9):
            before=len(expected & question_ids());update('generation',round=review_round,pass_number=attempt,existing=before,remaining=EXPECTED-before)
            run('generate_questions.py',*common,*(['--regenerate-invalid'] if review_round>1 else []))
            have=expected & question_ids();update('generation_pass_complete',round=review_round,pass_number=attempt,completed=len(have),remaining=EXPECTED-len(have))
            if len(have)==EXPECTED:break
            if attempt==8:raise RuntimeError(f'generation_incomplete:{len(have)}/{EXPECTED}')
        update('semantic_review',round=review_round,questions=EXPECTED)
        run('review_questions.py',*review_args)
        report=json.loads((GEN/'semantic_review_report.json').read_text());invalid=len(report['invalid']);failed=len(report['failed_ids'])
        update('semantic_review_complete',round=review_round,reviewed=report['reviewed_total'],valid=report['valid'],invalid=invalid,failed=failed)
        if report['reviewed_total']==EXPECTED and not invalid and not failed:break
        if review_round==8:raise RuntimeError(f'review_incomplete:invalid={invalid},failed={failed}')
    update('export',questions=EXPECTED)
    run('export_dataset.py')
    audit=json.loads((ROOT/'export_10k/report/dataset_audit.json').read_text());assert audit['passed'] and audit['unique_full_questions']==EXPECTED
    actual=collections.Counter()
    for path in (GEN/'questions').glob('*.json'):actual[json.loads(path.read_text())['profile_id']]+=1
    assert len(actual)==10 and set(actual.values())=={1000},actual
    update('complete',exported=True,questions=EXPECTED,profiles=dict(actual),training_executed=False)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        update('failed',error_type=type(exc).__name__,error=str(exc))
        raise
