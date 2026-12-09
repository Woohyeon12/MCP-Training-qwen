"""Assess the actual hybrid gate, retaining the LLM's raw misses transparently."""
import json
from pathlib import Path
from generate_questions import load_plans,check
ROOT=Path(__file__).resolve().parent

def main():
    path=ROOT/'reviewer_calibration/report.json';report=json.loads(path.read_text())
    plans={r['id']:r for r in load_plans(ROOT/'private_10k',ROOT/'private')};raw_correct=0
    floors={'naturalness':3,'instruction_clarity':4,'binding_clarity':4,'profile_fit':3}
    for case in report['results']:
        v=case['review'];llm_valid=v['valid'] and all(v['quality_scores'][k]>=n for k,n in floors.items())
        raw_correct+=llm_valid==case['expected_valid']
        issues=check(plans[case['source_id']],case['item'],20261105)
        case['mechanical_issues']=issues;case['llm_effective_valid']=llm_valid
        case['effective_valid']=llm_valid and not issues;case['correct']=case['effective_valid']==case['expected_valid']
    report['llm_only_correct']=raw_correct;report['correct']=sum(c['correct'] for c in report['results']);report['all_correct']=all(c['correct'] for c in report['results'])
    report['gate']='deterministic question checks AND semantic/quality LLM review'
    report['scope']='16 source-grounded calibration cases, not a corpus error-rate estimate. LLM-only misses are retained.'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False));assert report['all_correct']

if __name__=='__main__':main()
