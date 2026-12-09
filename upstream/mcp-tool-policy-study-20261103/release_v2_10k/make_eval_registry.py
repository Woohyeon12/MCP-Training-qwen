"""Keep curated-500 and generated-1000 evaluations separate; quantify source overlap."""
import hashlib
import itertools
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CURATED=Path('/root/swh_works/mcp-diverse-test-500-20261105')
FIELDS={'stock_code':'company','applicate_number':'patent','cn':'paper','url_md5':'news'}

def lines(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def entities(rows):
    result={v:set() for v in FIELDS.values()}
    def walk(obj):
        if isinstance(obj,dict):
            for k,v in obj.items():
                if k in FIELDS and isinstance(v,str) and v:result[FIELDS[k]].add(v)
                walk(v)
        elif isinstance(obj,list):
            for v in obj:walk(v)
    for nodes in rows:
        for n in nodes:walk(n['output'])
    return result

def main():
    plans={s:lines(ROOT/'private'/f'{s}.plans.jsonl') for s in ('train','val','test')}
    source={s:entities([r['nodes'] for r in rs]) for s,rs in plans.items()}
    curated=lines(CURATED/'test_private.jsonl')
    source['curated500']=entities([r['initial_observations']+r['gold_calls'] for r in curated])
    overlap=[]
    for a,b in itertools.combinations(source,2):
        for kind in FIELDS.values():
            count=len(source[a][kind]&source[b][kind]);overlap.append({'first':a,'second':b,'kind':kind,'overlap_count':count})
            if 'train' in (a,b) or 'val' in (a,b):assert count==0,(a,b,kind,count)
    test_path=ROOT/'export_10k/inputs/test.jsonl'
    question_overlap=None
    if test_path.exists():
        generated={m['content'] for r in lines(test_path) for m in r['messages'] if m['role']=='user'}
        question_overlap=len(generated&{r['question'] for r in curated});assert len(generated)==1000
    m=json.loads((CURATED/'test_manifest.json').read_text())
    report={'schema':'ktl_separate_evaluations/v1','merge_test_sets':False,'report_scores_separately':True,
        'curated_flow_500':{'questions':500,'parent_groups':100,'path':str(CURATED),'public_sha256':m['public_sha256'],'tracks':{'end_to_end':300,'continuation':100,'behavior':100},'purpose':'Different entry points, conditional/history use, ambiguity and capability limits; authored questions, not live traffic.'},
        'generated_family_1000':{'questions':1000,'base_plan_groups':100,'path':str(ROOT/'export_10k/inputs/test.jsonl'),'purpose':'Held-out entities/documents in the original generator task families; source test plans retain their original split.'},
        'training':{'episodes':8000,'validation_episodes':1000,'curated500_added_to_training':False},
        'source_entity_counts':{s:{k:len(v) for k,v in e.items()} for s,e in source.items()},
        'source_overlaps':overlap,'exact_question_overlap_between_test_sets':question_overlap,
        'same_snapshot_caveat':'The two test sets reuse the same held-out source snapshot and may share test entities/documents. Separate question files do not make them independent source populations.',
        'uncertainty':'Bootstrap by parent/base plan group (100 groups in each set), not by 500/1000 independent rows.',
        'future_comparison_columns':['model','generated1000_policy_success','curated500_end_to_end_success','curated500_continuation_success','curated500_behavior_score','curated500_critical_error_rate','korean_compliance'],
        'model_evaluation_executed':False}
    (ROOT/'evaluation_registry.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('future_comparison_columns',)},ensure_ascii=False))

if __name__=='__main__':main()
