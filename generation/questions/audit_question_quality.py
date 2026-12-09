"""Audit the entire question corpus and (when exported) every training action."""
import argparse
import collections
import hashlib
import json
import re
import statistics
import unicodedata
from pathlib import Path
from generate_questions import load_plans,requirements,check
from mcp_prompt_profiles import PROFILES,profile_for,_literal_inputs
from review_questions import SYSTEM as JUDGE_SYSTEM
ROOT=Path(__file__).resolve().parent

def digest(text):return hashlib.sha256(text.encode()).hexdigest()
def normalize(text):
    text=unicodedata.normalize('NFKC',text).translate(str.maketrans({'‐':'-','‑':'-','‒':'-','–':'-','—':'-','−':'-','“':'"','”':'"','‘':"'",'’':"'"}))
    return re.sub(r'[\s,，。.!?;:·•"\x27]+','',text).casefold()
def masked(q,record):
    out=q
    for value in sorted(_literal_inputs(record),key=len,reverse=True):
        if len(value)>=3:out=out.replace(value,'<값>')
    out=re.sub(r'\d+','<수>',out)
    return normalize(out)

def audit_actions(split):
    path=ROOT/'export_10k/actions'/f'{split}.jsonl'
    if not path.exists():return None
    counter=collections.Counter();episodes=0;decisions=0;start=terminal=0;prev=None;step=-1;weight=0
    def finish():
        if prev is not None:assert terminal==1 and start==1 and abs(weight-1)<1e-8,(prev,start,terminal,weight)
    with path.open() as file:
        for line in file:
            r=json.loads(line);eid=r['episode_id']
            if eid!=prev:
                finish();prev=eid;step=-1;start=terminal=0;weight=0;episodes+=1
            assert r['step_index']==step+1;step=r['step_index'];start+=step==0
            if r['terminal']:assert r['target_tool_calls']==[];terminal+=1
            assert r['loss_mask']['prompt']==-100 and r['loss_mask']['tool_results']==-100
            assert r['loss_mask']['final_answer']=='absent';weight+=r['episode_weight'];decisions+=1
            assert json.loads(r['completion'])=={'tool_calls':r['target_tool_calls']}
            counter.update(c['name'] for c in r['target_tool_calls'])
    finish()
    return {'episodes':episodes,'action_rows':decisions,'normal_stop_rows':episodes,'initial_and_stop_preserved':True,'all_prompt_tool_result_loss_masks_verified':True,'target_tool_calls':dict(counter)}

def audit_inputs(split,questions):
    path=ROOT/'export_10k/inputs'/f'{split}.jsonl'
    if not path.exists():return None
    n=0
    with path.open() as f:
        for line in f:
            row=json.loads(line);visible={k:row[k] for k in row['model_input_keys']}
            assert set(visible)=={'messages','tools'}
            users=[m['content'] for m in visible['messages'] if m['role']=='user']
            assert users==[questions[row['id']]['question']]
            assert not any(m['role'] in ('assistant','tool') for m in visible['messages'])
            assert all(k not in visible for k in ('source_count','profile_id','graph_family','reference_answer','required_items'))
            n+=1
    return {'episodes':n,'only_messages_and_tools_visible':True,'question_is_verbatim_single_user_request':True,'formal_requirements_not_appended':True,'gold_history_not_given_initially':True}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--final',action='store_true');args=ap.parse_args()
    plans=load_plans(ROOT/'private_10k',ROOT/'private');byid={r['id']:r for r in plans}
    qs=[]
    for p in (ROOT/'generation_10k/questions').glob('*.json'):
        try:qs.append(json.loads(p.read_text()))
        except json.JSONDecodeError:pass
    issues=[];groups=collections.defaultdict(list);masked_groups=collections.defaultdict(list);openers=collections.Counter();profiles=collections.Counter();splits=collections.Counter();quality=collections.defaultdict(list);reviewed=valid_reviewed=0
    raw_cache={};authorship_verified=0;actual_models=collections.Counter()
    per_profile=collections.defaultdict(lambda:collections.defaultdict(list));scores_low=[];samples={}
    judge_hash=digest(JUDGE_SYSTEM)
    for q in qs:
        r=byid[q['id']];errs=check(r,q,20261105)
        if q['requirements']!=requirements(r):errs.append('stale_requirements')
        combo=profile_for(r);profiles[q['profile_id']]+=1;splits[q['split']]+=1
        if q['profile_id']!=combo['profile_id']:errs.append('profile_assignment_mismatch')
        if args.final:
            raw_path=ROOT/q['raw_receipt']
            try:
                if str(raw_path) not in raw_cache:
                    raw=json.loads(raw_path.read_text());choice=raw['response']['choices'][0];assert choice['finish_reason']=='stop'
                    raw_cache[str(raw_path)]={'items':{i['id']:i['question'] for i in json.loads(choice['message']['content'])['items']},'model':raw['response'].get('model',raw['request']['model']),'requested_ids':raw['ids']}
                entry=raw_cache[str(raw_path)];assert q['id'] in entry['requested_ids'] and entry['items'][q['id']]==q['question']
                authorship_verified+=1;actual_models[entry['model']]+=1
            except (FileNotFoundError,KeyError,AssertionError,TypeError,json.JSONDecodeError):errs.append('oss_raw_authorship_mismatch')
        groups[normalize(q['question'])].append(q['id']);mq=masked(q['question'],r);masked_groups[mq].append(q['id']);openers[mq[:45]]+=1
        # Names/titles copied verbatim from inputs are not language drift.
        outside=q['question']
        for value in sorted(_literal_inputs(r),key=len,reverse=True):
            if len(value)>=2:outside=outside.replace(value,'')
        if len(re.findall(r'[\u4e00-\u9fff]',outside))>=4:errs.append('chinese_text_outside_source_literals')
        if len(re.findall(r'[가-힣]',outside))<15:errs.append('insufficient_korean_request_text')
        if errs:issues.append({'id':q['id'],'issues':errs})
        rp=ROOT/'generation_10k/semantic_reviews'/f'{q["id"]}.json'
        if rp.exists():
            review=json.loads(rp.read_text())
            fresh=review.get('question_sha256')==digest(q['question']) and review.get('reviewer_prompt_sha256')==judge_hash and review.get('requirements_sha256')==digest(json.dumps(q['requirements'],ensure_ascii=False,sort_keys=True))
            if fresh:
                reviewed+=1;valid_reviewed+=review.get('valid') is True
                if review.get('valid') is True and review.get('issues'):
                    issues.append({'id':q['id'],'issues':['review_valid_with_unresolved_issues']})
                for key,value in review.get('quality_scores',{}).items():quality[key].append(value);per_profile[q['profile_id']][key].append(value)
            elif args.final:issues.append({'id':q['id'],'issues':['stale_or_missing_quality_review']})
        elif args.final:issues.append({'id':q['id'],'issues':['missing_semantic_review']})
        samples.setdefault(q['profile_id'],[])
        if len(samples[q['profile_id']])<3:samples[q['profile_id']].append({'id':q['id'],'question':q['question']})
    dup=[ids for ids in groups.values() if len(ids)>1]
    lengths=sorted(len(q['question']) for q in qs)
    score_summary={k:{'n':len(v),'mean':statistics.mean(v),'min':min(v),'fraction_at_least_4':sum(x>=4 for x in v)/len(v)} for k,v in quality.items() if v}
    report={'final':args.final,'expected':10000,'question_files':len(qs),'mechanical_issue_cases':len(issues),'issues':issues,
        'normalized_duplicate_groups':dup,'normalized_unique_questions':len(groups),'profile_counts':dict(profiles),'split_counts':dict(splits),
        'question_chars':{'min':min(lengths,default=0),'median':lengths[len(lengths)//2] if lengths else 0,'max':max(lengths,default=0)},
        'fresh_semantic_quality_reviews':reviewed,'valid_fresh_semantic_reviews':valid_reviewed,'quality_scores_1_to_5':score_summary,
        'verbatim_oss_question_authorship_verified':authorship_verified,'actual_response_models':dict(actual_models),
        'quality_scores_by_profile':{p:{k:statistics.mean(v) for k,v in d.items() if v} for p,d in per_profile.items()},
        'masked_template_groups_repeated':[{'count':len(ids),'sample_ids':ids[:5]} for ids in sorted(masked_groups.values(),key=len,reverse=True) if len(ids)>1][:30],
        'top_masked_openings':[{'opening':k,'count':v} for k,v in openers.most_common(15)],
        'diversity_caveat':'Template/wording diversity over 1,200 fixed source plans; masked repetition is diagnostic, not proof that task variants are invalid.',
        'reviewer_caveat':'Question generator and semantic-quality reviewer both use GPT-OSS-120B; this is model-assisted consistency review, not independent expert certification.',
        'token_policy':'No tokenizer measurements, no token-based sample exclusion, no new source-text clipping.',
        'actions':{s:audit_actions(s) for s in ('train','val','test')},
        'model_inputs':{s:audit_inputs(s,{q['id']:q for q in qs}) for s in ('train','val','test')},
        'manual_samples_by_profile':samples,'training_executed':False}
    report['passed']=len(qs)==10000 and not issues and not dup and reviewed==10000 and valid_reviewed==10000 and set(profiles.values())=={1000} and dict(splits)=={'train':8000,'val':1000,'test':1000}
    cp=ROOT/'reviewer_calibration/report.json'
    if cp.exists():
        cal=json.loads(cp.read_text());report['reviewer_calibration']={k:cal.get(k) for k in ('positive_cases','explicit_negative_cases','real_population_scope_negative_cases','llm_only_correct','correct','total','all_correct','gate','reviewer_prompt_sha256')}
        if args.final:assert cal['reviewer_prompt_sha256']==judge_hash and cal['all_correct'],'reviewer calibration missing, stale or failed'
    if args.final:
        edge_path=ROOT/'quality_rule_edge_checks.json'
        edge=json.loads(edge_path.read_text());assert edge['all_passed']
        report['source_title_live_claim_edge_checks']={'cases':edge['cases'],'all_passed':True}
        assert authorship_verified==10000
        assert all(report['actions'][s] and report['actions'][s]['episodes']==n for s,n in [('train',8000),('val',1000),('test',1000)])
    out=ROOT/('final_question_quality_audit.json' if args.final else 'partial_question_quality_audit.json')
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('issues','manual_samples_by_profile','top_masked_openings','masked_template_groups_repeated')},ensure_ascii=False))
    if args.final:assert report['passed'],'final_question_quality_audit_failed'

if __name__=='__main__':main()
