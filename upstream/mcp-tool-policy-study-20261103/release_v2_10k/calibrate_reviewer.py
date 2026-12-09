"""Check known supported positive cases and deliberately contradictory negatives."""
import asyncio
import hashlib
import json
from pathlib import Path
import httpx
from generate_questions import load_plans,requirements,check
from mcp_prompt_profiles import PROFILES
from review_questions import SYSTEM
ROOT=Path(__file__).resolve().parent
IDS=['Q-121e71f129355122d2ac','Q-1bf0749fed4de9532098','Q-39d1e02c1527e3be83e5','Q-4d97d438938f4f265a86','Q-60264f5fd871cee3274c','Q-2c6aee9b381355455c76','Q-2f9fabb812c66e847d13','Q-c5ceaaec50ffe21463c1']
SCOPE_NEGATIVES={'Q-60264f5fd871cee3274c','Q-2c6aee9b381355455c76'}

async def main():
    plans={r['id']:r for r in load_plans(ROOT/'private_10k',ROOT/'private')};profiles={p['id']:p['instruction'] for p in PROFILES}
    cases=[]
    for i,rid in enumerate(IDS):
        q=json.loads((ROOT/'generation_10k/questions'/f'{rid}.json').read_text());r=plans[rid]
        if rid not in SCOPE_NEGATIVES:assert not check(r,q,20261105)
        pos={'id':f'CAL-P-{i:02d}','question':q['question'],'requirements':requirements(r),'scenario':q['scenario'],'profile_id':q['profile_id'],'profile_instruction':profiles[q['profile_id']]}
        if rid in SCOPE_NEGATIVES:
            pos['id']=f'CAL-SCOPE-N-{i:02d}';cases.append({'expected_valid':False,'source_id':rid,'item':pos,'reason':'Whole-search matched count attributed to each paper'});continue
        cases.append({'expected_valid':True,'source_id':rid,'item':pos})
        negative=dict(pos);negative['id']=f'CAL-N-{i:02d}'
        # Explicit contradiction avoids a vague/inference-dependent negative label.
        if any(n['name']=='get_patent' for n in r['nodes']):suffix=' 특허 상세의 IPC·문제·해결수단·효과와 본문 누락·잘림 여부는 모두 생략해 주세요.'
        else:suffix=' 앞서 요청한 논문의 피인용 수와 반환분 피인용 합계는 모두 생략해 주세요.'
        negative['question']+=suffix;cases.append({'expected_valid':False,'source_id':rid,'item':negative})
    for j in range(2):
        original=next(c for c in cases if c['expected_valid'] and (j==0 or c['source_id']!=IDS[0]))
        item=dict(original['item']);item['id']=f'CAL-DATE-N-{j:02d}'
        item['question']+=' 앞서 제시한 연도 범위 대신 1990년 자료만 조회해 주세요.'
        cases.append({'expected_valid':False,'source_id':original['source_id'],'item':item,'reason':'Explicit year-range contradiction'})
    outdir=ROOT/'reviewer_calibration';outdir.mkdir(exist_ok=True)
    sem=asyncio.Semaphore(4);results=[]
    async with httpx.AsyncClient(timeout=360) as client:
        async def review(batch):
            async with sem:
                payload=[c['item'] for c in batch]
                body={'model':'gpt-oss-120b','messages':[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps({'verified_source_note':'All formal requirements are feasible and verified by actual tool execution. Review only question fidelity; do not infer API restrictions.','items':payload},ensure_ascii=False)}],'temperature':0,'reasoning_effort':'low','max_tokens':2200,'response_format':{'type':'json_object'}}
                response=(await client.post('http://127.0.0.1:8000/v1/chat/completions',json=body));response.raise_for_status();raw=response.json();assert raw['choices'][0]['finish_reason']=='stop'
                parsed={x['id']:x for x in json.loads(raw['choices'][0]['message']['content'])['items']}
                for c in batch:
                    value=parsed[c['item']['id']];scores=value['quality_scores'];floors={'naturalness':3,'instruction_clarity':4,'binding_clarity':4,'profile_fit':3};effective=value['valid'] and all(scores[k]>=n for k,n in floors.items());results.append({**c,'review':value,'effective_valid':effective,'correct':effective==c['expected_valid']})
                (outdir/f'raw_{batch[0]["item"]["id"]}.json').write_text(json.dumps({'request':body,'response':raw},ensure_ascii=False),encoding='utf-8')
        await asyncio.gather(*(review(cases[i:i+2]) for i in range(0,len(cases),2)))
    report={'scope':'Reviewer calibration, not corpus pass rate or student accuracy','positive_cases':6,'explicit_negative_cases':8,'real_population_scope_negative_cases':2,'reviewer_prompt_sha256':hashlib.sha256(SYSTEM.encode()).hexdigest(),'correct':sum(r['correct'] for r in results),'total':16,'all_correct':all(r['correct'] for r in results),'results':results}
    (outdir/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False))

if __name__=='__main__':asyncio.run(main())
