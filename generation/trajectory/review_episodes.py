"""Separate-request same-OSS semantic review; not independent judge accuracy."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse,json,urllib.request,time
from protocol import canonical,sha
P=Path(__file__).resolve().parent
def compact_observation(name,o):
    # Preserve exact frozen outputs: projections previously caused false
    # missing-field judgments. The function name stays for receipt compatibility.
    return o
SYSTEM='''읽기 전용 MCP 근거 수집 정책의 방법론 학습 자료를 검수하세요. 질문, 최초 계획, 전체 실제 호출 순서를 대조하여 중요 요구 누락·추가, 대상·기간·수량 오류, 의존 구조 모순을 찾으세요. 계획 문장은 요약이므로 숫자 조건을 매번 중복할 필요는 없으며 실제 호출 인수에 정확히 반영됐는지 보세요. 필요한 조회를 모두 마쳤다는 것은 후속 계산·표·최종 답변에 필요한 자료의 제공 여부를 확인한 뜻입니다. 최종 표나 답변이 없다는 이유로 실패시키지 마세요. 특허 표본 일치 수는 목록 응답에 있고 연간 전체 집계와 다릅니다. 뉴스 목록 조회는 조건에 따라 전체기간 URL 집계도 함께 반환하므로 같은 검색을 반복할 필요가 없습니다. 논문 피인용 합계와 IPC 교집합처럼 반환값으로 계산할 수 있는 항목은 추가 도구가 필요하지 않습니다. 본문·소속·누락 여부가 목록에 없으면 상세가 필요합니다. 순수 목록 요청에 불필요한 상세가 있거나 필요한 상세가 빠지면 지적하세요. 치명적인 요구 누락·허위 사실·의존 구조 모순은 major, 가벼운 표현 차이는 minor, 문제 없으면 none입니다. {"severity":"none|minor|major","issues":["구체적인 한국어 사유"]} JSON만 출력하세요. 이 검수에는 원문 본문 전체가 없으므로 본문 사실 정확도를 인증하지 마세요. 실제 관측 포인터와 스키마·출력값 일치는 별도 코드 검증 대상입니다.'''
SYSTEM+=''' 입력 observations는 필드를 생략하지 않은 실제 캡처 응답입니다. limit은 반환 목록의 상한이며 matched_selected_count/matched_snapshot_count/matched_captured_count는 일치 전체 수이므로 상한보다 커도 정상입니다. 수집 사본에 없는 본문·필드는 누락 사실을 확인할 대상입니다. 실제 도구를 호출해 확인했으면, 원천 데이터가 null이라는 이유만으로 계획 실패로 판정하지 마세요. 데이터에 없는 사실을 확보했다고 단정한 경우와 구분하세요.'''

def work(path):
    r=json.loads(path.read_text());out=P/'reviews'/r['split']/(r['id']+'.json');out.parent.mkdir(parents=True,exist_ok=True)
    payload={'question':'\n'.join(m['content'] for m in r['messages'] if m['role']=='user'),
      'plan':r['steps'][0]['target']['plan'],
      'executed_batches':[{'execute':s['target']['update']['execute'],'calls':s['target']['tool_calls'],
                           'observations':[compact_observation(c['name'],o) for c,o in zip(s['target']['tool_calls'],s['outputs'])]} for s in r['steps']],
      'tool_contracts':[{'name':t['name'],'description':t['description']} for t in r['tools'] if any(c['name']==t['name'] for s in r['steps'] for c in s['target']['tool_calls'])]}
    digest=sha({'system':SYSTEM,'payload':payload})
    if out.exists():
        old=json.loads(out.read_text())
        if old['input_sha256']==digest:return old
    body={'model':'gpt-oss-120b','messages':[{'role':'system','content':SYSTEM},{'role':'user','content':canonical(payload)}],
      'temperature':0,'reasoning_effort':'low','max_tokens':1200,'response_format':{'type':'json_schema','json_schema':{'name':'semantic_review','schema':{'type':'object','properties':{'severity':{'type':'string','enum':['none','minor','major']},'issues':{'type':'array','items':{'type':'string'}}},'required':['severity','issues'],'additionalProperties':False},'strict':True}}}
    req=urllib.request.Request('http://127.0.0.1:8000/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=1200) as f:res=json.load(f)
    assert res['model']=='gpt-oss-120b' and res['choices'][0]['finish_reason']!='length'
    judge=json.loads(res['choices'][0]['message']['content']);assert judge['severity'] in ('none','minor','major')
    obj={'id':r['id'],'split':r['split'],'input_sha256':digest,'review':judge,'request':body,'response':res,'same_teacher_model_separate_request':True}
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(out);return obj
def main():
    a=argparse.ArgumentParser();a.add_argument('--workers',type=int,default=64);a.add_argument('--limit',type=int);args=a.parse_args()
    paths=list((P/'episodes/train').glob('*.json'))+list((P/'episodes/val').glob('*.json'))
    if args.limit:paths=paths[:args.limit]
    rows=[];start=time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in as_completed([pool.submit(work,p) for p in paths]):
            rows.append(row.result())
            if len(rows)%25==0:print(json.dumps({'reviewed':len(rows),'target':len(paths),'elapsed_sec':time.monotonic()-start}),flush=True)
    out={'n':len(rows),'severity':{k:sum(r['review']['severity']==k for r in rows) for k in ('none','minor','major')},
         'major':[{'id':r['id'],'split':r['split'],'issues':r['review']['issues']} for r in rows if r['review']['severity']=='major'],
         'scope':'Separate request, same GPT-OSS-120B; does not certify independent judge accuracy.'}
    (P/'reviews/summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
