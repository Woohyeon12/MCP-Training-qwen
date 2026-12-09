"""Review question faithfulness independently; replace unsafe drafts with the exact verified requirements."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import argparse,hashlib,json,re,shutil,time,urllib.request
P=Path(__file__).resolve().parent
SCHEMA={'type':'object','properties':{'faithful':{'type':'boolean'},'uncertain':{'type':'boolean'},'differences':{'type':'array','items':{'type':'object','properties':{'kind':{'type':'string'},'blueprint_quote':{'type':'string'},'draft_quote':{'type':'string'},'explanation':{'type':'string'}},'required':['kind','blueprint_quote','draft_quote','explanation'],'additionalProperties':False}},'summary':{'type':'string'}},'required':['faithful','uncertain','differences','summary'],'additionalProperties':False}
SYSTEM='''사용자 질문 초안의 요구 보존만 검수합니다. 원래 명세가 기준입니다. 실제 결과나 정답을 생성하지 마세요. 두 문장을 주제만 보고 같다고 판단하지 말고, 대상·기간·경계·전체 상한과 연도별 상한·검색어를 가져오는 필드와 순번·비교 기준·동률·조건부 조회·필수 상세 필드·집계 모집단·정렬을 한 항목씩 대조하세요. 의미가 같은 문장 재배치는 허용하지만, 추가·누락·충돌이 있으면 faithful=false입니다. 초안의 앞 문장은 맞아도 뒷 요약에서 다른 조건을 추가했으면 false입니다.
반례: 원래 '2021~2024년 전체 기간의 최근 특허 최대 2건, 논문 기본순 최대 2편'인데 초안이 '연도별 특허 2건씩 총 8건, 논문 최신순 2편'이면 상한의 모집단과 논문 정렬이 바뀌어 false입니다. '그 기간 전체에서 최근 특허 2건 이내, MCP 기본 정렬의 논문 2편 이내'는 같은 의미입니다.
실제 MCP 계약: 특허 목록은 출원일·출원번호 내림차순이며 표본 내 목록/일치 수입니다. 연도별 출원 집계는 별도 전체 캡처 집계입니다. 논문 기본순은 OR 어휘 일치와 들어오는 피인용 수를 사용하며 최신 연도순이 아닙니다. 논문 후보 상한 2편과 첫 논문만 상세 조회하는 요구는 두 편 모두 상세 조회하는 요구가 아닙니다. 뉴스 기본순은 날짜 내림차순입니다. 빈 후보일 때만 조건부 상세 생략을 판단합니다. 임의 기관·실시간·전수 DB·추가 도구를 붙이지 마세요.
differences에는 실제 원문에서 짧게 인용해 대조하세요. 차이가 없으면 []입니다. 출원연도 숫자를 날짜 경계(해당 1월1일 포함, 다음 연도 1월1일 미만)로 정확히 바꾼 동등 표현은 허용합니다. 애매하면 uncertain=true입니다. JSON만 출력하세요.'''
canonical=lambda x:json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
sha=lambda x:hashlib.sha256(canonical(x).encode()).hexdigest()
now=lambda:datetime.now(timezone.utc).isoformat()
read=lambda p:json.loads(p.read_text())
def save(p,value):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(value,ensure_ascii=False,indent=2));t.replace(p)

def review(path,port):
 r=read(path);bp=r['blueprint'];q=r['question'];dest=P/'question_fidelity'/(path.stem+'.json');fingerprint=sha([SYSTEM,bp,q])
 if dest.exists() and read(dest)['fingerprint']==fingerprint:return read(dest)
 if bp==q:v={'faithful':True,'uncertain':False,'differences':[],'summary':'Exact verified requirements; no paraphrase'};receipt=None
 else:
  request={'model':'gpt-oss-120b','messages':[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps({'original_requirements':bp,'draft_question':q,'task':'문장 전체를 읽고 특히 기간 전체 상한과 연도별 상한, 논문 기본순과 최신순, 첫 후보와 전체 후보의 차이를 검수하세요.'},ensure_ascii=False)}],'temperature':0,'reasoning_effort':'medium','max_tokens':1800,'seed':42,'response_format':{'type':'json_schema','json_schema':{'name':'question_fidelity','schema':SCHEMA,'strict':True}}}
  req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',data=json.dumps(request,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
  try:
   with urllib.request.urlopen(req,timeout=240) as f:response=json.load(f)
   receipt=P/'question_fidelity_receipts'/(path.stem+'.json');save(receipt,{'request':request,'response':response})
   assert response['choices'][0]['finish_reason']!='length';v=json.loads(response['choices'][0]['message']['content'])
   for d in v['differences']:
    for field,text in [('blueprint_quote',bp),('draft_quote',q)]:
     quote=d[field]
     if quote:assert re.sub(r'\s+','',quote) in re.sub(r'\s+','',text),'Critic invented a quote'
  except Exception as e:v={'faithful':False,'uncertain':True,'differences':[],'summary':'Unscored fidelity: '+repr(e)};receipt=str(receipt) if 'receipt'in locals() else None
 result={'id':path.stem,'fingerprint':fingerprint,'review':v,'draft_chars':len(q),'blueprint_chars':len(bp),'verbose_draft':len(q)>1.35*len(bp),'replacement_needed':not v['faithful'] or v['uncertain'] or len(q)>1.35*len(bp),'receipt':str(receipt.relative_to(P)) if isinstance(receipt,Path) else receipt,'utc':now()};save(dest,result);return result

def main():
 a=argparse.ArgumentParser();a.add_argument('--port',type=int,default=8084);a.add_argument('--workers',type=int,default=16);a.add_argument('--pilot',action='store_true');a.add_argument('--apply',action='store_true');args=a.parse_args()
 paths=sorted((P/'question_reviews').glob('*.json'));assert len(paths)==200
 if args.pilot:
  cid='ELINK-c2701d6cda6cc1e49b89';paths=sorted(paths,key=lambda f:(f.stem!=cid,-len(read(f)['question'])/len(read(f)['blueprint'])))[:12]
 start=time.monotonic();results=[]
 with ThreadPoolExecutor(max_workers=args.workers) as pool:
  futures={pool.submit(review,p,args.port):p for p in paths}
  for f in as_completed(futures):
   try:r=f.result()
   except Exception as e:r={'id':futures[f].stem,'replacement_needed':True,'review':{'uncertain':True,'summary':repr(e)}}
   results.append(r);save(P/'QUESTION_FIDELITY_PROGRESS.json',{'reviewed':len(results),'target':len(paths),'replacements':sum(r['replacement_needed'] for r in results),'elapsed_seconds':round(time.monotonic()-start,1)})
 if args.apply:
  assert not args.pilot
  archive=P/'draft_archive'/('question_fidelity_'+datetime.now(timezone.utc).strftime('%H%M%S'));archive.mkdir(parents=True)
  for r in results:
   if not r['replacement_needed']:continue
   cid=r['id'];old=read(P/'question_reviews'/(cid+'.json'))
   for folder in ['question_reviews','checkpoints','episodes/train','failures']:
    src=P/folder/(cid+'.json')
    if src.exists():(archive/folder).mkdir(parents=True,exist_ok=True);shutil.move(str(src),archive/folder/src.name)
   save(P/'question_reviews'/(cid+'.json'),{'question':old['blueprint'],'blueprint':old['blueprint'],'author_model':None,'review':{'passed':True,'method':'Exact verified requirements after independent semantic/verbosity check'},'question_fidelity_review':r})
  for name in ['AUTHOR_RESULT.json','AUTHOR_PROGRESS.json']:
   if(P/name).exists():shutil.move(str(P/name),archive/name)
 save(P/('QUESTION_FIDELITY_PILOT.json' if args.pilot else 'QUESTION_FIDELITY_RESULT.json'),{'n':len(paths),'replacement_count':sum(r['replacement_needed'] for r in results),'applied':args.apply,'rows':results,'questions_with_uncertain_reviews_use_exact_blueprints':True})
 print(json.dumps({'n':len(paths),'replacements':sum(r['replacement_needed'] for r in results),'applied':args.apply},ensure_ascii=False))
if __name__=='__main__':main()
