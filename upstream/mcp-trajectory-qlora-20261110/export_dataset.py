"""Portable, complete-conversation SFT release, with separate annotation provenance."""
from pathlib import Path
from collections import Counter
import hashlib,json,zipfile
P=Path(__file__).resolve().parent

def main():
    d=P/'delivery/dataset';d.mkdir(parents=True,exist_ok=True)
    counts={}
    for split,n in [('train',1000),('val',100)]:
        ready=json.loads((P/'data/READY.json').read_text())
        assert hashlib.sha256((P/f'source/{split}.jsonl').read_bytes()).hexdigest()==ready['splits'][split]['source_sha256']
        sources=[json.loads(l) for l in (P/f'source/{split}.jsonl').open()];assert len(sources)==n
        counts[split]={'episodes':n,'graph_family':dict(Counter(r['input']['graph_family'] for r in sources))}
        with (d/(split+'.messages.jsonl')).open('w') as f,(d/(split+'.provenance.jsonl')).open('w') as p:
            for src in sources:
                r=json.loads((P/'episodes'/split/(src['input']['id']+'.json')).read_text())
                f.write(json.dumps({'id':r['id'],'messages':r['messages']},ensure_ascii=False,separators=(',',':'))+'\n')
                evidence=[]
                for s in r['steps']:
                    receipt=json.loads((P/s['teacher_receipt']).read_text())
                    evidence.append({'step':s['step'],'teacher_receipt':s['teacher_receipt'],
                      'original_public_proposal':receipt['response']['choices'][0]['message']['content'],
                      'mechanical_repairs':s['mechanical_repairs'],'public_prefix_sha256':s['public_prefix_sha256']})
                p.write(json.dumps({'id':r['id'],'base_plan_id':r['base_plan_id'],'graph_family':r['graph_family'],
                  'source_count':r['source_count'],'source_sha256':r['source_sha256'],
                  'protocol_sha256':r['protocol_sha256'],'steps':evidence},ensure_ascii=False,separators=(',',':'))+'\n')
    info={'format':'Complete chat conversations; supervise every assistant content and EOS; mask system/user/tool tokens.',
      'splits':counts,'validation_is_not_training':True,'test_included':False,'additional_input_truncation':False,
      'max_context':32768,'provenance_is_not_model_input':True,
      'teacher':'GPT-OSS-120B public execution notes, with logged code repairs and verifier-assisted retries. Not raw autonomous teacher accuracy or hidden internal reasoning.',
      'scope':'Tool selection, dependencies, observation binding and stopping. No final-prose or final numeric-answer training target.',
      'upstream_limits':'Frozen RDB captures include incomplete/clipped text and selected patent inventories. Full original text is not certified.'}
    (d/'DATASET_INFO.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
    for src,name in [('data/READY.json','TOKEN_AUDIT.json'),('source/question_repairs.json','QUESTION_REPAIRS.json'),
                     ('generation/validated_episodes.json','EXECUTION_AUDIT.json'),('reviews/summary.json','SEMANTIC_REVIEW.json'),('reviews/ADJUDICATION.json','PRIMARY_ADJUDICATION.json')]:
        (d/name).write_bytes((P/src).read_bytes())
    manifest={q.name:{'bytes':q.stat().st_size,'sha256':hashlib.sha256(q.read_bytes()).hexdigest()} for q in d.iterdir() if q.is_file() and q.name!='MANIFEST.json'}
    (d/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    with zipfile.ZipFile(P/'trajectory-methodology-1000-dataset.zip','w',zipfile.ZIP_DEFLATED) as z:
        for q in d.iterdir():
            if q.is_file():z.write(q,'dataset/'+q.name)
    print(json.dumps(counts))
if __name__=='__main__':main()
