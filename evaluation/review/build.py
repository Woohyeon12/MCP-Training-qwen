"""Build a versioned 500-item set from the frozen 39-item QA ledger. No predictions are consulted."""
from functools import lru_cache
import copy,hashlib,json,re
from pathlib import Path
from collections import Counter
DIR=Path(__file__).resolve().parent
OLD=DIR.parents[2]/'mcp-diverse-test-500-20261105'
AUDIT=DIR.parent/'practical-audit-20261209'/'audit.json'
TARGET=DIR/'data'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def read(f):return [json.loads(t) for t in (OLD/f).read_text(encoding='utf-8-sig').splitlines()]
def save(f,rows):
    with (TARGET/f).open('w',encoding='utf8',newline='\n') as w:
        for x in rows:w.write(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n')
def write(f, obj):
    # The reference release uses CRLF in the two JSON metadata files.
    with f.open('w', encoding='utf8', newline='\r\n') as out:
        out.write(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
@lru_cache(maxsize=1)
def read_review_wording():
    return json.loads((DIR / "data" / "review_wording.json").read_bytes())


def edit(src,tags):
    review_wording = read_review_wording()
    c=copy.deepcopy(src); q=c['question']; kind=c['id'][8:13]
    facts=c['reference_facts']; gs=c['gold_calls']
    if 'question' in tags:
        stem,emphasis={
            'D1-01':(review_wording['text_01'],review_wording['text_02']),
            'D2-01':(review_wording['text_03'],review_wording['text_04']),
            'D2-05':(review_wording['text_05'],review_wording['text_06']),
            'D3-01':(review_wording['text_07'],review_wording['text_08'])
        }[kind]
        assert next(iter(gs[0]['arguments'].values())) in stem and len(gs)==1
        q=stem;facts['requested_review_emphasis']=emphasis
    if 'premise' in tags:
        abstracts=[(g['output']['row']['cn'],bool(g['output']['row']['abstract'])) for g in c['initial_observations'] if g['name']=='get_paper']
        assert not all(ok for _,ok in abstracts)
        q=q.replace(review_wording['text_09'],review_wording['text_10'])
        facts['previous_abstract_present']=dict(abstracts)
    if 'scope' in tags and kind=='T2-04':
        q=q.split(review_wording['text_11'])[0]+review_wording['text_12']
        counts=[g['output']['matched_snapshot_count'] for g in gs[:2]]
        winner=int(counts[1]>counts[0]);assert facts['selected_cn']==[gs[winner]['output']['rows'][0]['cn']]
        facts['comparison_field']='matched_snapshot_count';facts['match_counts']=counts
    if 'scope' in tags and kind=='H3-03':
        q=review_wording['text_13']
        c['goal']=review_wording['text_14']
        old=c['initial_observations'][0]['output']['rows'][0];new=gs[1]['output']['row']
        assert old['url_md5']==new['url_md5'] and old['content']==new['content']
        facts.update(history_sufficient=True,latest_url_md5=old['url_md5'])
    if 'period' in tags:
        lookup=next(g for g in gs if g['name']=='search_company_patents')
        assert review_wording['text_15'] in q and all('2021-01-01'<=x['application_date']<'2025-01-01' for x in lookup['output']['rows'])
        lookup['arguments'].update(date_from='2021-01-01',date_to_exclusive='2025-01-01')
        assert json.loads(lookup['key'])[1]==dict(ipc_prefix='',term='',**lookup['arguments'])
        facts.update(aggregate_years=[2022,2024],patent_window=['2021-01-01','2025-01-01'],patent_end_exclusive=True)
        if kind[:2] in ('M1','M2'):
            q=q.replace(review_wording['text_16'],review_wording['text_17'])
        elif kind=='M4-05':
            q=q.replace(review_wording['text_18'],review_wording['text_19'])
        else:
            q=q.replace(review_wording['text_20'],review_wording['text_21'])
        q=q.replace(review_wording['text_22'],review_wording['text_23'])
        for ch in (review_wording['text_24'],review_wording['text_25'],review_wording['text_26']):q=q.replace('“'+ch+review_wording['text_27'],'“'+ch+review_wording['text_28'])
        assert review_wording['text_29'] in q
    if 'dependency' in tags:
        by={g['id']:g for g in gs}
        parents=[g['id'] for g in gs if g['name']=='aggregate_company_patents']
        assert len(parents)==2 and kind[:2] in ['M1','M2']
        def ancestors(g):
            p=g['dependencies']
            return set(p).union(*(ancestors(by[x]) for x in p if x in by))
        for g in gs[4:]:
            if g['name'].startswith('search_') and not set(parents)<=ancestors(g):
                g['dependencies']=list(dict.fromkeys(g['dependencies']+parents))
        assert all(set(parents)<=ancestors(g) for g in gs[4:] if g['name'].startswith('search_'))
    assert c['initial_messages'][-1]=={'role':'user','content':src['question']}
    c['question']=c['initial_messages'][-1]['content']=q
    return c
def main():
    z=json.loads(AUDIT.read_text(encoding='utf8'));assert sha(OLD/'test_private.jsonl')==z['source_sha256']
    old=read('test_private.jsonl');qs=read('test_questions.jsonl');inputs=read('inference_inputs.jsonl')
    ledger={x['id']:{k['tag'] for k in x['issues']}&{'question','scope','period','premise','dependency'} for x in z['items']}
    changed=[];private=[];edits=Counter()
    for src,p,i in zip(old,qs,inputs,strict=True):
        uid=src['id'];assert uid==p['id']==i['id'] and src['initial_messages']==i['messages'][1:]
        tags=ledger[uid];c=edit(src,tags)
        assert (c!=src)==bool(tags)
        assert c['initial_observations']==src['initial_observations'] and c['behavior_rubric']==src['behavior_rubric']
        assert [g['output'] for g in c['gold_calls']]==[g['output'] for g in src['gold_calls']]
        if tags:
            edits.update(tags)
            assert (src['question']!=c['question'])==bool(tags-{'dependency'})
            changes=[]
            for a,b in zip(src['gold_calls'],c['gold_calls'],strict=True):
                if a!=b:
                    changes.append(dict(id=b['id'],name=b['name'],before={k:a[k] for k in a if a[k]!=b[k]},after={k:b[k] for k in b if a[k]!=b[k]}))
            changed.append(dict(id=uid,types=sorted(tags),question_changed=c['question']!=src['question'],original=src['question'],revised=c['question'],calls=changes,
                ref_delta={k:v for k,v in c['reference_facts'].items() if src['reference_facts'].get(k)!=v},goal=c['goal']))
        private.append(c)
        for k in p:p[k]=c[k]
        i['messages'][1:]=c['initial_messages']
        assert i['messages'][-1]['content']==c['question'] and not set(i)-{'id','messages','tools'}
    assert len(old)==len(set(c['id'] for c in private))==len({c['question'] for c in private})==500
    assert edits==Counter(question=4,scope=3,period=10,premise=2,dependency=21)
    assert len(changed)==39 and sum(x['question_changed'] for x in changed)==19
    assert sum('dependencies' in g['after'] for x in changed for g in x['calls'])==42
    TARGET.mkdir(exist_ok=True)
    save('test_private.jsonl',private);save('test_questions.jsonl',qs);save('inference_inputs.jsonl',inputs)
    save('base_100_questions.jsonl',[p for p in qs if p['variant_index']==0])
    write(TARGET/'changes.json',changed)
    manifest=dict(version='practical-v3',source_sha256=z['source_sha256'],source_panel=z['benchmark']['case_sha'],original_digests=z['benchmark']['digests'],items=500,changed=39,unchanged=461,question_changes=19,prerequisite_nodes=42,by_type=dict(edits),
      files={p.name:sha(p) for p in sorted(TARGET.iterdir()) if p.name in ('test_private.jsonl','test_questions.jsonl','inference_inputs.jsonl','base_100_questions.jsonl','changes.json')})
    write(TARGET/'manifest.json',manifest);print(edits,manifest['files']['test_private.jsonl'])
if __name__=='__main__':main()
