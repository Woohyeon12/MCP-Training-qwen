from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib,random,sys,os
from protocol import canonical,sha
P=Path(__file__).resolve().parent;W=P.parent;S=W/'mcp-tool-policy-study-20261103/release_v2_10k/export_10k'
DEST=P/'source';DEST.mkdir(exist_ok=True)
def read(p):return [json.loads(l) for l in p.open()]
audit={'selection_seed':20261110,'train_episodes':1000,'validation_episodes':100,'source':str(S),'test_used_for_selection':False,'splits':{}}
profiles=None
for split,wanted in [('train',1000),('val',100)]:
    inputs=read(S/f'inputs/{split}.jsonl');traces={r['id']:r for r in read(S/f'traces/{split}.jsonl')}
    groups=defaultdict(list)
    for r in inputs:groups[r['base_plan_id']].append(r)
    assert len(groups)==wanted,(split,len(groups))
    bases=sorted(groups);profiles=sorted({r['profile_id'] for r in inputs});choices={};rng=random.Random(20261110)
    slots=[p for p in profiles for _ in range(wanted//len(profiles))];owner=[None]*wanted;edges={}
    for i,b in enumerate(bases):
        for r in groups[b]:choices[(b,r['profile_id'])]=r
        edges[i]=[j for j,p in enumerate(slots) if (b,p) in choices];rng.shuffle(edges[i])
    sys.setrecursionlimit(10000)
    def assign(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if owner[j] is None or assign(owner[j],seen):owner[j]=i;return True
        return False
    for i in range(wanted):assert assign(i,set()),('No balanced assignment',i)
    selected=sorted([choices[(bases[i],slots[j])] for j,i in enumerate(owner)],key=lambda r:r['base_plan_id'])
    assert len({r['base_plan_id'] for r in selected})==wanted
    assert set(Counter(r['graph_family'] for r in selected).values())=={wanted//4}
    assert set(Counter(r['source_count'] for r in selected).values())=={wanted//4}
    rows=[{'input':r,'trace':traces[r['id']]} for r in selected]
    (DEST/f'{split}.jsonl').write_text(''.join(canonical(r)+'\n' for r in rows))
    audit['splits'][split]={'n':wanted,'graph_family':dict(Counter(r['graph_family'] for r in selected)),
      'source_count':dict(Counter(r['source_count'] for r in selected)),'profiles':dict(Counter(r['profile_id'] for r in selected)),
      'unique_base_plans':len(groups),'sha256':hashlib.sha256((DEST/f'{split}.jsonl').read_bytes()).hexdigest(),
      'original_input_sha256':hashlib.sha256((S/f'inputs/{split}.jsonl').read_bytes()).hexdigest(),
      'original_trace_sha256':hashlib.sha256((S/f'traces/{split}.jsonl').read_bytes()).hexdigest()}
(DEST/'selection_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2));print(json.dumps(audit,ensure_ascii=False))
