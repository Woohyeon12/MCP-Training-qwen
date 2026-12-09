"""Select 10k existing variant IDs, balancing profile and preserving base/split groups."""
import collections
import hashlib
import itertools
import json
from pathlib import Path
import random
import shutil
import sys

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'release_v2_100k'
from mcp_prompt_profiles import PROFILES,REQUEST_SHAPES,RESULT_SHAPES,VOICES,GENERATION_SEED,compatible_profiles,_stable_seed,profile_for
from generate_questions import check,requirements,normalized_question

class Flow:
    def __init__(self,n):self.g=[[] for _ in range(n)]
    def edge(self,a,b,cap):
        f=[b,cap,len(self.g[b])];r=[a,0,len(self.g[a])]
        self.g[a].append(f);self.g[b].append(r);return f
    def maxflow(self,s,t):
        total=0
        while True:
            level=[-1]*len(self.g);level[s]=0;q=collections.deque([s])
            while q:
                a=q.popleft()
                for b,c,_ in self.g[a]:
                    if c and level[b]<0:level[b]=level[a]+1;q.append(b)
            if level[t]<0:return total
            ptr=[0]*len(self.g)
            def send(a,n):
                if a==t:return n
                while ptr[a]<len(self.g[a]):
                    e=self.g[a][ptr[a]];b,c,rev=e
                    if c and level[b]==level[a]+1:
                        got=send(b,min(n,c))
                        if got:e[1]-=got;self.g[b][rev][1]+=got;return got
                    ptr[a]+=1
                return 0
            while got:=send(s,10**9):total+=got

def lines(path):return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]

def main():
    profiles=[p['id'] for p in PROFILES]
    cache={};cached_norm=set()
    for path in sorted((SOURCE/'generation_100k/questions').glob('*.json')):
        try:q=json.loads(path.read_text());cache[q['id']]=q
        except (json.JSONDecodeError,KeyError):continue
    selected_all=[];split_reports=[];full_by_id={};existing_valid={}
    for split,target,copies in [('train',8000,8),('val',1000,10),('test',1000,10)]:
        base={r['id']:r for r in lines(ROOT/'private'/f'{split}.plans.jsonl')}
        assert len(base)*copies==target
        variants=lines(SOURCE/'private_100k'/f'{split}.plans.jsonl')
        permutations={}
        for bid,r in base.items():
            r={**r,'base_plan_id':bid};cs=list(itertools.product(compatible_profiles(r),REQUEST_SHAPES,RESULT_SHAPES,VOICES));random.Random(_stable_seed(r,GENERATION_SEED)).shuffle(cs);permutations[bid]=cs
        choices=collections.defaultdict(list)
        for v in variants:
            b=v['base_plan_id'];profile=permutations[b][v['variant_index']%len(permutations[b])][0]['id']
            choices[b,profile].append(v);full_by_id[v['id']]={**base[b],**v}
            q=cache.get(v['id'])
            if q and q.get('requirements')==requirements(full_by_id[v['id']]) and not check(full_by_id[v['id']],q,GENERATION_SEED) and q.get('profile_id')==profile and (SOURCE/q['raw_receipt']).exists():existing_valid[v['id']]=q
        # Reuse passing cached questions first, subject to the final split quotas.
        assigned=collections.defaultdict(list);used_ids=set();base_used=collections.Counter();profile_used=collections.Counter()
        for key,vs in sorted(choices.items()):
            bid,profile=key
            for v in vs:
                if v['id'] not in existing_valid:continue
                q=existing_valid[v['id']];n=normalized_question(q['question'])
                if n in cached_norm or base_used[bid]>=copies or profile_used[profile]>=target//10:continue
                assigned[key].append(v);used_ids.add(v['id']);cached_norm.add(n);base_used[bid]+=1;profile_used[profile]+=1
        bids=sorted(base);bindex={b:i+1 for i,b in enumerate(bids)};pindex={p:len(bids)+i+1 for i,p in enumerate(profiles)};sink=len(bids)+len(profiles)+1
        flow=Flow(sink+1);edges={}
        for b in bids:flow.edge(0,bindex[b],copies-base_used[b])
        for profile in profiles:flow.edge(pindex[profile],sink,target//10-profile_used[profile])
        for key,vs in choices.items():
            b,profile=key;left=[v for v in vs if v['id'] not in used_ids]
            # News exists in fewer source plans; give it sufficient capacity.
            softcap=max(4 if profile=='news_validation' else 3,len(assigned[key]))
            cap=min(len(left),max(0,softcap-len(assigned[key])))
            edges[key]=(flow.edge(bindex[b],pindex[profile],cap),cap,left)
        need=target-len(used_ids);actual=flow.maxflow(0,sink)
        if actual!=need:raise RuntimeError(f'balanced_selection_not_feasible:{split}:{actual}/{need}')
        selected=[]
        for key,(edge,cap,left) in edges.items():
            count=cap-edge[1];chosen=assigned[key]+left[:count];selected.extend(chosen)
        assert len(selected)==target
        profile_counts=collections.Counter(profile_for(full_by_id[v['id']],GENERATION_SEED)['profile_id'] for v in selected)
        assert set(profile_counts.values())=={target//10}
        assert set(collections.Counter(v['base_plan_id'] for v in selected).values())=={copies}
        selected.sort(key=lambda r:(r['base_plan_id'],r['variant_index']))
        out=ROOT/'private_10k';out.mkdir(exist_ok=True);(out/f'{split}.plans.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected),encoding='utf-8')
        selected_all.extend(selected)
        split_reports.append({'split':split,'episodes':target,'base_plans':len(base),'variants_per_base':copies,'profiles':dict(profile_counts),'source_count':dict(collections.Counter(r['source_count'] for r in selected))})
    g=ROOT/'generation_10k';(g/'questions').mkdir(parents=True,exist_ok=True);(g/'raw').mkdir(exist_ok=True)
    reused=[];norms=set()
    for v in selected_all:
        q=existing_valid.get(v['id'])
        if not q or normalized_question(q['question']) in norms:continue
        norms.add(normalized_question(q['question']));q=dict(q);old=SOURCE/q['raw_receipt'];dest=g/'raw'/old.name
        if not dest.exists():shutil.copy2(old,dest)
        q['reused_from']=str(SOURCE/'generation_100k/questions'/f'{v["id"]}.json');q['raw_receipt']='generation_10k/raw/'+old.name
        (g/'questions'/f'{v["id"]}.json').write_text(json.dumps(q,ensure_ascii=False,indent=2),encoding='utf-8');reused.append(v['id'])
    report={'target':10000,'profiles_total':{p:1000 for p in profiles},'split_targets':{'train':8000,'val':1000,'test':1000},'base_plan_count':1200,'splits':split_reports,'reused_mechanically_valid_questions':len(reused),'same_base_plan_stays_in_source_split':True,'student_test_500_used_for_training':False,'scope':'10,000 OSS wording variants over 1,200 verified plans; not 10,000 independent tool graphs','profile_prompt_file_sha256':hashlib.sha256((ROOT/'mcp_prompt_profiles.py').read_bytes()).hexdigest()}
    (ROOT/'selection_10k.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':main()
