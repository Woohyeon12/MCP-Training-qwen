from pathlib import Path
import sys,os,json,hashlib,argparse
from collections import Counter
from protocol import canonical,sha,tools_flat
P=Path(__file__).resolve().parent;W=P.parent
A=argparse.ArgumentParser();A.add_argument('split',choices=['train','val']);a=A.parse_args()
os.environ['KTL_BENCHMARK_SPLIT']=a.split
sys.path.insert(0,str(W/'mcp-tool-policy-study-20261103/release_v2_10k'))
import replay_server as backend
from jsonschema import validate
rows=[json.loads(l) for l in (P/f'source/{a.split}.jsonl').open()]
cache={};total=0
for r in rows:
    schemas={t['name']:t.get('parameters',t.get('input_schema')) for t in tools_flat(r['input']['tools'])}
    seen=set()
    for node in sorted(r['trace']['calls'],key=lambda n:n['level']):
        assert set(node['depends_on'])<=seen
        validate(node['arguments'],schemas[node['name']])
        key=canonical([node['name'],node['arguments']])
        if key not in cache:cache[key]=backend.TOOLS[node['name']](**node['arguments'])
        actual=cache[key];assert sha(actual)==node['output_sha256'],(r['input']['id'],node['name'],'snapshot mismatch')
        assert sha(node['output'])==node['output_sha256']
        seen.add(node['id']);total+=1
out={'split':a.split,'episodes':len(rows),'verified_calls':total,'unique_replayed_calls':len(cache),'mismatches':0}
(P/f'source/verified_{a.split}.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
