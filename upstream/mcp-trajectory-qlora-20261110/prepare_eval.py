from pathlib import Path
from collections import Counter
import json,hashlib
P=Path(__file__).resolve().parent;W=P.parent;OLD=W/'mcp-methodology-35b-qlora-20261110/evaluation'
src=OLD/'cases.private.jsonl';audit=json.loads((OLD/'cases_audit.json').read_text())
assert hashlib.sha256(src.read_bytes()).hexdigest()==audit['sha256']
cases=[json.loads(l) for l in src.open()];cases=[c for c in cases if c['dataset'] in ('curated500','generated1000')]
assert len(cases)==1500 and len({c['id'] for c in cases})==1500
D=P/'evaluation';D.mkdir(exist_ok=True);out=D/'cases.private.jsonl'
out.write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in cases))
r={'n':1500,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'source_sha256':audit['sha256'],
 'datasets':dict(Counter(c['dataset'] for c in cases)),'questions_references_unchanged':True,
 'protocol':'compact initial plan, observed update and calls; same protocol for base/QLoRA',
 'grading':'frozen prior evidence coverage, exact schema types, pre-batch typed observed ID guard; no output/grade driven protocol tuning',
 'behavior100':'Tool-layer proxy only; final ambiguity/prose semantics are not certified.'}
(D/'cases_audit.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
