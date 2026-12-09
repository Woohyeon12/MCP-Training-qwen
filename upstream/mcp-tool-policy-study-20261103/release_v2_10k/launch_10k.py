"""Launch one persistent producer; leave the shared GPU inference service intact."""
import json
import subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
pidfile=ROOT/'pipeline.pid'
if pidfile.exists():
    pid=int(pidfile.read_text())
    try:
        args=Path(f'/proc/{pid}/cmdline').read_bytes()
        if b'run_v2_pipeline.py' in args and Path(f'/proc/{pid}/cwd').resolve()==ROOT:
            print(json.dumps({'already_running':True,'pid':pid}));raise SystemExit(0)
    except FileNotFoundError:pass
with (ROOT/'pipeline_10k.log').open('ab',buffering=0) as log:
    p=subprocess.Popen(['/root/swh_works/.venv/bin/python','-u',str(ROOT/'run_v2_pipeline.py')],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
pidfile.write_text(str(p.pid));print(json.dumps({'started':True,'pid':p.pid,'root':str(ROOT),'log':str(ROOT/'pipeline_10k.log')}))
