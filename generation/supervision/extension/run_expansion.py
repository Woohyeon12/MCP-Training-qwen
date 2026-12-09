"""Resolve old pending grades, then use GPU 1 for OSS generation and audit."""
from pathlib import Path
from datetime import datetime,timezone
import json,os,signal,subprocess,time,urllib.request
ROOT=Path(__file__).resolve().parent;W=ROOT.parent;E=ROOT/'expansion'
J=W/'ktl/tests/domestic/round_1_sources/remaining_review'
PY=str(W/'.venv/bin/python');TP=str(W/'.venv-qwen35-lora/bin/python')
UUID='GPU-REPLACE-WITH-ASSIGNED-UUID'
read=lambda p:json.loads(p.read_text())
def status(stage,**extra):
    obj={'stage':stage,'pid':os.getpid(),'utc':datetime.now(timezone.utc).isoformat(),'gpu':1,'reserved_gpu':2,'astra_used':False,**extra}
    path=ROOT/'EXPANSION_STATUS.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(path)
    print(json.dumps(obj,ensure_ascii=False),flush=True)
def env(name,gpu=UUID):
    out={**os.environ,'CUDA_VISIBLE_DEVICES':gpu,'CUDA_DEVICE_ORDER':'PCI_BUS_ID','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
        'OMP_NUM_THREADS':'6','MKL_NUM_THREADS':'6','TOKENIZERS_PARALLELISM':'false','VLLM_NO_USAGE_STATS':'1','PYTORCH_ALLOC_CONF':'expandable_segments:True'}
    for key,folder in [('TRITON_CACHE_DIR','triton'),('CUDA_CACHE_PATH','cuda'),('TORCHINDUCTOR_CACHE_DIR','inductor'),('VLLM_CACHE_ROOT','vllm'),('VLLM_CONFIG_ROOT','config')]:
        path=ROOT/'cache'/name/folder;path.mkdir(parents=True,exist_ok=True);out[key]=str(path)
    return out
def idle():
    stable=0
    while stable<3:
        used=[int(v) for v in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).split()]
        if used[1]<1000:stable+=1
        else:stable=0;status('waiting_for_gpu1',used_mib=used[1])
        time.sleep(5)
def run(command,label,gpu=UUID):
    (ROOT/'logs').mkdir(exist_ok=True)
    with (ROOT/'logs'/(label+'.log')).open('a') as log:
        p=subprocess.Popen(command,cwd=E if E.exists() else ROOT,env=env(label,gpu),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        status(label,child_pid=p.pid);code=p.wait()
    return code
def stop_owned(p):
    if p.poll() is not None:return
    cmdline=Path(f'/proc/{p.pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    assert 'vllm' in cmdline and str(W/'models/gpt-oss-120b') in cmdline
    os.killpg(p.pid,signal.SIGTERM)
    try:p.wait(timeout=45)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
def main():
    assert 1 in read(W/'KTL_GPU_RESERVATION_20261116.json')['allowed_gpu_indices']
    if not (J/'worker_1.json').exists() or read(J/'worker_1.json')['stage']!='completed':
        idle()
        modern=str(W/'ktl/tests/domestic/round_1_sources/thinking_budget/.venvs/modern/bin/python')
        code=run([modern,'-u',str(J/'finalize_grading.py'),'--worker','1'],'remaining_domestic_judgments')
        status('remaining_judgments_finished',return_code=code)
        run([modern,str(J/'finalize_grading.py'),'--collect'],'collect_domestic_judgments',gpu='')
        idle()
    assert (E/'SOURCE_READY.json').exists(),'Expansion source not ready'
    command=[PY,'-m','vllm.entrypoints.cli.main','serve',str(W/'models/gpt-oss-120b'),
        '--host','127.0.0.1','--port','8084','--tensor-parallel-size','1','--served-model-name','gpt-oss-120b',
        '--max-model-len','32768','--gpu-memory-utilization','0.92','--enforce-eager','--disable-custom-all-reduce',
        '--max-num-seqs','8','--max-num-batched-tokens','4096']
    with (ROOT/'logs/oss_server.log').open('a') as log:
        server=subprocess.Popen(command,cwd=ROOT,env=env('oss'),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (ROOT/'oss.process.json').write_text(json.dumps({'pid':server.pid,'command':command,'gpu':1,'gpu_uuid':UUID},indent=2))
    status('loading_oss_teacher',server_pid=server.pid)
    try:
        deadline=time.monotonic()+1200
        while True:
            if server.poll() is not None:raise RuntimeError('OSS server startup failed: '+str(server.returncode))
            try:
                with urllib.request.urlopen('http://127.0.0.1:8084/v1/models',timeout=3) as reply:models=json.load(reply)
                assert any(x['id']=='gpt-oss-120b' for x in models['data']);break
            except OSError:
                if time.monotonic()>deadline:raise TimeoutError('OSS startup timed out')
                time.sleep(5)
        code=run([PY,'-u',str(E/'author.py'),'--workers','6','--pilot'],'oss_pilot')
        if code:raise RuntimeError('OSS pilot failed; unsafe examples not released')
        for attempt in range(3):
            code=run([PY,'-u',str(E/'author.py'),'--workers','8'],'oss_generation_'+str(attempt))
            if code==0:break
        if code:raise RuntimeError('OSS full generation incomplete after retries')
    finally:stop_owned(server)
    code=run([TP,'-u',str(ROOT/'prepare_expanded_training.py')],'validating_expanded_training',gpu='')
    if code:raise RuntimeError('Expanded dataset audit failed')
    status('dataset_ready_training_queued',n=2000)
if __name__=='__main__':
    try:main()
    except BaseException as exc:
        status('failed',error=repr(exc));(ROOT/'EXPANSION_FAILED.json').write_text(json.dumps({'error':repr(exc),'utc':datetime.now(timezone.utc).isoformat()}));raise
