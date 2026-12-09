"""Fresh NF4 QLoRA, full method completion supervision, no truncation."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.metadata,json,math,os,time
P=argparse.ArgumentParser();P.add_argument('--out',required=True);P.add_argument('--smoke',action='store_true')
P.add_argument('--probe',action='store_true');P.add_argument('--max-steps',type=int,default=-1)
P.add_argument('--grad-accum',type=int,default=4);P.add_argument('--resume');P.add_argument('--epochs',type=int,default=1)
A=P.parse_args();ROOT=Path(os.environ['KTL_DATA_ROOT']);OUT=Path(A.out);OUT.mkdir(parents=True,exist_ok=True)
RANK=int(os.environ.get('RANK','0'));WORLD=int(os.environ.get('WORLD_SIZE','1'))
from common import params_file
HP = params_file(Path(os.environ['KTL_TRIAL_PARAMETERS']))
from unsloth import FastModel
import torch,numpy as np
from bitsandbytes.nn import Params4bit
from transformers import Trainer,TrainingArguments,TrainerCallback,set_seed

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,o):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(o,ensure_ascii=False,indent=2));tmp.replace(p)
def status(stage,**kw):
    if RANK==0:save(OUT/'status.json',{'stage':stage,'updated_utc':now(),**kw})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

class Data(torch.utils.data.Dataset):
    def __init__(self,split,smoke=False):
        self.rows=json.loads((ROOT/f'data/{split}.index.json').read_text())
        self.tokens=np.memmap(ROOT/f'data/{split}.i32',dtype='<i4',mode='r')
        if smoke:self.rows=sorted(self.rows,key=lambda r:r['length'],reverse=True)[:WORLD*A.grad_accum*max(A.max_steps,1)]
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];ids=self.tokens[r['offset']:r['offset']+r['length']].astype(np.int64).tolist()
        labels=[-100]*len(ids)
        for begin,end in r['label_spans']:labels[begin:end]=ids[begin:end]
        return {'input_ids':ids,'attention_mask':[1]*len(ids),'labels':labels}
def collate(rows):
    assert len(rows)==1
    return {k:torch.tensor([v],dtype=torch.long) for k,v in rows[0].items()}

class Progress(TrainerCallback):
    def on_train_begin(self,args,state,control,**kw):self.t=time.monotonic();status('training',step=state.global_step,total_steps=state.max_steps)
    def on_log(self,args,state,control,logs=None,**kw):
        if not state.is_world_process_zero or not logs:return
        elapsed=time.monotonic()-self.t;step=state.global_step
        r={'utc':now(),'step':step,'total_steps':state.max_steps,'elapsed_sec':round(elapsed,1),
           'eta_sec':round(elapsed/step*(state.max_steps-step),1) if step else None,
           'peak_gpu_mib':round(torch.cuda.max_memory_allocated()/2**20,1),**logs}
        with (OUT/'progress.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
        status('training',**r);print('[PROGRESS] '+json.dumps(r),flush=True)
        for k in ('loss','grad_norm'):
            if k in logs and not math.isfinite(float(logs[k])):raise RuntimeError('Nonfinite '+k)

def main():
    set_seed(42);ready=json.loads((ROOT/'data/READY.json').read_text())
    for split in ('train','val'):
        r=ready['splits'][split]
        assert sha(ROOT/f'data/{split}.i32')==r['tokens_sha256']
        assert sha(ROOT/f'data/{split}.index.json')==r['index_sha256']
    status('loading_model',world_size=WORLD)
    model,processor=FastModel.from_pretrained(model_name='/root/swh_works/models/Qwen3.5-35B-A3B',
        max_seq_length=ready['max_length'],dtype=torch.bfloat16,load_in_4bit=True,load_in_16bit=False,
        full_finetuning=False,device_map={'':int(os.environ.get('LOCAL_RANK','0'))},
        use_gradient_checkpointing='unsloth',local_files_only=True)
    quant=[];unquant_experts=[]
    for name,p in model.named_parameters():
        if isinstance(p,Params4bit) and getattr(p,'quant_state',None) is not None:
            q=p.quant_state;quant.append({'name':name,'shape':list(q.shape),'quant_type':q.quant_type,'nested':q.nested})
        elif '.experts.' in name and p.ndim>=2:unquant_experts.append({'name':name,'shape':list(p.shape),'dtype':str(p.dtype)})
    assert quant,'Not a quantized model'
    # This installation patches bare 3-D MoE parameters; do not silently call BF16 experts NF4.
    assert any('.experts.' in q['name'] for q in quant),'MoE experts were not quantized'
    assert not unquant_experts,unquant_experts[:3]
    model=FastModel.get_peft_model(model,r=16,lora_alpha=32,lora_dropout=0.,bias='none',
        finetune_vision_layers=False,finetune_language_layers=True,
        finetune_attention_modules=True,finetune_mlp_modules=True,
        use_gradient_checkpointing='unsloth',random_state=42)
    tokenizer=getattr(processor,'tokenizer',processor)
    trainable=[{'name':n,'shape':list(p.shape),'n':p.numel()} for n,p in model.named_parameters() if p.requires_grad]
    assert trainable and not any('.visual.' in p['name'] for p in trainable)
    quant_report={'quantized_parameters':quant,'unquantized_experts':unquant_experts,'trainable':trainable,
        'trainable_parameters':sum(p['n'] for p in trainable),'gpu_allocated_mib':torch.cuda.memory_allocated()/2**20,
        'peft_config':model.peft_config['default'].to_dict()}
    # PEFT config contains sets/enums; normalize only this metadata.
    if RANK==0:
        (OUT/'quantization.json').write_text(json.dumps(quant_report,ensure_ascii=False,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x)))
    if A.probe:status('probe_completed',trainable_parameters=quant_report['trainable_parameters']);return
    model.config.use_cache=False
    if getattr(model.config,'text_config',None) is not None:model.config.text_config.use_cache=False
    train=Data('train',A.smoke);val=Data('val')
    assert len(train)==HP['train_examples'] and A.epochs==HP['epochs']
    totalsteps=A.max_steps if A.max_steps>0 else math.ceil(len(train)/(WORLD*A.grad_accum))*A.epochs
    config=dict(output_dir=str(OUT),per_device_train_batch_size=1,per_device_eval_batch_size=1,
        gradient_accumulation_steps=A.grad_accum,num_train_epochs=A.epochs,max_steps=A.max_steps,
        learning_rate=HP['learning_rate'],bf16=True,fp16=False,optim='adamw_8bit',warmup_steps=0 if A.smoke else max(5,round(totalsteps*.05)),
        lr_scheduler_type='cosine',weight_decay=.01,max_grad_norm=1.,
        logging_steps=1 if A.smoke else 5,logging_first_step=True,disable_tqdm=True,
        save_strategy='no',
        eval_strategy='no',remove_unused_columns=False,report_to=[],seed=42,
        dataloader_num_workers=0,ddp_find_unused_parameters=False,gradient_checkpointing=True,
        logging_nan_inf_filter=False)
    if RANK==0:save(OUT/'run_config.json',{'started_utc':now(),'data':ready,'training_arguments':config,
        'world_size':WORLD,'fresh_base':True,'test_used_in_training':False,'smoke':A.smoke,
        'method_completion_supervised_in_full':True,'all_trajectory_assistant_turns_supervised':False,'positive_assistant_turns_only':True,'error_turns_masked':True,'versions':{n:importlib.metadata.version(n) for n in ['torch','transformers','peft','bitsandbytes','unsloth']}})
    trainer=Trainer(model=model,args=TrainingArguments(**config),train_dataset=train,eval_dataset=val,
        data_collator=collate,callbacks=[Progress()])
    result=trainer.train(resume_from_checkpoint=A.resume)
    if A.smoke:status('smoke_completed',step=trainer.state.global_step,metrics=result.metrics,weights_saved=False);return
    assert trainer.state.epoch>=A.epochs-.001,'Incomplete epochs'
    status('saving',step=trainer.state.global_step)
    trainer.save_model(str(OUT/'final_adapter'))
    if RANK==0:tokenizer.save_pretrained(OUT/'final_adapter');trainer.save_state();trainer.save_metrics('train',result.metrics)
    # Validation loss is supplemental, never used as a substitute for held-out tool execution.
    metrics={};status('completed',step=trainer.state.global_step,train_metrics=result.metrics,val_metrics=metrics,
        adapter=str(OUT/'final_adapter'))
if __name__=='__main__':
    try:main()
    except BaseException as e:status('failed',error=repr(e));raise

