"""Train one authorized group or evaluate it with the fixed-seed protocol."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode=True
from design import ROOT,OUT,ACTIVE,cfg,name,prior_windows,c

def training(group,seed,run):
    sys.path.insert(0,str(ROOT/'scripts/rawflow'))
    from worker import run as train_run

    def verify(split,data):
        assert data.data.imagefolderpath.tolist()==prior_windows(split)
        assert len(data)==(2006 if split=='train' else 616)
    options=cfg(group)
    options['seed']=seed
    for k in ('log_name','study_report','study_role','study_title','out_dir'):
        options.pop(k,None)
    train_run(f'group{group}',seed,report=OUT,extra_config=options,run_name=run,
              validate_windows=verify,evaluate_after_training=False)

def evaluation(group,seed,run):
    sys.path.insert(0,str(ROOT/'scripts/fp16_eval'))
    from evaluate import Noise,infer
    import numpy as np
    import pandas as pd
    import torch

    version=c.setup()
    root=ROOT/'runs'/run
    metadata=json.loads((root/'launch.json').read_text())
    training=json.loads((root/'complete.json').read_text())
    options=metadata['config']
    assert metadata['commit_id']==version==training['commit_id']
    assert options['seed']==seed and not options['use_opticalflow'] and not options['use_attribute']
    weight=root/f"model_best{options['lr']}_{options['hidden_size']}.pkl"
    fingerprint=c.sha(weight)
    torch.manual_seed(0)
    data=c.data(options)
    assert len(data)==616 and data.data.imagefolderpath.tolist()==prior_windows('val')
    loader=torch.utils.data.DataLoader(data,batch_size=2,num_workers=8,shuffle=False,drop_last=False)
    model=c.model(options,weight).eval()
    noise=Noise()
    rows=[]
    started=time.monotonic()
    with torch.no_grad():
        for i,b in enumerate(loader):
            inputs=c.inputs(b)
            assert inputs['image'].shape[1]==5
            truth=b['future_pos'].to('cuda')
            result=infer(model,inputs,noise.sample(0,model,len(truth)),inputs['pos'],truth)
            values={k:result[k].cpu().numpy() for k in ('ADE','FDE','score','nan','inf')}
            assert not values['nan'].any() and not values['inf'].any() and np.isfinite(values['ADE']).all()
            for j,label in enumerate(b['cross_label'].numpy().reshape(-1)):
                row=c.meta(data,len(rows))
                row.pop('rgb_path')
                rows.append({**row,'label':int(label),**{k:values[k][j].item() for k in ('ADE','FDE','score')}})
            if (i+1)%100==0:
                print(run,len(rows),'/ 616',flush=True)
    assert len(rows)==616 and c.sha(weight)==fingerprint
    dest=OUT/run
    dest.mkdir(exist_ok=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(dest/'windows.csv',index=False,float_format='%.17g')
    c.atomic(dest/'complete.json',dict(group=group,seed=seed,run=run,N=616,**c.metrics(frame),reused=False,
       commit_id=version,checkpoint_sha256=fingerprint,train_started_at=training['started_at'],
       train_finished_at=training['finished_at'],training_seconds=training['elapsed_seconds'],
       evaluation_seconds=time.monotonic()-started,evaluation_seed=0,noise_sha256=noise.digests[0].hexdigest()))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',choices=['train','evaluate'])
    p.add_argument('group',type=int,choices=ACTIVE)
    p.add_argument('seed',type=int,choices=(0,1,2))
    args=p.parse_args()
    plan=json.loads((OUT/'plan.json').read_text())
    assert args.group in plan['active_groups'] and c.commit()==plan['commit_id']
    (training if args.step=='train' else evaluation)(args.group,args.seed,name(args.group,args.seed))
