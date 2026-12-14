"""Train or reevaluate a Part 1 run using the shared VAE noise protocol."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
from design import ROOT, OUT, c, launch, config_fields, reference_windows

def train(row, plan):
    sys.path.insert(0,str(ROOT/'scripts/rawflow'))
    from worker import run

    def verify(split, data):
        assert data.data.imagefolderpath.tolist() == reference_windows(row['setting'],split)
        if split=='train' and row['setting']=='small':
            assert [Path(x).stem for x in data.source_files] == plan['train_video_ids']

    run(row['cell'],row['seed'],report=OUT,study_step='imagefactorial',
        extra_config=config_fields(row['setting'],row['cell'],row['seed']),
        validate_windows=verify,expected_val=616,evaluate_after_training=False,run_name=row['run'])

def evaluate(row, plan):
    # Reuse the exact single-precision pass from the FP16 comparison.
    sys.path.insert(0,str(ROOT/'scripts/fp16_eval'))
    from evaluate import Noise,infer
    import torch
    import pandas as pd
    started=time.monotonic()
    version=c.setup()
    assert version==plan['commit_id']
    run = row['run']
    cfg = launch(run)['config']
    cp = ROOT/'runs'/run/'model_best0.001_512.pkl'
    fingerprint=c.sha(cp)
    if row['reused']:
        assert fingerprint == row['checkpoint_sha256']
    torch.manual_seed(0)
    data=c.data(cfg)
    assert len(data)==616
    assert data.data.imagefolderpath.tolist() == reference_windows(row['setting'],'val')
    loader=torch.utils.data.DataLoader(data,batch_size=2,num_workers=8,shuffle=False,drop_last=False)
    model=c.model(cfg,cp).eval()
    noise=Noise()
    records=[]
    with torch.no_grad():
        for step, batch in enumerate(loader):
            t=c.inputs(batch)
            future=batch['future_pos'].to('cuda')
            output=infer(model,t,noise.sample(0,model,len(future)),t['pos'],future)
            got={k:output[k].cpu().numpy() for k in ['ADE','FDE','score','nan','inf']}
            labels=batch['cross_label'].numpy().reshape(-1)
            for i,label in enumerate(labels):
                metadata=c.meta(data,len(records))
                metadata.pop('rgb_path')
                values={k:data[i].item() for k,data in got.items()}
                assert not (values['nan'] or values['inf'])
                records.append({**metadata,**values,'label':int(label)})
            if (step+1)%100==0:
                print(run,'validation',len(records),'/',len(data),flush=True)
    assert len(records)==616 and c.sha(cp)==fingerprint and version==c.commit()
    dest=OUT/run
    dest.mkdir(exist_ok=True)
    frame=pd.DataFrame(records)
    frame.to_csv(dest/'windows.csv',index=False,float_format='%.17g')
    complete=json.loads((cp.parent/'complete.json').read_text())
    info={**row,**c.metrics(frame),'training_commit':launch(run)['commit_id'],
          'evaluation_commit':version,'checkpoint_sha256':fingerprint,
          'N':len(records),'evaluation_seed':0,'noise_sha256':noise.digests[0].hexdigest(),
          'training_seconds':complete['elapsed_seconds'],'evaluation_seconds':time.monotonic()-started}
    c.atomic(dest/'complete.json',info)
    print('EVAL COMPLETE',run,info['ADE'],info['FDE'],flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('operation',choices=['train','evaluate'])
    parser.add_argument('run')
    args=parser.parse_args()
    plan=json.loads((OUT/'plan.json').read_text())
    row=next(r for r in plan['models'] if r['run']==args.run)
    if args.operation=='train':
        assert not row['reused']
        train(row,plan)
    else:
        evaluate(row,plan)

if __name__=='__main__':
    main()
