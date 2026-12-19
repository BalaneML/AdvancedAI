"""One locked test evaluation of the 18 validation-selected JAAD checkpoints."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import runpy
import sqlite3
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'flow_image_horizons'))
from horizons import (c,ROOT,FLOW_ROOT,IMAGE_ROOT,FLOW_CONV,NOFLOW_MOBILE,IDENTITY,METRICS,
                      checkpoint,read,cache_path,expected_noise,validation_identity,flow_state,window_signature,
                      OUT as VALIDATION,PART1)

PARENT='482a7705e4dcc71af5287bac3972b3946fa4bc2b'
OUT=ROOT/'reports/jaad_final_test'
SCOPE=(15,30,45)
CELLS=(FLOW_CONV,NOFLOW_MOBILE)


def setup(gpu=False):
    # This entry point is the only addition that explicitly authorizes JAAD's test split.
    os.environ['TORCH_HOME']=str(ROOT/'downloads/torch_hub')
    os.environ['MPLCONFIGDIR']=str(OUT/'.matplotlib_cache')
    sys.path.insert(0,str(c.PROJECT))
    import torch
    torch.set_num_threads(1)
    if gpu:
        runpy.run_path(str(ROOT/'scripts/gpu_guard.py'))
        assert torch.cuda.is_available() and '9070 XT' in torch.cuda.get_device_name(0)
    version=c.commit()
    parent=subprocess.check_output(['git','-C',str(c.PROJECT),'rev-parse','HEAD^'],text=True).strip()
    assert parent==PARENT
    return version


def data(record,metadata=False):
    cfg=dict(record['config'])
    assert cfg['dataset']=='jaad' and Path(cfg['data_dir']).resolve()==ROOT/'data/JAAD/PN_ego'
    # Preprocessed RGB caches were built on train/val. Use the identical resize on demand.
    if cfg.get('image_study_frames') is not None:
        cfg['image_study_cache']=None
    ds=c.data(cfg,'test',images=False if metadata else None,flow=False if metadata else None)
    return ds


def preflight():
    import pandas as pd
    version=setup()
    reference=VALIDATION/'part2'
    assert read(VALIDATION/'status.json')['state']=='complete'
    settings=read(reference/'run_settings.json')
    summary=pd.read_csv(reference/'summary.csv',float_precision='round_trip')
    epochs=pd.read_csv(reference/'epoch_curves.csv')
    assert len(settings)==len(summary)==18 and len(epochs)==18*22
    records=[]
    checks=set()
    for row in sorted(settings,key=lambda x:(x['output'],x['seed'],CELLS.index(x['cell']))):
        run=row['run']
        cell=row['cell']
        cfg=row['config']
        assert cfg['output']==row['output'] and cfg['seed']==row['seed']
        assert cfg['dataset']=='jaad' and cfg['train_video_fraction']==1. and cfg['skip_test']
        assert cfg['use_attribute'] and cfg['use_image'] and cfg['use_opticalflow']==(cell==FLOW_CONV)
        assert cfg['input']==16 and cfg['skip']==1 and cfg['stride']==16 and cfg['batch_size']==2
        assert (cfg['image_resize_width'],cfg['image_resize_height'])==(240,426)
        assert not cfg.get('raw_flow') and cfg.get('flow_png_root') is None
        assert not cfg.get('image_latency_fp16') and not cfg.get('image_study_crop')
        assert bool(cfg.get('image_latency_latest'))==(cell==NOFLOW_MOBILE)
        assert bool(cfg.get('image_study_latest'))==(cell==NOFLOW_MOBILE)
        assert (cfg.get('image_latency_variant')=='mobile')==(cell==NOFLOW_MOBILE)
        assert cfg.get('image_study_frames') in ((5,) if cell==NOFLOW_MOBILE else (None,5))
        chosen=epochs[(epochs.run==run)&epochs.is_best_checkpoint]
        assert len(chosen)==1
        score=summary[summary.run==run].iloc[0]
        assert score.checkpoint_sha256==row['checkpoint_sha256']==c.diag.sha(checkpoint(run))
        checks.add((cell,row['output'],row['seed']))
        records.append({**row,'best_epoch':int(chosen.epoch.iloc[0])})
    assert checks=={(c,o,s) for o in SCOPE for c in CELLS for s in range(3)}
    required={}
    window={}
    for out in SCOPE:
        record=next(r for r in records if r['output']==out)
        ds=data(record,metadata=True)
        rows=ds.data.imagefolderpath.tolist()
        ids=validation_identity(ds)
        assert len(rows)>0 and not ids[IDENTITY].duplicated().any()
        val=pd.read_csv(reference/'validation_windows.csv',usecols=['output','video_id','dataset_id','start_frame'])
        assert set(zip(ids.video_id,ids.dataset_id,ids.start_frame)).isdisjoint(
                   zip(val[val.output==out].video_id,val[val.output==out].dataset_id,val[val.output==out].start_frame))
        required[out]={cache_path(path) for row in rows for path in row}
        window[out]={**window_signature(rows),'noise_sha256':expected_noise(len(rows),record['config']['hidden_size'])}
        ids.to_csv(OUT/f'window_identity_out{out}.csv',index=False)
    paths=sorted(set.union(*required.values()))
    with ThreadPoolExecutor(max_workers=8) as pool:
        states=dict(zip(paths,pool.map(flow_state,paths)))
    settings=read(ROOT/'logs/flow_settings.json')
    raft_sha=c.sha(ROOT/'RAFT/models/raft-things.pth')
    assert raft_sha==read(PART1/'latency_protocol.json')['raft_checkpoint_sha256']
    prepared=dict(commit=version,parent=PARENT,records=records,windows=window,
                  flow=dict(required_unique=len(paths),by_output={o:dict(required=len(ps),
                       missing=sum(states[x]=='missing' for x in ps),invalid=sum(states[x]=='invalid' for x in ps))
                       for o,ps in required.items()},
                       pending=[str(p.relative_to(FLOW_ROOT)) for p,s in states.items() if s!='available'],
                       raft_checkpoint_sha256=raft_sha,settings=settings))
    c.atomic(OUT/'plan.json',prepared)
    print('LOCKED',len(records),'test windows',window,'cache',len(paths),'pending',len(prepared['flow']['pending']),flush=True)


def plan():
    prepared=read(OUT/'plan.json')
    assert c.commit()==prepared['commit']
    return prepared


def fill_cache():
    prepared=plan()
    flow=prepared['flow']
    dest=OUT/'flow_completion.json'
    if dest.exists():
        assert read(dest)['commit']==prepared['commit']
        return
    start=time.monotonic()
    pending=flow['pending']
    finished=[key for key in pending if flow_state(FLOW_ROOT/key)=='available']
    tasks=[]
    if len(finished)!=len(pending):
        setup(gpu=True)
        sys.path.insert(0,str(ROOT/'scripts'))
        import compute_flow as raft
        assert raft.SETTINGS==flow['settings']
        assert c.sha(ROOT/'RAFT/models/raft-things.pth')==flow['raft_checkpoint_sha256']
        raft.cv2.setNumThreads(1)
        sizes={}
        for key in pending:
            target=FLOW_ROOT/key
            if flow_state(target)=='available':
                continue
            first=IMAGE_ROOT/key
            video=first.parent.name
            if video not in sizes:
                sizes[video]=int(ET.parse(ROOT/'data/JAAD/annotations'/f'{video}.xml').find('./meta/task/size').text)
            i=int(first.stem)
            a,b=((first,first.with_name(f'{i+1:05d}.png')) if i+1<sizes[video] else
                 (first.with_name(f'{i-1:05d}.png'),first))
            assert a.is_file() and b.is_file()
            if target.exists():
                target.rename(target.with_suffix(f'.incompatible_{time.time_ns()}'))
            tasks.append((a,b,target))
        infer,palette=raft.load_model()
        raft.calculate(tasks,infer,palette,'jaad_final_test')
        assert all(flow_state(t[2])=='available' for t in tasks)
    info={**flow,'commit':prepared['commit'],'computed':len(tasks)+len(finished),
          'computed_now':len(tasks),'computed_in_earlier_attempt':len(finished),
          'seconds':time.monotonic()-start if pending else 0.}
    c.atomic(dest,info)
    print('FLOW_READY',info['computed'],info['seconds'],flush=True)


def evaluate(run):
    import json
    import numpy as np
    import pandas as pd
    import torch
    version=setup(gpu=True)
    prepared=plan()
    record=next(r for r in prepared['records'] if r['run']==run)
    folder=OUT/run
    folder.mkdir(exist_ok=True)
    assert c.diag.sha(checkpoint(run))==record['checkpoint_sha256']
    if (folder/'complete.json').exists():
        done=read(folder/'complete.json')
        assert done['evaluation_commit']==version and done['checkpoint_sha256']==record['checkpoint_sha256']
        return
    output=record['output']
    window=prepared['windows'][str(output)]
    dataset=data(record)
    assert all(window[k]==v for k,v in window_signature(dataset.data.imagefolderpath.tolist()).items())
    ids=pd.read_csv(OUT/f'window_identity_out{output}.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(ids[IDENTITY],validation_identity(dataset))
    sys.path.insert(0,str(ROOT/'scripts/fp16_eval'))
    from evaluate import Noise,infer
    torch.manual_seed(0)
    model=c.model(record['config'],checkpoint(run)).eval()
    noise=Noise()
    started=time.monotonic()
    with sqlite3.connect(folder/'one_pass.sqlite3') as journal:
        journal.execute('CREATE TABLE IF NOT EXISTS batches (idx INTEGER PRIMARY KEY, result TEXT)')
        stored=journal.execute('SELECT idx,result FROM batches ORDER BY idx').fetchall()
        if any(payload is None for _,payload in stored):
            raise RuntimeError(f'{run} has an unfinished batch marker; inspect before any further evaluation')
        assert [i for i,_ in stored]==list(range(len(stored)))
        rows=[r for _,payload in stored for r in json.loads(payload)]
        offset=len(rows)
        assert offset==min(2*len(stored),len(dataset))
        for i in range(len(stored)):
            noise.sample(0,model,min(2,len(dataset)-2*i))
        subset=torch.utils.data.Subset(dataset,range(offset,len(dataset)))
        loader=torch.utils.data.DataLoader(subset,batch_size=2,num_workers=8 if len(subset) else 0,
                                           shuffle=False,drop_last=False)
        with torch.no_grad():
            for i,batch in enumerate(loader,start=len(stored)):
                target=batch['future_pos'].to('cuda')
                inputs=c.inputs(batch)
                for j,label in enumerate(batch['cross_label'].numpy().reshape(-1)):
                    assert int(label)==ids.label.iloc[len(rows)+j]
                draw=noise.sample(0,model,len(target))
                with journal:
                    journal.execute('INSERT INTO batches VALUES (?,NULL)',(i,))
                result=infer(model,inputs,draw,inputs['pos'],target)
                values={k:result[k].cpu().numpy() for k in ('ADE','FDE','score','nan','inf')}
                new=[]
                for j in range(len(target)):
                    bad=bool(values['nan'][j] or values['inf'][j])
                    validity={k:float(values[k][j]) if np.isfinite(values[k][j]) else None for k in ('ADE','FDE','score')}
                    new.append(dict(**ids.iloc[len(rows)+j].to_dict(),**validity,nonfinite=bad))
                with journal:
                    journal.execute('UPDATE batches SET result=? WHERE idx=?',(json.dumps(new,allow_nan=False),i))
                rows.extend(new)
                if (i+1)%50==0:
                    c.atomic(OUT/'evaluation_progress.json',dict(run=run,completed=len(rows),total=len(dataset),updated_at=c.now()))
    assert len(rows)==len(dataset) and noise.digests[0].hexdigest()==window['noise_sha256']
    frame=pd.DataFrame(rows)
    frame.to_csv(folder/'windows.csv',index=False,float_format='%.17g')
    valid=frame.loc[~frame.nonfinite&frame[['ADE','FDE','score']].notna().all(axis=1)]
    metrics=c.metrics(valid) if len(valid) else {k:None for k in METRICS}
    c.atomic(folder/'complete.json',dict(**metrics,run=run,seed=record['seed'],cell=record['cell'],
             output=output,N=len(frame),valid_N=len(valid),best_epoch=record['best_epoch'],
             checkpoint_sha256=record['checkpoint_sha256'],evaluation_commit=version,evaluation_seed=0,
             noise_sha256=window['noise_sha256'],last_evaluation_segment_seconds=time.monotonic()-started))
    print('EVALUATED',run,'windows',len(frame),'finite',len(valid),flush=True)
