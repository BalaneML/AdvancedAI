"""JAAD Part 2 inputs, cache contract and shared-noise evaluation."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'flow_image_2x2'))
from study import (ROOT, PARENT as PREVIOUS_IMAGE_COMMIT, FOLLOW, IDENTITY, METRICS,
                   c, config as prior_config, run_name as prior_run, FLOW_CONV, NOFLOW_MOBILE,
                   signature as window_signature, learning_curve)

PARENT = '3278a2d7cfd218b20e87f84f5dc6c111d8398c69'
OUT = ROOT/'reports/jaad_flow_image_horizons'
PART1 = ROOT/'reports/jaad_flow_image_2x2/part1'
FLOW_ROOT = ROOT/'data/JAAD/opticalflow'
IMAGE_ROOT = ROOT/'data/JAAD/images'
HORIZONS = {45: (1773,531), 30: (1887,571)}
JOBS = [(out,seed) for out in HORIZONS for seed in range(3)]
GUARD = {'diverging_loss_factor':5., 'diverging_epochs':3,
         'minimum_epoch_for_peer_check':15, 'peer_ade_factor':1.5, 'peer_epochs':5}


def read(path):
    return json.loads(path.read_text())


def name(output, seed, mobile=False):
    return (f'jaad_followup_mobile_latest_lcf_out{output}_s{seed}' if mobile
            else f'jaad_part2_flow_conv_out{output}_s{seed}')


def run_path(run):
    return ROOT/'runs'/run


def checkpoint(run):
    return run_path(run)/'model_best0.001_512.pkl'


def config(run):
    return read(run_path(run)/'launch.json')['config']


def original_config(output,seed):
    cfg = config(prior_run(FLOW_CONV,1))
    for key in ('log_name','study_report','study_role','study_title','out_dir'):
        cfg.pop(key,None)
    return dict(**{**cfg,'output':output,'seed':seed,'flow_image_factorial':False,
                   'jaad_horizon_study':True})


def cache_path(frame):
    return FLOW_ROOT/Path(frame).relative_to(IMAGE_ROOT)


def expected_noise(n,width):
    # Four LCF-on VAE RNG streams, in the order used by the existing evaluator.
    import torch
    generators=[torch.Generator(device='cpu').manual_seed(i) for i in range(4)]
    digest=hashlib.sha256()
    for i in range(0,n,2):
        for rng in generators:
            samples=torch.randn((min(2,n-i),width),generator=rng,dtype=torch.float32)
            digest.update(samples.numpy().tobytes())
    return digest.hexdigest()


def validation_identity(data):
    import pandas as pd
    rows=[]
    for index,label in enumerate(data.data.label):
        row=c.meta(data,index)
        rows.append(dict(**row,label=int(label)))
    return pd.DataFrame(rows)[IDENTITY]


def flow_state(path):
    from PIL import Image
    if not path.is_file():
        return 'missing'
    try:
        with Image.open(path) as image:
            if image.size==(960,540) and image.mode=='RGBA' and image.format=='PNG':
                return 'available'
    except (OSError,ValueError):
        pass
    return 'invalid'


def preflight():
    import numpy as np
    import pandas as pd
    version=c.setup(gpu=False)
    parent=subprocess.check_output(['git','-C',str(c.PROJECT),'rev-parse','HEAD^'],text=True).strip()
    previous=read(FOLLOW/'preflight.json')['windows']
    assert read(PART1/'preflight.json')['commit'] in (PARENT,version)
    assert read(PART1.parent/'status.json')['state']=='awaiting_part_2'
    reference=prior_config(prior_run(FLOW_CONV,1))
    windows, records, required = {}, {}, {}
    original_times={}
    for output,counts in HORIZONS.items():
        windows[output]={}
        required[output]=set()
        orig=original_config(output,0)
        assert orig['use_image'] and orig['use_attribute'] and orig['use_opticalflow']
        assert orig['image_study_frames']==5 and not orig['image_study_latest']
        for split,n in zip(('train','val'),counts):
            dataset=c.data(orig,split,images=False,flow=False)
            observed=dataset.data.imagefolderpath.tolist()
            windows[output][split]=window_signature(observed)
            assert len(observed)==n and windows[output][split]==previous[str(output)][split]
            required[output].update(cache_path(path) for row in observed for path in row)
            if split=='val':
                identity=validation_identity(dataset)
        digest=expected_noise(counts[1],reference['hidden_size'])
        original_times[output]=digest
        for seed in range(3):
            run=name(output,seed,True)
            cfg=config(run)
            base=prior_config(prior_run(NOFLOW_MOBILE,seed))
            ignore={'output','log_name','image_study_cache'}
            changes=[key for key in sorted(set(cfg)|set(base)) if key not in ignore and cfg.get(key)!=base.get(key)]
            assert not changes,(run,'training config mismatch',changes)
            assert cfg['output']==output and cfg['seed']==seed
            assert cfg['image_study_cache']==str(ROOT/'data/JAAD/image_followup_views')
            training=read(run_path(run)/'complete.json')
            assert training['epochs']==22 and training['config']==cfg and training['test_read'] is False
            assert training['commit_id']==PREVIOUS_IMAGE_COMMIT
            weight=c.sha(checkpoint(run))
            stored=FOLLOW.parent/run
            result=read(stored/'complete.json')
            assert result['checkpoint_sha256']==weight and result['training_commit']==training['commit_id']
            frame=pd.read_csv(stored/'windows.csv',float_precision='round_trip')
            ready=(result.get('evaluation_seed')==0 and result.get('noise_sha256')==digest
                   and result.get('test_read') is False and result.get('N')==len(identity)
                   and all(key in frame for key in (*IDENTITY,'ADE','FDE','score'))
                   and frame[IDENTITY].equals(identity) and np.isfinite(frame[['ADE','FDE','score']]).all().all())
            records[run]=dict(output=output,seed=seed,checkpoint_sha256=weight,training_reused=True,
                             evaluation_reused=bool(ready),noise_sha256=digest,N=counts[1])
    unique=sorted(set.union(*required.values()))
    with ThreadPoolExecutor(max_workers=8) as pool:
        states=dict(zip(unique,pool.map(flow_state,unique)))
    targets=[str(k.relative_to(FLOW_ROOT)) for k,state in states.items() if state!='available']
    cfg=read(ROOT/'logs/flow_settings.json')
    raft_sha=c.sha(ROOT/'third_party/RAFT/models/raft-things.pth')
    assert raft_sha==read(PART1/'latency_protocol.json')['raft_checkpoint_sha256']
    prepared=dict(commit=version,parent=parent,historical_parent=PARENT,windows=windows,reused=records,
                  noise_sha256=original_times,
                  flow=dict(unique_targets=len(unique),by_output={o:dict(required=len(paths),
                       missing=sum(states[k]=='missing' for k in paths),invalid=sum(states[k]=='invalid' for k in paths))
                       for o,paths in required.items()},missing_targets=targets,raft_checkpoint_sha256=raft_sha,settings=cfg),
                  anomaly_guard=GUARD,test_read=False)
    c.atomic(OUT/'preflight.json',prepared)
    print('PREFLIGHT_OK',windows,'cache',len(unique),'needs generation',len(targets),
          'existing MobileNet evaluations reused',sum(row['evaluation_reused'] for row in records.values()),flush=True)
    return prepared


def plan():
    prepared=read(OUT/'preflight.json')
    assert prepared['commit']==c.commit()
    return prepared


def fill_cache():
    prepared=plan()
    spec=prepared['flow']
    pending=spec['missing_targets']
    old=OUT/'flow_completion.json'
    if old.exists():
        assert read(old)['commit']==prepared['commit'] and all(flow_state(FLOW_ROOT/p)=='available' for p in pending)
        return
    started=time.monotonic()
    completed=sum(flow_state(FLOW_ROOT/key)=='available' for key in pending)
    generated=0
    if len(pending)>completed:
        c.setup()
        sys.path.insert(0,str(ROOT/'scripts'))
        import compute_flow as raft
        assert raft.SETTINGS==spec['settings']
        assert c.sha(ROOT/'third_party/RAFT/models/raft-things.pth')==spec['raft_checkpoint_sha256']
        raft.cv2.setNumThreads(1)
        sizes={}
        tasks=[]
        for relative in pending:
            target=FLOW_ROOT/relative
            if flow_state(target)=='available':
                continue
            source=IMAGE_ROOT/relative
            vid=source.parent.name
            if vid not in sizes:
                sizes[vid]=int(ET.parse(ROOT/'data/JAAD/annotations'/f'{vid}.xml').find('./meta/task/size').text)
            i=int(source.stem)
            a,b=((source,source.with_name(f'{i+1:05d}.png')) if i+1<sizes[vid] else
                 (source.with_name(f'{i-1:05d}.png'), source))
            assert a.is_file() and b.is_file(),(a,b)
            if target.exists():
                target.rename(target.with_suffix(f'.incompatible_{time.time_ns()}'))
            tasks.append((a,b,target))
        infer, palette=raft.load_model()
        raft.calculate(tasks,infer,palette,'jaad_part2')
        generated=len(tasks)
    assert all(flow_state(FLOW_ROOT/p)=='available' for p in pending)
    rec=dict(commit=prepared['commit'],required_unique=spec['unique_targets'],initial_missing_or_invalid=len(pending),
             computed_now=generated,computed_previous_attempt=completed,computed_total=generated+completed,
             elapsed_seconds=time.monotonic()-started if pending else 0.0,targets=pending,by_output=spec['by_output'],
             raft_checkpoint_sha256=spec['raft_checkpoint_sha256'],settings=spec['settings'])
    c.atomic(old,rec)
    print('FLOW_CACHE_READY',rec,flush=True)


def validate_windows(data,output,split,prepared):
    assert window_signature(data.data.imagefolderpath.tolist())==prepared['windows'][str(output)][split]


def evaluation(output,seed,mobile=False):
    import numpy as np
    import pandas as pd
    import torch
    version=c.setup()
    prepared=plan()
    run=name(output,seed,mobile)
    launch=read(run_path(run)/'launch.json')
    cfg=launch['config']
    training=read(run_path(run)/'complete.json')
    weight=c.sha(checkpoint(run))
    assert training['epochs']==22 and cfg==training['config'] and training['test_read'] is False
    assert cfg['use_attribute'] and cfg['use_opticalflow']!=mobile
    base=prepared['reused'].get(run)
    if mobile:
        assert weight==base['checkpoint_sha256'] and not base['evaluation_reused']
    else:
        assert launch['commit_id']==training['commit_id']==version
    dest=OUT/run
    if (dest/'complete.json').exists():
        record=read(dest/'complete.json')
        assert record['evaluation_commit']==version and record['checkpoint_sha256']==weight and (dest/'windows.csv').exists()
        return
    data=c.data(cfg)
    validate_windows(data,output,'val',prepared)
    loader=torch.utils.data.DataLoader(data,batch_size=2,num_workers=8,shuffle=False,drop_last=False)
    sys.path.insert(0,str(ROOT/'scripts/fp16_eval'))
    from evaluate import Noise,infer
    noise=Noise()
    torch.manual_seed(0)
    model=c.model(cfg,checkpoint(run)).eval()
    rows=[]
    start=time.monotonic()
    with torch.no_grad():
        for i,batch in enumerate(loader):
            inputs=c.inputs(batch)
            truth=batch['future_pos'].to('cuda')
            result=infer(model,inputs,noise.sample(0,model,len(truth)),inputs['pos'],truth)
            values={k:result[k].cpu().numpy() for k in ('ADE','FDE','score','nan','inf')}
            assert not values['nan'].any() and not values['inf'].any(),(run,'non-finite output')
            assert all(np.isfinite(values[k]).all() for k in ('ADE','FDE','score'))
            for j,label in enumerate(batch['cross_label'].numpy().reshape(-1)):
                row=c.meta(data,len(rows))
                row.pop('rgb_path')
                rows.append(dict(**row,label=int(label),**{k:float(values[k][j]) for k in ('ADE','FDE','score')}))
            if (i+1)%100==0:
                print(run,'evaluated',len(rows),'/',len(data),flush=True)
    digest=noise.digests[0].hexdigest()
    assert digest==prepared['noise_sha256'][str(output)]
    frame=pd.DataFrame(rows)
    pd.testing.assert_frame_equal(frame[IDENTITY],validation_identity(data))
    assert c.sha(checkpoint(run))==weight
    dest.mkdir(exist_ok=True)
    frame.to_csv(dest/'windows.csv',index=False,float_format='%.17g')
    c.atomic(dest/'complete.json',dict(**c.metrics(frame),run=run,seed=seed,output=output,N=len(frame),
             training_commit=launch['commit_id'],evaluation_commit=version,checkpoint_sha256=weight,
             noise_sha256=digest,evaluation_seed=0,test_read=False,
             training_seconds=training['elapsed_seconds'],evaluation_seconds=time.monotonic()-start))
    print('EVALUATED',run,len(frame),flush=True)
