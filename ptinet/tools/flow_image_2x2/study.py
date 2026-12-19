"""Contracts and training jobs for the JAAD optical flow by encoder factorial."""
import ast
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/image_use'))
from design import c, CACHE
from report import learning_curve

OUT=ROOT/'reports/jaad_flow_image_2x2'
FOLLOW=ROOT/'reports/proposal2_image_followup/final'
FP16=ROOT/'reports/proposal2_fp16_accuracy'
PARENT='9dd612037bb30f725cc00c87b66ec015425471a5'
D1='jaad_corr_lcf_out15_s0'
FLOW_CONV='flow_conv'
FLOW_MOBILE='flow_mobile'
NOFLOW_CONV='noflow_conv'
NOFLOW_MOBILE='noflow_mobile'
ORDER=(FLOW_CONV,FLOW_MOBILE,NOFLOW_CONV,NOFLOW_MOBILE)
JOBS=[(FLOW_MOBILE,s) for s in range(3)]+[(FLOW_CONV,s) for s in (1,2)]
IDENTITY=['series_index','video_id','dataset_id','start_frame','label','pedestrian_motion','ego_motion']
METRICS=('ADE','FDE','F1','Accuracy','PR_AUC')


def run_name(cell,seed):
    if cell==FLOW_CONV and seed==0:
        return D1
    if cell==NOFLOW_CONV:
        return 'jaad_corr_noflow_out15_s0' if seed==0 else f'jaad_followup_convlstm_oldest_lcf_out15_s{seed}'
    if cell==NOFLOW_MOBILE:
        return f'jaad_followup_mobile_latest_lcf_out15_s{seed}'
    return f'jaad_2x2_{cell}_out15_s{seed}'


def checkpoint(run):
    return c.published_checkpoint(run) if run in c.PUBLISHED_CONFIGS else ROOT/'runs'/run/'model_best0.001_512.pkl'


def historical(run):
    return run==D1 or run==run_name(NOFLOW_CONV,0) or run.startswith('jaad_followup_')


def config(run):
    folder=ROOT/'runs'/run
    if run==D1:
        telemetry=folder/'run_telemetry.json'
        if not telemetry.is_file():return c.published_config(D1)
        saved=json.loads(telemetry.read_text())
        return {**c.cfg(),**saved['config'],'skip_test':saved['skip_test']}
    return json.loads((folder/'launch.json').read_text())['config']


def new_config(cell,seed):
    base=dict(config(run_name(NOFLOW_MOBILE,0) if cell==FLOW_MOBILE else run_name(NOFLOW_CONV,1)))
    for key in ('log_name','out_dir','study_report','study_role','study_title'):
        base.pop(key,None)
    return {**base,'seed':seed,'use_opticalflow':True,'flow_image_factorial':True}


def settings(cfg):
    keys=('batch_size','n_epochs','lr','input','output','stride','skip','image_resize_width','image_resize_height',
          'use_image','use_attribute','hidden_size','loader_shuffle','train_video_fraction','data_dir',
          'lr_scheduler','device','hardtanh_limit')
    return {k:cfg[k] for k in keys}


def signature(rows):
    return dict(N=len(rows),sha256=hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest())


def stored_windows(run,split):
    with (ROOT/'runs'/run/f'jaad_{split}_16_15_16.csv').open() as f:
        return [ast.literal_eval(row['imagefolderpath']) for row in csv.DictReader(f)]


def contract():
    import pandas as pd
    from PIL import Image
    version=c.setup(gpu=False)
    head=c.PROJECT
    import subprocess
    parent=subprocess.check_output(['git','-C',str(head),'rev-parse','HEAD^'],text=True).strip()
    d1_data=FP16/D1
    d1_complete=json.loads((d1_data/'complete.json').read_text())
    assert d1_complete['train_seed']==0 and d1_complete['output']==15 and d1_complete['configured_batch_size']==2
    assert d1_complete['N']==616 and c.sha(checkpoint(D1))==d1_complete['checkpoint_sha256']
    d1_frame=pd.read_csv(d1_data/'windows.csv',float_precision='round_trip')
    prior=pd.read_csv(FOLLOW/'validation_windows.csv',float_precision='round_trip')
    summary=pd.read_csv(FOLLOW/'summary.csv',float_precision='round_trip').set_index('run')
    saved={D1:dict(seed=0,cell=FLOW_CONV,checkpoint_sha256=d1_complete['checkpoint_sha256'],
                   noise_sha256=d1_complete['paired_noise_sha256']['0'])}
    standard=settings(c.cfg())
    for cell in (NOFLOW_CONV,NOFLOW_MOBILE):
        for seed in range(3):
            run=run_name(cell,seed)
            cfg=config(run)
            score=summary.loc[run]
            reference=(ROOT/'reports/proposal2_image_factorial' if seed==0 and cell==NOFLOW_CONV
                       else ROOT/'reports/proposal2_image_followup')/run/'complete.json'
            complete=json.loads(reference.read_text())
            assert settings(cfg)==standard and cfg['seed']==seed and cfg['skip_test'],run
            assert not cfg['use_opticalflow'] and not cfg.get('image_study_crop') and not cfg.get('image_latency_fp16'),run
            mobile=cell==NOFLOW_MOBILE
            assert (cfg.get('image_latency_variant')=='mobile')==mobile,run
            assert bool(cfg.get('image_study_latest'))==mobile and bool(cfg.get('image_latency_latest'))==mobile,run
            assert cfg.get('image_study_frames') in ((5,) if mobile else (None,5)),run
            assert complete['evaluation_seed']==0 and score.N==616 and score.noise_sha256==saved[D1]['noise_sha256'],run
            assert c.sha(checkpoint(run))==score.checkpoint_sha256,run
            pd.testing.assert_frame_equal(d1_frame[IDENTITY],prior[prior.run==run][IDENTITY].reset_index(drop=True))
            saved[run]=dict(seed=seed,cell=cell,checkpoint_sha256=score.checkpoint_sha256,noise_sha256=score.noise_sha256)
    d1_cfg=config(D1)
    assert settings(d1_cfg)==standard and d1_cfg['skip_test'] and d1_cfg['seed']==0 and d1_cfg['use_opticalflow']
    assert not d1_cfg.get('image_latency_variant') and not d1_cfg.get('image_latency_latest')
    windows={}
    paths=set()
    follow_contract=json.loads((FOLLOW/'preflight.json').read_text())
    for split,n in [('train',2006),('val',616)]:
        ds=c.data(c.cfg(),split,images=False,flow=False)
        observed=ds.data.imagefolderpath.tolist()
        assert len(observed)==n
        windows[split]=signature(observed)
        assert windows[split]==follow_contract['windows']['15'][split]
        for run in (D1,run_name(NOFLOW_CONV,0)):
            assert observed==stored_windows(run,split),(run,split)
        paths.update(Path(p.replace('images','opticalflow')) for row in observed for p in row)
    names=sorted(paths)
    missing=[p.name for p in names if not p.is_file()]
    assert not missing,f'Original flow cache missing {len(missing)} train/val PNGs'
    samples=names[::max(1,len(names)//40)]
    for name in samples:
        with Image.open(name) as im:
            assert im.size==(960,540) and im.mode=='RGBA',str(name)
            assert im.getchannel('A').getextrema()==(255,255),str(name)
    data=dict(commit=version,parent=parent,historical_parent=PARENT,reused=saved,windows=windows,flow_frames=len(names),
              flow_sample_format_checked=len(samples),flow_dimensions=[960,540],flow_alpha=255,
              flow_missing=0,test_read=False)
    c.atomic(OUT/'preflight.json',data)
    print('PREFLIGHT_OK',data,flush=True)
    return data


def plan():
    p=json.loads((OUT/'preflight.json').read_text())
    assert p['commit']==c.commit()
    return p


def train(cell,seed):
    run=run_name(cell,seed)
    assert (cell,seed) in JOBS
    prepared=plan()
    spec=importlib.util.spec_from_file_location('shared_train_job',ROOT/'scripts/rawflow/worker.py')
    shared=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared)
    def check(split,data):
        assert signature(data.data.imagefolderpath.tolist())==prepared['windows'][split]
    shared.run(cell,seed,report=OUT,extra_config=new_config(cell,seed),run_name=run,
               validate_windows=check,evaluate_after_training=False)


def evaluate(cell,seed):
    import numpy as np
    import pandas as pd
    import torch
    sys.path.insert(0,str(ROOT/'scripts/fp16_eval'))
    from evaluate import Noise,infer
    run=run_name(cell,seed)
    dest=OUT/run
    commit=c.setup()
    prepared=plan()
    weight=checkpoint(run)
    digest=c.sha(weight)
    if (dest/'complete.json').exists():
        record=json.loads((dest/'complete.json').read_text())
        assert record['checkpoint_sha256']==digest and record['evaluation_commit']==commit
        assert (dest/'windows.csv').is_file()
        return
    cfg=config(run)
    trained=json.loads((ROOT/'runs'/run/'complete.json').read_text())
    assert cfg==trained['config'] and trained['commit_id']==commit and trained['epochs']==22
    data=c.data(cfg)
    assert signature(data.data.imagefolderpath.tolist())==prepared['windows']['val']
    model=c.model(cfg,weight).eval()
    loader=torch.utils.data.DataLoader(data,batch_size=2,shuffle=False,num_workers=8)
    counts=Noise()
    rows=[]
    start=time.monotonic()
    with torch.no_grad():
        for batch in loader:
            inputs=c.inputs(batch)
            target=batch['future_pos'].to('cuda')
            result=infer(model,inputs,counts.sample(0,model,len(target)),inputs['pos'],target)
            out={k:result[k].cpu().numpy() for k in ('ADE','FDE','score','nan','inf')}
            assert not out['nan'].any() and not out['inf'].any() and all(np.isfinite(out[k]).all() for k in ('ADE','FDE','score'))
            for j,label in enumerate(batch['cross_label'].numpy().reshape(-1)):
                row=c.meta(data,len(rows))
                row.pop('rgb_path')
                rows.append({**row,'label':int(label),**{k:float(out[k][j]) for k in ('ADE','FDE','score')}})
    frame=pd.DataFrame(rows)
    assert len(frame)==616 and digest==c.sha(weight)
    noise=counts.digests[0].hexdigest()
    assert noise==prepared['reused'][D1]['noise_sha256']
    dest.mkdir(exist_ok=True)
    frame.to_csv(dest/'windows.csv',index=False,float_format='%.17g')
    c.atomic(dest/'complete.json',dict(**c.metrics(frame),run=run,cell=cell,seed=seed,
          evaluation_seed=0,noise_sha256=noise,checkpoint_sha256=digest,
          training_commit=commit,evaluation_commit=commit,
          training_seconds=trained['elapsed_seconds'],evaluation_seconds=time.monotonic()-start,
          test_read=False))
    print('EVALUATED',run,len(frame),flush=True)
