"""Part 1 observation design and provenance for the no-flow image/LCF comparison."""
import ast
import csv
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/flow_study'))
import common as c

OUT = ROOT/'reports/proposal2_image_factorial'
BASE = '8f34b5ef68ff179889d9c6070a22eafc216dea64'
FULL = 'jaad_corr_noflow_out15_s0'
SMALL_REFERENCE = 'jaad_small_trajectory_flow_out15_s0'
FACTORS = {'trajectory': (False,False), 'image':(True,False), 'lcf':(False,True),
           'image_lcf':(True,True)}
LEGACY_TRAJECTORY = {0:'jaad_small_trajectory_out15_s0',
                     1:'jaad_small_trajectory_out15_s1_step10',
                     2:'jaad_small_trajectory_out15_s2_step10'}

def launch(run):
    return json.loads((ROOT/'runs'/run/'launch.json').read_text())

def name(setting,cell,seed):
    return f'jaad_{setting}_{cell}_out15_s{seed}_imagefactorial'

def planned(include_extra_full=False):
    for seed in range(3):
        for setting,cell in (('small','trajectory'),('small','image_lcf'),('small','image'),
                             ('small','lcf'),('full','trajectory'),('full','lcf'),('full','image_lcf')):
            legacy = None
            if setting == 'small' and cell == 'trajectory':
                legacy = LEGACY_TRAJECTORY[seed]
            if setting == 'small' and cell == 'image_lcf':
                legacy = f'jaad_small_image_noflow_out15_s{seed}_fp16accuracy'
            if setting == 'full' and cell == 'image_lcf':
                if seed == 0:
                    legacy = FULL
                elif not include_extra_full:
                    continue
            yield dict(setting=setting,cell=cell,seed=seed,run=legacy or name(setting,cell,seed),
                       reused=legacy is not None)

def config_fields(setting,cell,seed):
    base = dict(launch(FULL if setting=='full' else SMALL_REFERENCE)['config'])
    image,lcf = FACTORS[cell]
    base.update(seed=seed,use_image=image,use_attribute=lcf,use_opticalflow=False,skip_test=True,
                part1_image_factorial=True)
    for key in ('log_name','out_dir','study_report','study_role','study_title'):
        base.pop(key,None)
    return base

def reference_windows(setting,split):
    run=FULL if setting=='full' else SMALL_REFERENCE
    with (ROOT/'runs'/run/f'jaad_{split}_16_15_16.csv').open() as stream:
        return [ast.literal_eval(row['imagefolderpath']) for row in csv.DictReader(stream)]

def main():
    version=c.setup(gpu=False)
    parent=subprocess.check_output(['git','-C',str(c.PROJECT),'rev-parse','HEAD^'],text=True).strip()
    measured=float(json.loads((ROOT/'runs'/FULL/'complete.json').read_text())['elapsed_seconds'])
    n_seconds=2*measured
    include=n_seconds<=12*3600
    rows=list(planned(include))
    assert len(rows)==(21 if include else 19)
    video_ids=json.loads((c.OUT/'step1_prepare/small_train_videos.json').read_text())
    for setting in ('small','full'):
        cfg=config_fields(setting,'trajectory',0)
        assert cfg['train_video_fraction']==(.25 if setting=='small' else 1.)
        assert (cfg['image_resize_width'],cfg['image_resize_height'])==((120,213) if setting=='small' else (240,426))
        assert cfg['input']==16 and cfg['output']==15 and cfg['batch_size']==2 and cfg['n_epochs']==22 and cfg['lr']==.001
        for split in ('train','val'):
            dataset=c.data(cfg,split)
            reference=reference_windows(setting,split)
            assert reference==dataset.data.imagefolderpath.tolist()
            assert len(reference)==(616 if split=='val' else (353 if setting=='small' else 2006))
            if split=='train' and setting=='small':
                assert [Path(f).stem for f in dataset.source_files]==video_ids and len(video_ids)==61
    configs_to_check=('input','output','stride','skip','batch_size','n_epochs','lr','loader_workers',
                      'dataset','train_video_fraction','image_resize_width','image_resize_height','image_network',
                      'use_image','use_attribute','use_opticalflow','seed','from_file','pin_memory','skip_test')
    for row in rows:
        if row['reused']:
            meta=launch(row['run'])
            expected=config_fields(row['setting'],row['cell'],row['seed'])
            assert all(meta['config'][k]==expected[k] for k in configs_to_check),row
            cp=ROOT/'runs'/row['run']/'model_best0.001_512.pkl'
            assert cp.is_file()
            row['checkpoint_sha256']=c.sha(cp)
            row['training_commit']=meta['commit_id']
    c.atomic(OUT/'plan.json',dict(parent_commit=parent,historical_parent_commit=BASE,commit_id=version,train_video_ids=video_ids,
          full_image_seed0_seconds=measured,full_image_two_extra_seconds=n_seconds,
          full_image_extra_allowed=include,full_image_gate_seconds=12*3600,models=rows))
    print('PREFLIGHT PASSED:',len(rows),'models;',sum(not row['reused'] for row in rows),'new trainings',flush=True)
    print('Full image+LCF extra 2 seeds estimated hours:',n_seconds/3600,'allowed',include,flush=True)

if __name__=='__main__':
    main()
