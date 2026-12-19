"""Study inputs and read-only preflight requirements."""
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/flow_study'))
import common as c

OUT = ROOT/'reports/proposal2_fp16_accuracy'
PARENT = '70bbe6c3852bf88ebd845db7eab52521271fa651'
REFERENCE = c.OUT/'step4_jaad_noflow/jaad_corr_noflow_out15_s0_config.json'
A_MODELS = {'noflow': 'jaad_corr_noflow_out15_s0', 'D1': 'jaad_corr_lcf_out15_s0',
            'D2': 'jaad_corr_nolcf_out15_s0'}
COUNT = {15: 616, 30: 571, 45: 531}

def base_config():
    cfg = json.loads(REFERENCE.read_text()) if REFERENCE.is_file() else c.published_config(A_MODELS['noflow'])
    assert cfg['dataset']=='jaad' and cfg['use_image'] and cfg['use_attribute'] and not cfg['use_opticalflow']
    return cfg

def full_config(cell):
    name = A_MODELS[cell]
    cfg = c.published_config(name) if cell != 'noflow' else base_config()
    cfg = {**cfg, 'skip_test': True, 'seed': 0, 'train_video_fraction': 1.,
           'image_resize_width': 240, 'image_resize_height': 426}
    assert cfg['use_image'] and cfg['output']==15 and cfg['input']==16
    assert cfg['use_opticalflow']==(cell!='noflow') and cfg['use_attribute']==(cell!='D2')
    return cfg, c.published_checkpoint(name)

def b_name(output,seed):
    return f'jaad_small_image_noflow_out{output}_s{seed}_fp16accuracy'

def b_config(output,seed):
    run = ROOT/'runs'/b_name(output,seed)
    launch = json.loads((run/'launch.json').read_text())
    finish = json.loads((run/'complete.json').read_text())
    assert launch['config']==finish['config'] and finish['epochs']==22
    cfg = dict(launch['config'])
    assert cfg['output']==output and cfg['seed']==seed and cfg['use_image'] and cfg['use_attribute']
    assert not cfg['use_opticalflow'] and cfg['image_resize_width']==120 and cfg['image_resize_height']==213
    return cfg,run/'model_best0.001_512.pkl',finish

def main():
    import subprocess
    import torch
    c.setup(gpu=False)
    parent=subprocess.check_output(['git','-C',str(c.PROJECT),'rev-parse','HEAD^'],text=True).strip()
    out = {}
    for cell in A_MODELS:
        cfg, checkpoint = full_config(cell)
        assert checkpoint.is_file()
        tensors = torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert tensors and all(t.dtype == torch.float32 or not t.is_floating_point() for t in tensors.values())
        out[cell] = {'run':A_MODELS[cell],'sha256':c.sha(checkpoint),'bytes':checkpoint.stat().st_size}
    checked = json.loads((c.OUT/'step12_horizons/preflight.json').read_text())
    pinned = json.loads((c.OUT/'step1_prepare/small_train_videos.json').read_text())
    assert len(pinned)==61 and checked['train_videos']==pinned
    c.atomic(OUT/'preflight.json',{'parent_commit':parent,'historical_parent_commit':PARENT,'evaluation_commit':c.commit(),
                                 'existing_checkpoints':out,'train_videos':pinned,'validation_N':COUNT,
                                 'training_condition':'JAAD small; RGB + LCF; no optical flow'})
    print('PREFLIGHT_PASSED', out, flush=True)

if __name__=='__main__':
    main()
