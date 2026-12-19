"""Full-data 0.5 s image-use study; parts voted separately by the user."""
import ast
import csv
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/flow_study'))
import common as c

OUT = ROOT/'reports/proposal2_image_use'
CACHE = ROOT/'data/JAAD/image_use_views'
PARENT = '0f3340ca1bfd89770381e3c0142a7ca7b471f75b'
PRIOR = 'jaad_corr_noflow_out15_s0'
GROUPS={
  1: dict(label='MobileNetV3+GRU, full frame, latest 5', architecture='mobile',crop=0,size=[240,426],latest=True,lr=.001),
  2: dict(label='MobileNetV3+GRU, 2x crop, latest 5',architecture='mobile',crop=2,size=[96,160],latest=True,lr=.001),
  3: dict(label='ConvLSTM, 2x crop, latest 5',architecture='original',crop=2,size=[96,160],latest=True,lr=.001),
  4: dict(label='ConvLSTM, full frame, latest 5',architecture='original',crop=0,size=[240,426],latest=True,lr=.001),
  5: dict(label='ConvLSTM, full frame, oldest 5',architecture='original',crop=0,size=[240,426],latest=False,lr=.001),
  6: dict(label='ConvLSTM, full frame, oldest 5, lr 1e-4',architecture='original',crop=0,size=[240,426],latest=False,lr=.0001),
}
ESTIMATE={1:[5,14],2:[5,14],3:[7,15],4:[19,22],5:[19,22],6:[20,23]}
ACTIVE=(1,2,3,4)

def old_launch(run):
 return json.loads((ROOT/'runs'/run/'launch.json').read_text())

def name(group,seed):
 return f'jaad_full_image_use_group{group}_out15_s{seed}'

def base_config():
 return old_launch(PRIOR)['config']

def cfg(group,cache=True):
 g=GROUPS[group]
 return {**base_config(),'use_image':True,'use_attribute':False,'use_opticalflow':False,
         'skip_test':True,'image_resize_width':g['size'][0],'image_resize_height':g['size'][1],
         'image_latency_variant':g['architecture'],'image_latency_frames':5,
         'image_latency_latest':g['latest'],'image_latency_fp16':False,'lr':g['lr'],
         'image_study_frames':5,'image_study_latest':g['latest'],'image_study_crop':g['crop'],
         'image_study_cache':str(CACHE) if cache else None}

def prior_windows(split):
 with (ROOT/'runs'/PRIOR/f'jaad_{split}_16_15_16.csv').open() as f:
  return [ast.literal_eval(row['imagefolderpath']) for row in csv.DictReader(f)]

def control_name(seed):
 return f'jaad_full_trajectory_out15_s{seed}_imagefactorial'
