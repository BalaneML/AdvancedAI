"""Official FP32 RAFT at 960x540, bounded parallel reads and RGBA PNG writes."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/JAAD'
SETTINGS={'resize':[960,540],'png_size':[960,540],'channels':'RGBA','alpha':255,
          'iters':20,'mixed_precision':False,'alternate_corr':False,
          'read_workers':4,'write_workers':4,'prefetch_pairs':8,'max_pending_writes':8,
          'png_compress_level':3,'method':'official RAFT-things; t->t+1, last=(t-1,t)'}

def atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)

def make_tasks(csv_root,include_test=False):
    requested=set()
    for csv in sorted(csv_root.glob('*/*.csv')):
        if csv.parent.name=='test' and not include_test:continue
        requested.update(pd.read_csv(csv,usecols=['imagefolderpath'])['imagefolderpath'])
    counts={}
    tasks=[]
    for source in sorted(requested):
        source=Path(source)
        assert source.is_relative_to(DATA/'images'),source
        video=source.parent.name
        if video not in counts:
            counts[video]=int(ET.parse(DATA/'annotations'/(video+'.xml')).find('./meta/task/size').text)
        i=int(source.stem)
        a,b=(source,source.with_name(f'{i+1:05d}.png')) if i+1<counts[video] else (source.with_name(f'{i-1:05d}.png'),source)
        assert a.exists() and b.exists(),(a,b)
        tasks.append((a,b,DATA/'opticalflow'/video/source.name))
    digest=hashlib.sha256('\n'.join(str(t[2]) for t in tasks).encode()).hexdigest()
    return tasks,digest

def complete(path):
    if not path.exists(): return False
    try:
        with Image.open(path) as im:
            assert im.mode=='RGBA' and im.size==(960,540)
            im.verify()
        return True
    except Exception:
        path.rename(path.with_suffix(f'.incompatible_{time.time_ns()}'))
        return False

@lru_cache(maxsize=48)
def load_frame(path):
    image=cv2.imread(str(path),cv2.IMREAD_COLOR)
    assert image is not None,path
    return cv2.cvtColor(cv2.resize(image,(960,540),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)

def load_pair(task): return load_frame(task[0]),load_frame(task[1])

def load_model():
    sys.path.insert(0,str(ROOT/'third_party/RAFT/core'))
    from raft import RAFT
    from utils.utils import InputPadder
    from utils import flow_viz
    model=RAFT(argparse.Namespace(small=False,mixed_precision=False,alternate_corr=False,dropout=0))
    weights=torch.load(ROOT/'third_party/RAFT/models/raft-things.pth',map_location='cpu',weights_only=True)
    model.load_state_dict({k.removeprefix('module.'):v for k,v in weights.items()},strict=True)
    model.to('cuda').eval()
    def infer(pair):
        arrays=[torch.from_numpy(a).permute(2,0,1).float()[None].to('cuda') for a in pair]
        padder=InputPadder(arrays[0].shape)
        first,second=padder.pad(*arrays)
        with torch.no_grad(): _,flow=model(first,second,iters=20,test_mode=True)
        flow=padder.unpad(flow)[0].permute(1,2,0).cpu().numpy()
        assert flow.shape==(540,960,2) and np.isfinite(flow).all()
        return flow
    return infer,flow_viz

def calculate(tasks,infer,flow_viz,label):
    def save(flow,target):
        rgb=flow_viz.flow_to_image(flow)
        rgba=np.concatenate((rgb,np.full((540,960,1),255,dtype=np.uint8)),axis=2)
        target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_name('.'+target.stem+'.partial.png')
        Image.fromarray(rgba).save(tmp,format='PNG',compress_level=3)
        os.replace(tmp,target)
    started=time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as readers,ThreadPoolExecutor(max_workers=4) as writers:
        next_index=0
        reads,writes=deque(),deque()
        for _ in range(min(8,len(tasks))):
            reads.append((tasks[next_index],readers.submit(load_pair,tasks[next_index])))
            next_index+=1
        processed=0
        while reads:
            task,future=reads.popleft()
            pair=future.result()
            if next_index<len(tasks):
                reads.append((tasks[next_index],readers.submit(load_pair,tasks[next_index])))
                next_index+=1
            flow=infer(pair)
            writes.append(writers.submit(save,flow,task[2]))
            if len(writes)>=8: writes.popleft().result()
            processed+=1
            if processed%50==0:
                print(f'FLOW {label} progress {processed}/{len(tasks)} elapsed={time.monotonic()-started:.1f}s',flush=True)
        for future in writes: future.result()
    return time.monotonic()-started

def benchmark(full_tasks,digest,infer,flow_viz):
    pending=[t for t in full_tasks if not complete(t[2])]
    n=min(200,len(pending))
    if not n:raise ValueError('All requested flow frames are already cached')
    selected=[pending[round(i*(len(pending)-1)/max(1,n-1))] for i in range(n)]
    warmup_start=time.monotonic()
    infer(load_pair(selected[0]))
    warmup=time.monotonic()-warmup_start
    print(f'FLOW warmup complete {warmup:.2f}s; timing {n} real frames including parallel reads and completed PNG writes.',flush=True)
    torch.cuda.reset_peak_memory_stats()
    seconds=calculate(selected,infer,flow_viz,'benchmark200')
    assert all(complete(t[2]) for t in selected)
    record={'measured_frames':n,'seconds':seconds,'warmup_seconds_separate':warmup,
            'seconds_per_frame':seconds/n,'frames_per_second':n/seconds,
            'total_requested_frames':len(full_tasks),'estimated_total_hours':(warmup+seconds/n*len(full_tasks))/3600,
            'estimated_remaining_hours':seconds/n*(len(full_tasks)-n)/3600,
            'settings':SETTINGS,'full_task_sha256':digest,
            'sample_strategy':f'{n} evenly spaced pending targets across sorted full manifest',
            'sample_targets':[str(t[2]) for t in selected],
            'allocated_peak_bytes':torch.cuda.max_memory_allocated(),
            'timing_scope':'read/resize + GPU inference + flow_viz + fully drained PNG writes; one initial warmup separately recorded'}
    atomic_json(ROOT/'logs/flow_benchmark.json',record)
    atomic_json(ROOT/'logs/flow_benchmark_960x540_200.json',record)
    print('FLOW_BENCHMARK',json.dumps({k:v for k,v in record.items() if k!='sample_targets'}),flush=True)
    return record

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['benchmark','auto'],default='auto')
    parser.add_argument('--csv-root',type=Path,default=DATA/'PN_ego',help='Prepared JAAD annotation directory for active computation')
    parser.add_argument('--include-test',action='store_true')
    cli=parser.parse_args()
    runpy.run_path(str(ROOT/'scripts/gpu_guard.py'))
    assert torch.cuda.is_available(),'No CPU fallback'
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    (ROOT/'logs').mkdir(parents=True,exist_ok=True)
    settings_path=ROOT/'logs/flow_settings.json'
    if settings_path.exists(): assert json.loads(settings_path.read_text())==SETTINGS,'Flow settings changed; archive incompatible outputs first'
    atomic_json(settings_path,SETTINGS)
    full_tasks,digest=make_tasks(DATA/'PN_ego',cli.include_test)
    if not full_tasks:raise ValueError('Prepare JAAD annotations first')
    print('FLOW_MANIFEST',json.dumps({'full_requested_frames':len(full_tasks),'settings':SETTINGS}),flush=True)
    prior=ROOT/'logs/flow_benchmark_960x540_200.json'
    record=json.loads(prior.read_text()) if prior.exists() else None
    if record: assert record['full_task_sha256']==digest and record['settings']==SETTINGS
    infer=flow_viz=None
    if not record:
        if any(not complete(t[2]) for t in full_tasks):
            infer,flow_viz=load_model()
            record=benchmark(full_tasks,digest,infer,flow_viz)
    if cli.phase=='benchmark': return
    csv_root=cli.csv_root.resolve()
    tasks,active_digest=make_tasks(csv_root,cli.include_test)
    if not tasks:raise ValueError(f'No annotation frames found: {csv_root}')
    pending=[t for t in tasks if not complete(t[2])]
    print('FLOW_ACTIVE_MANIFEST',json.dumps({'csv_root':str(csv_root),'requested_frames':len(tasks),'pending':len(pending),'estimated_remaining_hours':len(pending)*record['seconds_per_frame']/3600 if record else None}),flush=True)
    if pending and infer is None: infer,flow_viz=load_model()
    seconds=calculate(pending,infer,flow_viz,'active') if pending else 0
    assert all(complete(t[2]) for t in tasks)
    summary={'requested_frames':len(tasks),'computed_this_invocation':len(pending),'seconds_this_invocation':seconds,
             'settings':SETTINGS,'csv_root':str(csv_root),'is_subset':csv_root!=DATA/'PN_ego',
             'active_task_sha256':active_digest,'allocated_peak_bytes':torch.cuda.max_memory_allocated(),
             'flow_bytes':sum(t[2].stat().st_size for t in tasks)}
    atomic_json(ROOT/'logs/flow_summary.json',summary)
    atomic_json(ROOT/'logs/optical_flow_complete',summary)
    print('FLOW_COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__': main()
