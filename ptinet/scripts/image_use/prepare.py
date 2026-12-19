"""Prepare exact resized views once and independently compare legacy preprocessing."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from design import ROOT, OUT, CACHE, PARENT, ACTIVE, ESTIMATE, GROUPS, cfg, prior_windows, control_name, c
import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF

def main():
    began=time.monotonic()
    version=c.setup(gpu=False)
    parent=subprocess.check_output(['git','-C',str(c.PROJECT),'rev-parse','HEAD^'],text=True).strip()
    from datasets.image_study import selected_indices,resize_image,view_path
    sys.path.insert(0,str(ROOT/'scripts/lightweight'))
    from bench import resize as benchmark_resize, VARIANTS
    crop_benchmark=next(v for v in VARIANTS if v.key=='crop96')
    exact=c.OUT.parent/'proposal2_image_factorial'
    controls=[]
    for seed in range(3):
        run=control_name(seed)
        prior=json.loads((exact/run/'complete.json').read_text())
        assert prior['seed']==seed and prior['N']==616 and prior['setting']=='full' and prior['cell']=='trajectory'
        cp=ROOT/'runs'/run/'model_best0.001_512.pkl'
        assert c.sha(cp)==prior['checkpoint_sha256']
        controls.append({'seed':seed,'run':run,'checkpoint_sha256':prior['checkpoint_sha256']})
    datasets={}
    work={}
    manifest_ids=[]
    for split in ('train','val'):
        d=c.data(cfg(3,cache=False),split,images=False)
        assert d.data.imagefolderpath.tolist()==prior_windows(split)
        assert len(d)==(2006 if split=='train' else 616)
        datasets[split]=d
        for row in d.data.itertuples():
            for ix in selected_indices(d.input,d.skip,5,True):
                frame=row.imagefolderpath[ix]
                box=row.bounding_box[ix]
                views=work.setdefault(frame,{})
                for size,crop in [((240,426),0),((96,160),2)]:
                    dest=view_path(CACHE,frame,size,crop,box)
                    views[dest]=(size,crop,box)
    for frame,views in sorted(work.items()):
        stat=Path(frame).stat()
        manifest_ids.append([str(Path(frame).relative_to(ROOT)),stat.st_size,stat.st_mtime_ns,
                             sorted(str(v.relative_to(CACHE)) for v in views)])
    fingerprint=hashlib.sha256(json.dumps(manifest_ids,separators=(',',':')).encode()).hexdigest()
    CACHE.mkdir(parents=True,exist_ok=True)
    manifest=CACHE/'manifest.json'
    spec={'study_commit':version,'sha256':fingerprint,'source_frames':len(work),
          'view_count':sum(len(v) for v in work.values()),'dtype':'RGB uint8'}
    if manifest.exists():
        assert json.loads(manifest.read_text())==spec
    else:
        assert not any(CACHE.glob('*/*/*.npy'))
        c.atomic(manifest,spec)

    def prepare(item):
        frame,views=item
        missing=[(dest,options) for dest,options in views.items() if not dest.is_file()]
        if not missing:
            return 0
        with Image.open(frame) as im:
            image=im.convert('RGB')
        for dest,(size,crop,box) in missing:
            value=np.asarray(resize_image(image,size,crop,box))
            assert value.shape==(size[1],size[0],3) and value.dtype==np.uint8
            dest.parent.mkdir(parents=True,exist_ok=True)
            temp=dest.with_suffix('.partial')
            with temp.open('wb') as stream:
                np.save(stream,value,allow_pickle=False)
            temp.replace(dest)
        return len(missing)

    written=0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for count,n in enumerate(pool.map(prepare,work.items()),start=1):
            written+=n
            if count%1000==0:
                print('Preprocess cache',count,'/',len(work),'new views',written,flush=True)
    assert sum(1 for _ in CACHE.glob('*/*/*.npy'))==spec['view_count']

    checks=[]
    for split,data in datasets.items():
        indices=np.linspace(0,len(data)-2,6,dtype=int)
        data.use_image=True
        for crop,size in [(0,[240,426]),(2,[96,160])]:
            data.image_resize=size
            data.image_study_frames=5
            data.image_study_latest=True
            data.image_study_crop=crop
            data.image_study_cache=str(CACHE)
            for idx in indices:
                cached=torch.stack([data[i]['image'] for i in (idx,idx+1)])
                originals=[]
                for i in (idx,idx+1):
                    seq=data.data.iloc[i]
                    if not crop:
                        reference=data._read_images(seq.imagefolderpath)[-5:]
                    else:
                        views=[]
                        for j in range(11,16):
                            with Image.open(seq.imagefolderpath[j]) as im:
                                image=benchmark_resize(im.convert('RGB'),crop_benchmark,seq.bounding_box[j])
                            views.append(TF.to_tensor(image))
                        reference=torch.stack(views)
                    originals.append(reference)
                expected=torch.stack(originals)
                torch.testing.assert_close(cached,expected,atol=0,rtol=0)
                checks.append({'split':split,'crop':crop,'batch_start':int(idx),'batch_size':2,'max_abs_error':0})
    weights=ROOT/'downloads/torch_hub/hub/checkpoints/mobilenet_v3_small-047dcff4.pth'
    hash_weights=c.sha(weights)
    assert hash_weights.startswith('047dcff4')
    c.atomic(OUT/'plan.json',dict(commit_id=version,parent_commit=parent,historical_parent_commit=PARENT,groups=GROUPS,active_groups=ACTIVE,
           deferred_groups=[5,6],estimated_three_seed_hours=ESTIMATE,control=controls,cache=spec,
           newly_prepared_views=written,preflight_seconds=time.monotonic()-began,
           mobilenet_weights_sha256=hash_weights,exact_input_checks=checks))
    print('EXACT INPUT PREFLIGHT PASSED',spec,len(checks),'batches',flush=True)

if __name__=='__main__':
    main()
