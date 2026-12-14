"""Check window inventories and exact inputs, extending the cache only as needed."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from study import (CACHE, CELLS, COUNTS, NEW_CACHE, OUT, PARENT, Job, MOBILE,
                   OLD_LCF, c, prior_windows, window_signature)


def main():
    version = c.setup(gpu=False)
    parent = subprocess.check_output(['git','-C',str(c.PROJECT),'rev-parse','HEAD^'],text=True).strip()
    assert parent == PARENT
    import torch
    from datasets.image_study import resize_image, selected_indices, view_path
    from torchvision.transforms.functional import to_tensor

    references = {}
    for cell in CELLS:
        for seed in range(3):
            job = Job(15,cell,seed)
            if job.prior:
                result = json.loads((job.evaluation/'complete.json').read_text())
                assert result['evaluation_seed'] == 0 and result['N'] == 616
                assert c.sha(job.checkpoint) == result['checkpoint_sha256']
                cfg = job.config()
                assert cfg['train_video_fraction']==1. and cfg['skip_test'] and not cfg['use_opticalflow']
                references[job.run] = result['checkpoint_sha256']

    windows, data, views = {}, {}, {}
    size = (240,426)
    for output, n in COUNTS.items():
        windows[output] = {}
        for split in ('train','val'):
            d = c.data(Job(output,OLD_LCF,0).config(),split,images=False)
            data[output,split] = d
            windows[output][split] = window_signature(d)
            if output==15:
                assert d.data.imagefolderpath.tolist() == prior_windows(split)
                assert len(d) == (2006 if split=='train' else 616)
            if split=='val':
                assert len(d)==n
            latest = output!=15
            indices = selected_indices(d.input,d.skip,5,latest)
            for paths in d.data.imagefolderpath:
                for index in indices:
                    source = paths[index]
                    dest = view_path(NEW_CACHE,source,size)
                    assert views.setdefault(dest,source)==source
    def prepare(pair):
        dest,source = pair
        if dest.exists():
            value = np.load(dest,mmap_mode='r',allow_pickle=False)
            assert value.shape==(426,240,3) and value.dtype==np.uint8
            return 'existing'
        dest.parent.mkdir(exist_ok=True,parents=True)
        cached = view_path(CACHE,source,size)
        if cached.exists():
            os.link(cached,dest)
            return 'reused'
        partial = dest.with_suffix('.partial')
        with Image.open(source) as original, partial.open('wb') as f:
            np.save(f,np.asarray(resize_image(original.convert('RGB'),size)),allow_pickle=False)
        partial.replace(dest)
        return 'new'

    totals = dict(existing=0,reused=0,new=0)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for result in pool.map(prepare,views.items()):
            totals[result]+=1
    checks = []
    for (output,split),d in data.items():
        modes = [False,True] if output==15 else [True]
        d.use_image = True
        for latest in modes:
            d.image_study_frames = 5
            d.image_study_latest = latest
            d.image_study_crop = 0
            d.image_study_cache = str(CACHE if output==15 and latest else NEW_CACHE)
            indices = selected_indices(d.input,d.skip,5,latest)
            for i in np.linspace(0,len(d)-2,3,dtype=int):
                actual = torch.stack([d[j]['image'] for j in (i,i+1)])
                expected = torch.stack([d._read_images(d.data.iloc[j].imagefolderpath)[indices]
                                        for j in (i,i+1)])
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                checks.append(dict(output=output,split=split,latest=latest,batch_start=int(i),
                                   batch_size=2,max_abs_error=0))
    c.atomic(OUT/'preflight.json',dict(commit=version,parent=parent,windows=windows,
                                     checkpoints=references,cache=totals,input_checks=checks))
    print('PREFLIGHT',windows,totals,len(checks),flush=True)


if __name__=='__main__':
    main()
