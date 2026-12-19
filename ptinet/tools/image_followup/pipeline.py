"""Time decoded camera frames to prediction, with and without feature reuse."""
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image

from study import MOBILE, TRAJ, OUT, Job, c, plan, verify


def run():
    prepared = plan()
    version = c.setup()
    dest = OUT/'pipeline'
    if (dest/'complete.json').exists():
        assert json.loads((dest/'complete.json').read_text())['commit']==version
        return
    import torch
    from datasets.image_study import resize_image
    from torchvision.transforms.functional import to_tensor
    from evaluate import Noise

    mobile = Job(15,MOBILE,0)
    traj = Job(15,TRAJ,0)
    data = c.data(traj.config(),images=False)
    verify(data,15,'val',prepared)
    fp32 = c.model(mobile.config(),mobile.checkpoint).eval()
    half = copy.deepcopy(fp32).half().eval()
    baseline = c.model(traj.config(),traj.checkpoint).eval()
    variants = [
        ('trajectory', baseline, 0, torch.float32),
        ('mobile_fp32_5frames', fp32, 5, torch.float32),
        ('mobile_fp32_online', fp32, 1, torch.float32),
        ('mobile_fp16_5frames', half, 5, torch.float16),
        ('mobile_fp16_online', half, 1, torch.float16),
    ]
    rows, checks = [], []
    synchronize = torch.cuda.synchronize

    def resize(image):
        return resize_image(image,(240,426))

    def prepare(images,dtype):
        return torch.stack([to_tensor(im) for im in images])[None].to(dtype=dtype)

    with ThreadPoolExecutor(max_workers=5) as pool, torch.no_grad():
        for step in range(150):
            index = step % 10 if step<50 else step-40
            raw = []
            for path in data.data.iloc[index].imagefolderpath[-5:]:
                with Image.open(path) as image:
                    raw.append(image.convert('RGB'))
            item = data[index]
            batch = {k:v[None] for k,v in item.items() if torch.is_tensor(v)}
            draw = Noise().sample(0,fp32,1)
            outputs = {}
            for mode, model, frames, dtype in variants if step%2==0 else reversed(variants):
                online = frames==1
                encoder = model.clstm if frames else None
                if encoder is not None:
                    encoder.update_cached_prefix = online
                    encoder.cached_prefix = None
                    if online:
                        old_frames = prepare(list(pool.map(resize,raw[:-1])),dtype).to('cuda')
                        encoder.cached_prefix = torch.cat(
                            [encoder.encode(old_frames[:,i:i+1]) for i in range(4)],dim=1)
                for key, value in draw.items():
                    getattr(model,key).paired_eval_noise = value
                synchronize()
                start = perf_counter()
                resized = list(pool.map(resize,raw[-frames:])) if frames else []
                at_resize = perf_counter()
                image = prepare(resized,dtype) if frames else batch['image']
                cpu = {k:batch[k].to(dtype=dtype) for k in
                       ('speed','pos','ped_attribute','ped_behavior','scene_attribute','optical')}
                cpu['image'] = image
                at_tensor = perf_counter()
                inputs = c.inputs(cpu)
                synchronize()
                at_copy = perf_counter()
                result = c.forward(model,inputs)
                synchronize()
                end = perf_counter()
                assert all(torch.isfinite(t).all() for t in result)
                assert result[1].shape==(1,15,4) and result[2].shape==(1,15,2)
                if online:
                    assert encoder.cached_prefix.shape[1]==4
                outputs[mode] = [t.float().cpu().numpy() for t in result[1:3]]
                rows.append(dict(mode=mode,series_index=index,warmup=step<50,
                                 resize_ms=(at_resize-start)*1000,tensor_ms=(at_tensor-at_resize)*1000,
                                 transfer_ms=(at_copy-at_tensor)*1000,
                                 forward_including_imagenet_normalization_ms=(end-at_copy)*1000,
                                 total_ms=(end-start)*1000))
            for dtype in ('fp32','fp16'):
                regular=outputs[f'mobile_{dtype}_5frames']
                online=outputs[f'mobile_{dtype}_online']
                checks.append(dict(series_index=index,precision=dtype,warmup=step<50,
                                   maximum_speed_delta=float(np.abs(regular[0]-online[0]).max()),
                                   maximum_probability_delta=float(np.abs(regular[1]-online[1]).max())))
    dest.mkdir(exist_ok=True)
    samples=pd.DataFrame(rows)
    samples.to_csv(dest/'latency_samples.csv',index=False)
    measured=samples[~samples.warmup].drop(columns=['series_index','warmup'])
    assert measured.groupby('mode').size().eq(100).all()
    summary=[]
    for mode,values in measured.groupby('mode'):
        summary.append(dict(mode=mode,N=len(values),P90_total_ms=values.total_ms.quantile(.90),
                            **{f'median_{k}':v for k,v in values.select_dtypes('number').median().items()}))
    pd.DataFrame(summary).to_csv(dest/'latency_summary.csv',index=False)
    pd.DataFrame(checks).to_csv(dest/'online_checks.csv',index=False)
    c.atomic(dest/'complete.json',dict(commit=version,gpu=torch.cuda.get_device_name(),warmup=50,N=100,
             mobile_checkpoint_sha256=c.sha(mobile.checkpoint),trajectory_checkpoint_sha256=c.sha(traj.checkpoint),
             starts_from='Decoded RGB frames and trajectory inputs in CPU memory',
             imagenet_normalization_inside_forward=True,online_includes_cache_update=True,
             excludes='Hard disk read, PNG decode, initial four feature encodes for steady-state online mode'))


if __name__=='__main__':
    import sys
    from study import ROOT
    sys.path.insert(0,str(ROOT/'scripts/fp16_eval'))
    run()
