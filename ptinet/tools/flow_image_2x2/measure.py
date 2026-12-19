"""Measure model-only, steady-state camera and cold-window camera latency."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

from study import ROOT, OUT, ORDER, FLOW_CONV, FLOW_MOBILE, D1, c, checkpoint, config, plan, run_name


def measure():
    import cv2
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor

    version=c.setup()
    prepared=plan()
    sys.path.insert(0,str(ROOT/'scripts'))
    import compute_flow
    cv2.setNumThreads(1)
    infer_flow,color=compute_flow.load_model()
    # RAFT has resolved its helpers. Restore PTINet's independent top-level utils module.
    for key in list(sys.modules):
        if key=='utils' or key.startswith('utils.'):
            module=sys.modules[key]
            if str(ROOT/'third_party/RAFT') in str(getattr(module,'__file__','')):
                del sys.modules[key]
    sys.path.remove(str(ROOT/'third_party/RAFT/core'))
    sys.path.insert(0,str(ROOT/'scripts/fp16_eval'))
    from evaluate import Noise

    ds=c.data(config(D1),images=False,flow=False)
    assert len(ds)==616
    model={cell:c.model(config(run_name(cell,0)),checkpoint(run_name(cell,0))).eval() for cell in ORDER}
    assert all(c.sha(checkpoint(run_name(cell,0))) for cell in ORDER)
    rows=[]
    sizes={}
    status=OUT/'timing_status.json'
    dims=(240,426)

    def load(path):
        with Image.open(path) as im:
            return im.convert('RGB')

    def resize(im):
        return to_tensor(im.resize(dims,Image.Resampling.BICUBIC))

    def rgba(pair):
        frames=[cv2.resize(np.asarray(im),(960,540),interpolation=cv2.INTER_LINEAR) for im in pair]
        flow=infer_flow(frames)
        rgb=color.flow_to_image(flow)
        rgba=np.concatenate((rgb,np.full((540,960,1),255,dtype=np.uint8)),axis=2)
        return resize(Image.fromarray(rgba))

    def run_sample(net,inputs):
        result=c.forward(net,inputs)
        torch.cuda.synchronize()
        return result

    with ThreadPoolExecutor(max_workers=5) as pool, torch.no_grad():
        for step in range(130):
            i=step%10 if step<30 else step-20
            sample=ds[i]
            paths=[Path(p) for p in ds.data.iloc[i].imagefolderpath]
            assert len(paths)==16
            vid=paths[-1].parent.name
            if vid not in sizes:
                sizes[vid]=int(ET.parse(ROOT/'data/JAAD/annotations'/(vid+'.xml')).find('./meta/task/size').text)
            last=paths[-1]
            next_exists=int(last.stem)+1<sizes[vid]
            future=last.with_name(f'{int(last.stem)+1:05d}.png') if next_exists else paths[-2]
            raw=list(pool.map(load,paths+[future]))
            pairs=list(zip(raw[:15],raw[1:16]))
            pairs.append((raw[15],raw[16]) if next_exists else (raw[16],raw[15]))
            flow_files=[Path(str(path).replace('images','opticalflow')) for path in paths]
            flow_tensors=ds._read_images_op(flow_files)
            base={k:sample[k][None] for k in ('speed','pos','ped_attribute','ped_behavior','scene_attribute')}
            draw=Noise().sample(0,model[FLOW_CONV],1)
            cells=ORDER[step%4:]+ORDER[:step%4]
            for cell in cells:
                net=model[cell]
                equipped=cell in (FLOW_CONV,FLOW_MOBILE)
                indices=slice(-5,None) if cell.endswith('mobile') else slice(0,5)
                empty=sample['optical'][None]
                for mode in (('model','steady','cold') if equipped else ('model','steady')):
                    for key,noise in draw.items():
                        getattr(net,key).paired_eval_noise=noise
                    if mode=='model':
                        ready=c.inputs(dict(**base,image=torch.stack(list(pool.map(resize,raw[indices])))[None],
                                            optical=flow_tensors[None] if equipped else empty))
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    if mode=='model':
                        transferred=start
                        raft_done=start
                    else:
                        image=torch.stack(list(pool.map(resize,raw[indices])))[None]
                        if equipped:
                            if mode=='steady':
                                optical=torch.cat([flow_tensors[:-1],rgba(pairs[-1])[None]])
                            else:
                                optical=torch.stack([rgba(pair) for pair in pairs])
                        else:
                            optical=empty[0]
                        raft_done=time.perf_counter()
                        ready=c.inputs(dict(**base,image=image,optical=optical[None]))
                        torch.cuda.synchronize()
                        transferred=time.perf_counter()
                    result=run_sample(net,ready)
                    elapsed=time.perf_counter()-start
                    assert all(torch.isfinite(v).all() for v in result)
                    assert result[1].shape==(1,15,4) and result[2].shape==(1,15,2)
                    if step>=30:
                        rows.append(dict(cell=cell,mode=mode,series_index=i,
                                         new_raft_pairs=(16 if mode=='cold' else 1 if mode=='steady' and equipped else 0),
                                         input_preparation_ms=(raft_done-start)*1000,
                                         ptinet_transfer_ms=(transferred-raft_done)*1000,
                                         model_forward_ms=elapsed*1000-(transferred-start)*1000,
                                         total_ms=elapsed*1000))
            if step%10==0:
                c.atomic(status,dict(step=step,total=130,updated_at=c.now()))
    samples=pd.DataFrame(rows)
    assert samples.groupby(['cell','mode']).size().eq(100).all()
    samples.to_csv(OUT/'latency_samples.csv',index=False,float_format='%.17g')
    summaries=[]
    for (cell,mode),g in samples.groupby(['cell','mode']):
        summaries.append(dict(cell=cell,mode=mode,N=len(g),median_ms=g.total_ms.median(),
                              P90_ms=g.total_ms.quantile(.90)))
    pd.DataFrame(summaries).to_csv(OUT/'latency_summary.csv',index=False,float_format='%.17g')
    c.atomic(OUT/'latency_protocol.json',dict(commit=version,gpu=torch.cuda.get_device_name(),batch=1,
        warmup=30,measured=100,preflight_commit=prepared['commit'],fp32=True,
        raft='official RAFT-things, 960x540, FP32, 20 iterations, RGBA',
        raft_checkpoint_sha256=c.sha(ROOT/'third_party/RAFT/models/raft-things.pth'),
        steady='one new RAFT pair, previous 15 precomputed flow tensors resident in CPU memory',
        cold='all 16 RAFT pairs computed, same predecoded frames as steady',
        frames='ConvLSTM oldest 5, MobileNet latest 5, same W240xH426; camera-memory modes exclude disk and PNG decode',
        checkpoints={cell:c.sha(checkpoint(run_name(cell,0))) for cell in ORDER}))


if __name__=='__main__':
    measure()
