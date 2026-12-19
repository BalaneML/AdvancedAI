"""Paired FP32/FP16 inference from shared FP32 noise and a single loader."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

from protocol import A_MODELS, COUNT, OUT, ROOT, b_config, b_name, c, full_config
import numpy as np
import pandas as pd
import torch

PASSES = ('fp32_seed0','fp16_seed0','fp32_seed1')
VAE = ('speed_encoder','pos_encoder','ped_behavior_encoder','scene_attribute_encoder')
MEASURES = ('ADE','FDE','score')

class Noise:
    def __init__(self):
        self.rng = {}
        self.digests = {seed:hashlib.sha256() for seed in (0,1)}

    def sample(self, seed, model, batch):
        output = {}
        for i, key in enumerate(VAE):
            vae = getattr(model,key,None)
            if vae is None:
                continue
            if (seed,key) not in self.rng:
                self.rng[seed,key] = torch.Generator(device='cpu').manual_seed(seed*1000 + i)
            value = torch.randn((batch,vae.latent_size),generator=self.rng[seed,key],dtype=torch.float32)
            self.digests[seed].update(value.numpy().tobytes())
            output[key] = value.to('cuda')
        return output

def models(cfg, checkpoint):
    torch.manual_seed(0)
    cfg = {**cfg,'image_latency_variant':'original','image_latency_frames':5,
           'image_latency_latest':False,'image_latency_fp16':True}
    fp32 = c.model(cfg,checkpoint).eval()
    half = copy.deepcopy(fp32).half().eval()
    assert all(p.dtype == torch.float32 for p in fp32.parameters())
    assert all(p.dtype == torch.float16 for p in half.parameters())
    names = list(fp32.state_dict())
    assert names==list(half.state_dict())
    for key in names:
        a,b = fp32.state_dict()[key],half.state_dict()[key]
        assert torch.equal(a.to(b.dtype),b),key
    return fp32,half

def flatten(value):
    if torch.is_tensor(value):
        return (value,) if value.is_floating_point() else ()
    if isinstance(value,(tuple,list)):
        return tuple(part for child in value for part in flatten(child))
    return ()

def infer(model, inputs, draw, full_origin, target):
    import utils
    flags = []
    batch = len(full_origin)

    def inspect(_module,_args,result):
        for v in flatten(result):
            if v.ndim and v.shape[0]==batch:
                dims=tuple(range(1,v.ndim))
                x=torch.isnan(v)
                y=torch.isinf(v)
                flags.append((x.any(dims) if dims else x,y.any(dims) if dims else y))
            else:
                flags.append((torch.isnan(v).any().expand(batch),torch.isinf(v).any().expand(batch)))

    names = (*VAE,'clstm','linear_h','linear_c','resnet','fc_speed','fc_crossing')
    hooks=[getattr(model,n).register_forward_hook(inspect) for n in names if hasattr(model,n)]
    try:
        for key, value in draw.items():
            getattr(model,key).paired_eval_noise = value
        result = c.forward(model,inputs)
    finally:
        for h in hooks:h.remove()
        for key in draw:getattr(model,key).paired_eval_noise = None
    inspect(None,None,result)
    speed, probs = result[1].float(),result[2][:,:,1].float()
    assert speed.shape == (batch,target.shape[1],4) and probs.shape==target.shape[:2]
    # Both modes use exactly the existing FP32 position integration on the unrounded input origin.
    pred = utils.speed2pos(speed,full_origin)[:,:,:2]
    inspect(None,None,pred)
    distance=(pred-target[:,:,:2]).square().sum(2).sqrt()
    score=probs.max(dim=1).values
    bad_nan,bad_inf=(torch.stack([item[i] for item in flags]).any(0) for i in (0,1))
    valid=~(bad_nan|bad_inf)
    if valid.any():
        assert torch.equal((score[valid]>.5).long(),result[3].reshape(-1)[valid])
    return {'ADE':distance.mean(1),'FDE':distance[:,-1],'score':score,
            'nan':bad_nan,'inf':bad_inf,'path':pred,'prob':probs}

def evaluate(name,cfg,checkpoint,selection,scope,training=None):
    started=time.monotonic()
    version=c.setup()
    before=c.sha(checkpoint)
    data=c.data(cfg)
    assert len(data)==COUNT[cfg['output']]
    subset=torch.utils.data.Subset(data,range(selection)) if selection else data
    loader=torch.utils.data.DataLoader(subset,batch_size=2,num_workers=8,shuffle=False,drop_last=False)
    fp32,fp16=models(cfg,checkpoint)
    noise=Noise()
    samples=[]
    arrays={key:[] for key in ['fp32_seed0_path','fp16_seed0_path','fp32_seed1_path',
                               'fp32_seed0_prob','fp16_seed0_prob','fp32_seed1_prob','truth_path']}
    offset=0
    with torch.no_grad():
        for step, batch in enumerate(loader):
            t=c.inputs(batch)
            hb={k:v.half() for k,v in t.items()}
            future=batch['future_pos'].to('cuda')
            shared=noise.sample(0,fp32,len(future))
            changed=noise.sample(1,fp32,len(future))
            result={}
            for key,net,inputs,draw in zip(PASSES,(fp32,fp16,fp32),(t,hb,t),(shared,shared,changed)):
                result[key]={k:v.cpu().numpy() for k,v in infer(net,inputs,draw,t['pos'],future).items()}
                for kind in ('path','prob'):
                    arrays[key+'_'+kind].append(result[key][kind])
            arrays['truth_path'].append(future[:,:,:2].cpu().numpy())
            labels=batch['cross_label'].numpy().reshape(-1)
            for i,label in enumerate(labels):
                metadata=c.meta(data,offset+i)
                metadata.pop('rgb_path')
                row={**metadata,'label':int(label)}
                for key,values in result.items():
                    for field in (*MEASURES,'nan','inf'):
                        value=values[field][i].item()
                        row[f'{key}_{field}']=value
                    if row[key+'_nan'] or row[key+'_inf']:
                        for field in MEASURES:
                            row[f'{key}_{field}']=None
                for key,compare in [('precision','fp16_seed0'),('sampling','fp32_seed1')]:
                    a,bv=result['fp32_seed0'],result[compare]
                    clean=not (a['nan'][i] or a['inf'][i] or bv['nan'][i] or bv['inf'][i])
                    pathdiff=np.linalg.norm(bv['path'][i]-a['path'][i],axis=-1)
                    probdiff=np.abs(bv['prob'][i]-a['prob'][i])
                    row[f'{key}_maximum_trajectory_delta_px']=float(np.max(pathdiff)) if clean else None
                    row[f'{key}_maximum_probability_delta']=float(np.max(probdiff)) if clean else None
                samples.append(row)
            offset += len(labels)
            if (step+1)%50==0:
                print(name,'evaluated',offset,'/',len(subset),flush=True)
    assert offset==len(subset) and before==c.sha(checkpoint) and c.commit()==version
    assert noise.digests[0].digest()!=noise.digests[1].digest()
    dest=OUT/(name+'_smoke' if selection else name)
    dest.mkdir(exist_ok=True)
    frame=pd.DataFrame(samples)
    frame.to_csv(dest/'windows.csv',index=False,float_format='%.17g')
    np.savez_compressed(dest/'outputs.npz',**{k:np.concatenate(v) for k,v in arrays.items()})
    summary={'name':name,'scope':scope,'output':cfg['output'],'train_seed':cfg['seed'],
             'evaluation_commit':version,'checkpoint':str(checkpoint),'checkpoint_sha256':before,
             'configured_batch_size':2,'N':offset,'timing_seconds':time.monotonic()-started,
             'paired_noise_sha256':{seed:digest.hexdigest() for seed,digest in noise.digests.items()},
             'training':training,'nan_inf_public_or_inspected_intermediates':{}}
    for key in PASSES:
        summary['nan_inf_public_or_inspected_intermediates'][key]={kind:int(frame[key+'_'+kind].sum()) for kind in ('nan','inf')}
    if selection:
        assert all(n==0 for counters in summary['nan_inf_public_or_inspected_intermediates'].values() for n in counters.values())
    c.atomic(dest/'complete.json',summary)
    print(name,summary['N'],summary['nan_inf_public_or_inspected_intermediates'],flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('scope',choices=['A','B'])
    p.add_argument('cell')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    if args.scope=='A':
        cfg,checkpoint=full_config(args.cell)
        training=None
        name=A_MODELS[args.cell]
    else:
        output=int(args.cell)
        cfg,checkpoint,training=b_config(output,args.seed)
        name=b_name(output,args.seed)
    evaluate(name,cfg,checkpoint,args.limit,args.scope,training)

if __name__=='__main__':
    main()
