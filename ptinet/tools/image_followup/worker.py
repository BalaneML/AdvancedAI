"""Training and validation jobs for the full JAAD image follow-up."""
import argparse
import copy
import importlib.util
import json
import sys
import time

from study import CELLS, COUNTS, METRICS, OUT, ROOT, Job, c, plan, verify


def train(job, prepared):
    assert not job.prior
    # Load the shared resume-capable runner without shadowing this worker.
    spec = importlib.util.spec_from_file_location('shared_train_job',ROOT/'scripts/rawflow/worker.py')
    shared = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared)
    shared.run(job.cell,job.seed,report=OUT,extra_config=job.config(),run_name=job.run,
               validate_windows=lambda split,data: verify(data,job.output,split,prepared),
               evaluate_after_training=False)


def evaluate(job, prepared, precision=False):
    import numpy as np
    import pandas as pd
    import torch
    sys.path.insert(0,str(ROOT/'scripts/fp16_eval'))
    from evaluate import Noise, infer

    dest = OUT/'precision'/job.run if precision else job.evaluation
    assert precision or not job.prior
    commit = c.setup()
    start = time.monotonic()
    weight = c.sha(job.checkpoint)
    if (dest/'complete.json').exists():
        existing = json.loads((dest/'complete.json').read_text())
        assert existing['evaluation_commit']==commit and existing['checkpoint_sha256']==weight
        assert (dest/'windows.csv').exists()
        return
    launch = json.loads((job.run_dir/'launch.json').read_text())
    cfg = launch['config']
    assert cfg['output']==job.output and cfg['seed']==job.seed and not cfg['use_opticalflow']
    if not job.prior:
        finish = json.loads((job.run_dir/'complete.json').read_text())
        assert finish['commit_id']==launch['commit_id']==commit and finish['config']==cfg
    if precision:
        assert cfg['image_latency_variant']=='mobile'
    data = c.data(cfg)
    verify(data,job.output,'val',prepared)
    torch.manual_seed(0)
    model = c.model(cfg,job.checkpoint).eval()
    half_model = copy.deepcopy(model).half().eval() if precision else None
    loader = torch.utils.data.DataLoader(data,batch_size=2,num_workers=8,shuffle=False,drop_last=False)
    noise = Noise()
    rows = []
    with torch.no_grad():
        for batch in loader:
            inputs = c.inputs(batch)
            target = batch['future_pos'].to('cuda')
            shared = noise.sample(0,model,len(target))
            ref = infer(model,inputs,shared,inputs['pos'],target)
            modes = {'fp32_seed0':ref}
            if precision:
                fp16_inputs = {k:v.half() for k,v in inputs.items()}
                modes['fp16_seed0'] = infer(half_model,fp16_inputs,shared,inputs['pos'],target)
                modes['fp32_seed1'] = infer(model,inputs,noise.sample(1,model,len(target)),inputs['pos'],target)
            values = {key:{k:v.cpu().numpy() for k,v in result.items()} for key,result in modes.items()}
            for j,label in enumerate(batch['cross_label'].numpy().reshape(-1)):
                row = c.meta(data,len(rows))
                row.pop('rgb_path')
                row['label'] = int(label)
                for mode, val in values.items():
                    invalid = bool(val['nan'][j] or val['inf'][j])
                    if mode=='fp32_seed0' or not precision:
                        assert not invalid and np.isfinite(val['ADE'][j])
                    prefix = mode+'_' if precision else ''
                    for key in ('ADE','FDE','score'):
                        row[prefix+key] = None if invalid else float(val[key][j])
                    if precision:
                        row[prefix+'nan'] = bool(val['nan'][j])
                        row[prefix+'inf'] = bool(val['inf'][j])
                        if mode!='fp32_seed0':
                            base = values['fp32_seed0']
                            row[prefix+'max_path_delta_px'] = None if invalid else float(
                                np.linalg.norm(val['path'][j]-base['path'][j],axis=-1).max())
                            row[prefix+'max_prob_delta'] = None if invalid else float(
                                np.abs(val['prob'][j]-base['prob'][j]).max())
                rows.append(row)
    assert len(rows)==COUNTS[job.output] and c.sha(job.checkpoint)==weight
    frame = pd.DataFrame(rows)
    if precision:
        fp32 = pd.read_csv(job.evaluation/'windows.csv',float_precision='round_trip')
        keys = ['series_index','video_id','dataset_id','start_frame','label']
        pd.testing.assert_frame_equal(fp32[keys],frame[keys])
        for key in ('ADE','FDE','score'):
            np.testing.assert_allclose(frame['fp32_seed0_'+key],fp32[key],rtol=1e-6,atol=1e-6)
        original = json.loads((job.evaluation/'complete.json').read_text())
        assert original['noise_sha256']==noise.digests[0].hexdigest()
    dest.mkdir(parents=True,exist_ok=True)
    frame.to_csv(dest/'windows.csv',index=False,float_format='%.17g')
    details = dict(evaluation_commit=commit,training_commit=launch['commit_id'],N=len(frame),
                   run=job.run,seed=job.seed,output=job.output,cell=job.cell,
                   checkpoint_sha256=weight,evaluation_seed=0,
                   noise_sha256=noise.digests[0].hexdigest(),
                   evaluation_seconds=time.monotonic()-start,test_read=False)
    if precision:
        details['alternate_noise_sha256'] = noise.digests[1].hexdigest()
    else:
        details.update(c.metrics(frame),training_seconds=finish['elapsed_seconds'])
    c.atomic(dest/'complete.json',details)
    print('VALIDATED',job.run,'precision' if precision else 'FP32',len(frame),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('step',choices=['train','eval','precision'])
    parser.add_argument('output',type=int,choices=COUNTS)
    parser.add_argument('cell',choices=CELLS)
    parser.add_argument('seed',type=int,choices=range(8))
    args = parser.parse_args()
    job = Job(args.output,args.cell,args.seed)
    prepared = plan()
    if args.step=='train':
        train(job,prepared)
    else:
        evaluate(job,prepared,precision=args.step=='precision')


if __name__=='__main__':
    main()
