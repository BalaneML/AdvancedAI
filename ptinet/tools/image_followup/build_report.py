"""Generate verifiable validation reports and the final sharing archive."""
import argparse
import json
import os
import sys
import zipfile

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from study import (CONV, LCF, METRICS, MOBILE, MOBILE_LCF, OLD_LCF, OUT, ROOT,
                   STAGES, TRAJ, Job, c, plan)
from report import learning_curve
sys.path.insert(0,str(ROOT/'scripts/fp16_eval'))
from stats import cluster_bootstrap
import numpy as np
import pandas as pd

IDENTITY = ['series_index','video_id','dataset_id','start_frame','label']
FIELDS = ('output','cell','seed','run')
SCENES = {'all':None,'ego_stopped':('ego_motion','stopped'),
          'pedestrian_stationary':('pedestrian_motion','stationary')}
PRECISION_MODES = ('fp32_seed0','fp16_seed0','fp32_seed1')


def table(folder,name,rows):
    pd.DataFrame(rows).to_csv(folder/(name+'.csv'),index=False,float_format='%.17g')


def load(jobs):
    records, frames, histories, groups, settings = [], {}, [], [], []
    for j in jobs:
        fields = {key:getattr(j,key) for key in FIELDS}
        details = json.loads((j.evaluation/'complete.json').read_text())
        frame = pd.read_csv(j.evaluation/'windows.csv',float_precision='round_trip')
        assert len(frame)==details['N'] and details['evaluation_seed']==0
        assert (j.checkpoint.is_file() and c.sha(j.checkpoint)==details['checkpoint_sha256'])
        metrics = c.metrics(frame)
        assert all(abs(metrics[k]-details[k])<1e-9 for k in METRICS)
        launch = json.loads((j.run_dir/'launch.json').read_text())
        frames[j] = frame
        records.append({**fields,**metrics,'N':len(frame),'reused':bool(j.prior),
                        **{k:details[k] for k in ('checkpoint_sha256','training_seconds','evaluation_seconds',
                                                 'noise_sha256')},
                        'evaluation_commit':details.get('evaluation_commit',details.get('commit_id')),
                        'training_commit':launch['commit_id']})
        groups.extend({**fields,**g} for g in c.grouped(frame))
        histories.extend({**h,**fields} for h in learning_curve(j.run,j.cell,j.seed))
        settings.append({**fields,'training_commit':launch['commit_id'],'config':launch['config']})
    return pd.DataFrame(records), frames, pd.DataFrame(histories), groups, settings


def contrast(frames, output, candidate, control, seeds, scene):
    pairs=[]
    for seed in seeds:
        a,b=[frames[Job(output,cell,seed)] for cell in (control,candidate)]
        pd.testing.assert_frame_equal(a[IDENTITY],b[IDENTITY])
        if scene:
            key,value=scene
            assert a[key].equals(b[key])
            a,b=a[a[key]==value],b[b[key]==value]
        pair=a[IDENTITY].copy()
        for name,f in [('base',a),('candidate',b)]:
            for metric in ('ADE','FDE','score'):
                pair[name+'_'+metric]=f[metric]
        pairs.append(pair.reset_index(drop=True))
    return pairs


def effects(frames, stages):
    definitions=[]
    if 'B' in stages:
        definitions.append(('B',15,MOBILE,TRAJ,tuple(range(8))))
    if 'C' in stages:
        definitions.extend(('C',out,cell,TRAJ,(0,1,2)) for out in (15,30,45)
                           for cell in (MOBILE,MOBILE_LCF)
                           if not (out==15 and cell==MOBILE_LCF and 'A' not in stages))
    if 'A' in stages:
        definitions.extend(('A',15,cell,base,(0,1,2)) for cell,base in
                           [(MOBILE_LCF,CONV),(OLD_LCF,CONV),(MOBILE_LCF,OLD_LCF),
                            (MOBILE_LCF,LCF),(OLD_LCF,LCF),(CONV,LCF)])
    rows=[]
    for stage,output,cell,base,seeds in definitions:
        for label,restriction in SCENES.items():
            pairs=contrast(frames,output,cell,base,seeds,restriction)
            groups=[(str(s),[f]) for s,f in zip(seeds,pairs)]+[('mean',pairs)]
            for seed,group in groups:
                delta,lo,hi,n,nv = cluster_bootstrap(group,'base','candidate')
                for k,metric in enumerate(METRICS):
                    rows.append(dict(stage=stage,output=output,cell=cell,reference=base,seed=seed,
                                     seed_count=len(group),scene=label,metric=metric,delta=delta[k],
                                     low95=lo[k],high95=hi[k],N=n,videos=nv))
    return pd.DataFrame(rows)


def precision_tables(dest,jobs):
    all_windows, summary, pairs, extreme, digests=[],[],[],[],[]
    for job in jobs:
        folder=OUT/'precision'/job.run
        frame=pd.read_csv(folder/'windows.csv',float_precision='round_trip')
        info=json.loads((folder/'complete.json').read_text())
        fields={key:getattr(job,key) for key in FIELDS}
        assert len(frame)==info['N']==616
        all_windows.append(frame.assign(**fields))
        digests.append(info)
        for mode in PRECISION_MODES:
            flags=frame[mode+'_nan'] | frame[mode+'_inf']
            clean=frame.loc[~flags,['label',*[mode+'_'+m for m in ('ADE','FDE','score')]]]
            stats=c.metrics(clean.rename(columns=lambda k:k.removeprefix(mode+'_'))) if len(clean) else {}
            summary.append({**fields,'mode':mode,**stats,'N':len(frame),
                            'nan_windows':int(frame[mode+'_nan'].sum()),
                            'inf_windows':int(frame[mode+'_inf'].sum())})
        for mode in PRECISION_MODES[1:]:
            if frame[[mode+'_ADE',mode+'_FDE',mode+'_score']].notna().all(axis=1).any():
                delta,lo,hi,n,nv=cluster_bootstrap([frame],'fp32_seed0',mode)
                for i,metric in enumerate(METRICS):
                    pairs.append(dict(**fields,mode=mode,metric=metric,delta=delta[i],
                                      low95=lo[i],high95=hi[i],N=n,videos=nv))
            for key in ('max_path_delta_px','max_prob_delta'):
                col=mode+'_'+key
                q=frame[col].dropna()
                extreme.append(dict(**fields,mode=mode,measurement=key,N=len(q),median=q.median(),
                                    P99=q.quantile(.99),maximum=q.max()))
    pd.concat(all_windows,ignore_index=True).to_csv(dest/'precision_windows.csv',index=False)
    table(dest,'precision_summary',summary)
    table(dest,'precision_paired_bootstrap',pairs)
    table(dest,'precision_output_deviation',extreme)
    c.atomic(dest/'precision_protocol.json',digests)
    for name in ('latency_samples.csv','latency_summary.csv','online_checks.csv','complete.json'):
        from shutil import copyfile
        copyfile(OUT/'pipeline'/name,dest/('latency_protocol.json' if name=='complete.json' else name))


def plots(dest,epochs,paired):
    c.plot_setup()
    import matplotlib.pyplot as plt
    for output,g in epochs.groupby('output'):
        cells=list(g.cell.unique())
        fig,axes=plt.subplots(len(cells),2,figsize=(10,2.35*len(cells)),squeeze=False)
        for (cell,p),(ax,bx) in zip(g.groupby('cell',sort=False),axes):
            for seed,s in p.groupby('seed'):
                (line,)=ax.plot(s.epoch,s.val_ADE,label=str(seed))
                best=s[s.is_best_checkpoint]
                ax.scatter(best.epoch,best.val_ADE,color=line.get_color(),marker='*',s=30)
                bx.plot(s.epoch,s.train_loss,color=line.get_color())
            ax.set(ylabel=cell+'\nADE (px)',xlabel='Epoch')
            bx.set(ylabel='Train loss',xlabel='Epoch')
            bx.set_yscale('symlog',linthresh=1)
        axes[0,0].legend(title='Training seed',fontsize=7,ncol=4)
        fig.tight_layout()
        fig.savefig(dest/f'learning_curves_out{output}.png',dpi=150)
        plt.close(fig)
    if not paired[paired.stage=='C'].empty:
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for metric,ax in zip(('ADE','FDE'),axes):
            data=paired[(paired.stage=='C')&(paired.scene=='all')&(paired.metric==metric)]
            for cell,color,shift in [(MOBILE,'#0072B2',-.026),(MOBILE_LCF,'#D55E00',.026)]:
                subset=data[data.cell==cell]
                mean=subset[subset.seed=='mean'].sort_values('output')
                seed=subset[subset.seed!='mean']
                ax.scatter(seed.output/30+shift,-seed.delta,color=color,alpha=.4,s=12)
                ax.errorbar(mean.output/30+shift,-mean.delta,
                            yerr=[mean.high95-mean.delta,mean.delta-mean.low95],fmt='o-',
                            color=color,label='MobileNet + LCF' if cell==MOBILE_LCF else 'MobileNet')
            ax.axhline(0,color='0.45',linewidth=.8)
            ax.set(xlabel='Prediction horizon (s)',ylabel=metric+' improvement (px)',xticks=[.5,1,1.5])
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(dest/'prediction_horizon_image_improvement.png',dpi=160)
        plt.close(fig)


def report(stage):
    preflight=plan()
    dest=OUT/('final' if stage=='final' else 'part_'+stage)
    dest.mkdir(exist_ok=True)
    scopes=list(STAGES) if stage=='final' else [stage] if stage!='D' else []
    if stage=='C':
        # Include the seed 0–2 0.5 s LCF-off references for the interim horizon plot.
        existing=[Job(15,cell,s) for cell in (TRAJ,MOBILE) for s in range(3)]
    elif stage in ('B','final'):
        existing=[Job(15,cell,s) for cell in (TRAJ,MOBILE) for s in range(3)]
    else:
        existing=[]
    if 'A' in scopes:
        existing += [Job(15,LCF,s) for s in range(3)]+[Job(15,CONV,0)]
    if scopes:
        jobs=existing+[Job(*row) for scope in scopes for row in STAGES[scope]]
        summary,frames,epochs,groups,settings=load(jobs)
        assert len(jobs)==len(frames)==len(summary) and len(epochs)==len(jobs)*22
        # The SHA includes only active VAE draws. Compare it within each LCF setting.
        for (_,attr), rows in summary.assign(lcf=summary.cell.isin([MOBILE_LCF,OLD_LCF,LCF,CONV])).groupby(['output','lcf']):
            assert rows.noise_sha256.nunique()==1
        summary.to_csv(dest/'summary.csv',index=False)
        by=summary.groupby(['output','cell'])
        by[list(METRICS)].agg(['count','mean','std']).stack(0,future_stack=True).to_csv(dest/'mean_sd.csv')
        windows=pd.concat([f.assign(**{k:getattr(j,k) for k in FIELDS}) for j,f in frames.items()],ignore_index=True)
        windows.to_csv(dest/'validation_windows.csv',index=False,float_format='%.17g')
        epochs.to_csv(dest/'epoch_curves.csv',index=False)
        table(dest,'scene_ade',groups)
        paired=effects(frames,scopes)
        paired.to_csv(dest/'paired_bootstrap.csv',index=False)
        c.atomic(dest/'run_settings.json',settings)
        plots(dest,epochs,paired)
    if stage in ('D','A','final'):
        precision=[Job(15,MOBILE,s) for s in range(3)]
        if stage!='D':
            precision.extend(Job(15,cell,s) for cell in (MOBILE_LCF,OLD_LCF) for s in range(3))
        precision_tables(dest,precision)
    c.atomic(dest/'preflight.json',preflight)
    paragraphs=[
        '# PTINet 提案 2 · 完整 JAAD 图像分支补充验证',
        f'汇报范围为 {stage}，源码 commit `{preflight["commit"]}`，基于 `{preflight["parent"]}`。'
        '只读取完整训练集和 validation。训练 FP32、batch 2、22 epoch、lr 0.001、关闭光流，'
        '按训练中最低 val ADE 保留 checkpoint。最终评价使用 eval 模式、FP32、固定外部 VAE 噪声 seed 0，保留最后一批。'
        '已有 checkpoint 沿用并校验 SHA256。配置、实际训练和评价耗时分别见 run_settings.json 和 summary.csv。',
        'MobileNetV3-Small 使用 ImageNet 预训练后全量微调，接 GRU 及原有投影。'
        '整图使用 W240×H426、PIL bicubic；在 16 个观测帧内取最新或最旧 5 帧。'
        '训练复用 RGB uint8 缓存。preflight.json 列出缓存硬链接复用、新增数和各时长新旧输入逐像素校验。',
        'paired_bootstrap.csv 报告方法减对照，负 ADE/FDE 表示误差更小。'
        '每次 10,000 抽、整视频聚类、同一抽样权重用于同一对照的所有 seed，区间对应固定训练 seed 集合。'
        '每个 seed 和 seed 等权平均均列出。PR-AUC 按 average precision 计算，F1 与 Accuracy 阈值为严格大于 0.5。'
        '分场景使用既有标签规则，行人观测期首末中心距离 >5 px 记为移动，自车按多数帧动作分类。'
        '时长图使用各时长的完整 validation，三个时长的窗口数可能不同，图中改善等于配对差取负。'
        '0.5 秒跨时长图统一用 seed 0–2，第 B 部分单独给出 8 个 seed。1.0 和 1.5 秒未训练 ConvLSTM。',
        'D 的 FP16 沿用半精度权重和输入、VAE 辅助损失归约及轨迹积分用 FP32。'
        '同一 checkpoint 和窗口共享同一组 FP32 噪声，另以 FP32 seed 1 测采样波动。'
        '完整流程从解码后的 RGB 和轨迹输入在内存中的时刻计，含缩放、转 tensor、GPU 同步传输及 forward，'
        'ImageNet 归一化在模型内并计入 forward。在线模式计入一个新帧、GRU 和缓存更新，旧四帧的已算特征在计时前准备。'
        '硬盘读取、PNG 解码和外部检测跟踪不计时。每档 50 次预热和 100 次同步计时，分开列 FP32 和 FP16。'
        'D 中间报告先评价已存在的第 1 组；A 的六个 MobileNet 模型的精度检查随训练补齐。',
    ]
    if scopes:
        paragraphs.append('## 本阶段指标\n\n'+summary.groupby(['output','cell'])[list(METRICS)].mean().round(4).to_string())
        relevant=paired[(paired.seed=='mean')&(paired.scene=='all')&paired.metric.isin(['ADE','FDE'])]
        paragraphs.append('## 配对差与 95% 区间\n\n'+relevant.drop(columns=['seed','scene','videos']).round(4).to_string(index=False))
    if stage in ('D','A','final'):
        precision=pd.read_csv(dest/'precision_summary.csv')
        latency=pd.read_csv(dest/'latency_summary.csv')
        paragraphs.append('## 完整流程时间（毫秒）\n\n'+latency[['mode','median_total_ms','P90_total_ms']].round(3).to_string(index=False))
        paragraphs.append(f'检查了 {len(precision)//3} 个 MobileNet checkpoint 的三个推论分支。'
                          f'各分支有 NaN 的窗口累计 {precision.nan_windows.sum()}，有 Inf 的窗口累计 {precision.inf_windows.sum()}。')
    for i,p in enumerate(paragraphs):
        if '\n\n' in p:
            head,body=p.split('\n\n',1)
            paragraphs[i]=head+'\n\n```text\n'+body+'\n```'
    (dest/'README.md').write_text('\n\n'.join(paragraphs)+'\n')
    if stage=='final':
        zip_path=OUT/'PTINet_提案2_完整数据图像补充验证.zip'
        tmp=zip_path.with_suffix('.partial')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
            for p in sorted(dest.iterdir()):
                assert p.is_file() and p.stat().st_size>0
                archive.write(p,p.name)
        with zipfile.ZipFile(tmp) as archive:
            assert archive.testzip() is None
        tmp.replace(zip_path)
    print('REPORT_READY',dest,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['D','B','C','A','final'])
    report(parser.parse_args().stage)
