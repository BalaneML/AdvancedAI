"""Assemble the 12-cell-seed validation bundle and shared-video contrasts."""
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

from study import (ROOT,OUT,FOLLOW,FP16,D1,ORDER,IDENTITY,METRICS,FLOW_CONV,FLOW_MOBILE,
                   NOFLOW_CONV,NOFLOW_MOBILE,c,checkpoint,config,learning_curve,plan,run_name)
sys.path.insert(0,str(ROOT/'scripts/fp16_eval'))
from stats import cluster_bootstrap

LABEL={FLOW_CONV:'ConvLSTM + flow',FLOW_MOBILE:'MobileNet + flow',
       NOFLOW_CONV:'ConvLSTM',NOFLOW_MOBILE:'MobileNet'}
CONTRASTS=[
    ('remove_flow_convlstm',NOFLOW_CONV,FLOW_CONV),
    ('remove_flow_mobile',NOFLOW_MOBILE,FLOW_MOBILE),
    ('switch_encoder_with_flow',FLOW_MOBILE,FLOW_CONV),
    ('switch_encoder_without_flow',NOFLOW_MOBILE,NOFLOW_CONV),
    ('change_both_vs_original',NOFLOW_MOBILE,FLOW_CONV),
]


def csv(dest,name,value):
    pd.DataFrame(value).to_csv(dest/(name+'.csv'),index=False,float_format='%.17g')


def gather(prepared):
    old=pd.read_csv(FOLLOW/'validation_windows.csv',float_precision='round_trip')
    old_scores=pd.read_csv(FOLLOW/'summary.csv').set_index('run')
    summaries,frames,curves,scenes,settings=[],{},[],[],[]
    for cell in ORDER:
        for seed in range(3):
            run=run_name(cell,seed)
            reused=prepared['reused'].get(run)
            fields=dict(cell=cell,seed=seed,run=run)
            weights_sha=c.sha(checkpoint(run))
            if run==D1:
                folder=FP16/run
                meta=json.loads((folder/'complete.json').read_text())
                telemetry=json.loads((ROOT/'runs'/run/'run_telemetry.json').read_text())
                evaluation_commit=meta['evaluation_commit']
                # D1 predates git; the archived training source matches the baseline snapshot.
                training_commit='pre-git D1'
                training_seconds=telemetry['total_seconds']
                evaluation_seconds=meta['timing_seconds']
                frame=pd.read_csv(folder/'windows.csv',float_precision='round_trip')
                for k in ('ADE','FDE','score'):
                    frame[k]=frame['fp32_seed0_'+k]
                frame=frame[IDENTITY+['pedestrian_displacement_px','ADE','FDE','score']]
            elif reused:
                frame=old[old.run==run].reset_index(drop=True).drop(columns=['output','cell','seed','run'])
                meta=old_scores.loc[run]
                training_commit=meta.training_commit
                evaluation_commit=meta.evaluation_commit
                training_seconds=meta.training_seconds
                evaluation_seconds=meta.evaluation_seconds
            else:
                folder=OUT/run
                meta=json.loads((folder/'complete.json').read_text())
                frame=pd.read_csv(folder/'windows.csv',float_precision='round_trip')
                training_commit=meta['training_commit']
                evaluation_commit=meta['evaluation_commit']
                training_seconds=meta['training_seconds']
                evaluation_seconds=meta['evaluation_seconds']
                assert meta['noise_sha256']==prepared['reused'][D1]['noise_sha256']
                assert training_commit==evaluation_commit==prepared['commit'] and meta['test_read'] is False
            assert len(frame)==616 and weights_sha==meta['checkpoint_sha256'],run
            if frames:
                pd.testing.assert_frame_equal(next(iter(frames.values()))[IDENTITY],frame[IDENTITY])
            frames[cell,seed]=frame
            summaries.append({**fields,**c.metrics(frame),'N':616,'reused':bool(reused),
                'train_seconds':training_seconds,'eval_seconds':evaluation_seconds,'checkpoint_sha256':weights_sha,
                'training_commit':training_commit,'evaluation_commit':evaluation_commit})
            curves.extend({**r,**fields} for r in learning_curve(run,cell,seed))
            scenes.extend({**fields,**r} for r in c.grouped(frame))
            settings.append({**fields,'config':config(run)})
    return pd.DataFrame(summaries),frames,pd.DataFrame(curves),scenes,settings


def pairs(frames):
    out=[]
    for label,cell,base in CONTRASTS:
        data=[]
        for seed in range(3):
            frame=frames[cell,seed][IDENTITY].copy()
            for key in ('ADE','FDE','score'):
                frame['control_'+key]=frames[base,seed][key]
                frame['candidate_'+key]=frames[cell,seed][key]
            data.append(frame)
        for seed,selection in [(str(s),[f]) for s,f in enumerate(data)]+[('mean',data)]:
            delta,lo,hi,n,v=cluster_bootstrap(selection,'control','candidate')
            for k,metric in enumerate(METRICS):
                out.append(dict(contrast=label,cell=cell,reference=base,seed=seed,metric=metric,
                                N=n,videos=v,delta=delta[k],low95=lo[k],high95=hi[k]))
    videos,idx=np.unique(frames[FLOW_CONV,0].video_id.to_numpy(),return_inverse=True)
    nv=len(videos)
    size=np.bincount(idx)
    resamples=np.random.default_rng(0).multinomial(nv,np.full(nv,1/nv),size=10000)
    denominators=resamples@size
    for metric in ('ADE','FDE'):
        signed=[]
        for seed in range(3):
            # Change from removing flow under MobileNet minus the same change under ConvLSTM.
            signed.append((frames[NOFLOW_MOBILE,seed][metric]-frames[FLOW_MOBILE,seed][metric]
                          -frames[NOFLOW_CONV,seed][metric]+frames[FLOW_CONV,seed][metric]).to_numpy())
        for seed,delta in [(str(s),x) for s,x in enumerate(signed)]+[('mean',np.mean(signed,axis=0))]:
            sums=np.bincount(idx,weights=delta,minlength=nv)
            lo,hi=np.quantile((resamples@sums)/denominators,[.025,.975])
            out.append(dict(contrast='interaction',cell='remove_flow_mobile',reference='remove_flow_convlstm',
                            seed=seed,metric=metric,N=len(delta),videos=nv,delta=delta.mean(),low95=lo,high95=hi))
    return pd.DataFrame(out)


def charts(dest,summary,curves,speed):
    c.plot_setup()
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,6.5),sharex=True)
    for ax,cell in zip(axes.flat,ORDER):
        rows=summary[summary.cell==cell].sort_values('seed')
        ade=rows.ADE.to_numpy()
        for s,x in enumerate(ade):
            ax.scatter(x,.38+(s-1)*.12,label=f'Seed {s}',s=38)
        ax.axvline(ade.mean(),color='#333333',linewidth=1)
        timing=speed[(speed.cell==cell)&(speed['mode']=='steady')].iloc[0]
        ax.set(title=LABEL[cell],ylim=(0,1),yticks=[])
        ax.text(.03,.85,f'ADE {ade.mean():.2f} ± {ade.std(ddof=1):.2f} px\nCamera pipeline {timing.median_ms:.1f} ms',
                transform=ax.transAxes,va='top')
    axes[0,0].legend(fontsize=7,loc='lower right')
    for ax in axes[1]: ax.set_xlabel('Validation ADE (px)')
    fig.tight_layout()
    fig.savefig(dest/'ade_latency_2x2.png',dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(4,2,figsize=(10,10))
    for cell,(ax,bx) in zip(ORDER,axes):
        for seed,g in curves[curves.cell==cell].groupby('seed'):
            line,=ax.plot(g.epoch,g.val_ADE,label=f'Seed {seed}')
            best=g[g.is_best_checkpoint]
            ax.scatter(best.epoch,best.val_ADE,marker='*',color=line.get_color())
            bx.plot(g.epoch,g.train_loss,color=line.get_color())
        ax.set(ylabel=LABEL[cell]+'\nADE (px)')
        bx.set(ylabel='Train loss',yscale='log')
    axes[0,0].legend(fontsize=7)
    for ax in axes[-1]: ax.set_xlabel('Epoch')
    fig.tight_layout()
    fig.savefig(dest/'learning_curves.png',dpi=150)
    plt.close(fig)


def main():
    prepared=plan()
    out=OUT/'part1'
    out.mkdir(exist_ok=True)
    summary,frames,curves,scenes,settings=gather(prepared)
    assert len(summary)==12 and len(curves)==22*12
    contrast=pairs(frames)
    speed=pd.read_csv(OUT/'latency_summary.csv')
    means=summary.groupby('cell')[list(METRICS)].agg(['mean','std'])
    seed1_2=summary[(summary.cell==FLOW_CONV)&(summary.seed!=0)].train_seconds
    estimates=[]
    for output,train_n,val_n in [(30,1887,571),(45,1773,531)]:
        ratio=(train_n+val_n)/(2006+616)
        estimates.append(dict(output=output,train_windows_reference=train_n,val_windows_reference=val_n,
                         estimated_three_runs_hours_low=3*seed1_2.min()*ratio/3600,
                         estimated_three_runs_hours_high=3*seed1_2.max()*ratio*1.2/3600))
    estimate=pd.DataFrame(estimates)
    summary.to_csv(out/'summary.csv',index=False)
    means.stack(0,future_stack=True).to_csv(out/'mean_sd.csv')
    csv(out,'validation_windows',pd.concat([f.assign(cell=cell,seed=s,run=run_name(cell,s))
                                        for (cell,s),f in frames.items()],ignore_index=True))
    csv(out,'scene_ade',scenes)
    csv(out,'epoch_curves',curves)
    csv(out,'paired_bootstrap',contrast)
    csv(out,'part2_training_time_estimate',estimate)
    c.atomic(out/'run_settings.json',settings)
    for file in ('preflight.json','latency_samples.csv','latency_summary.csv','latency_protocol.json','first_run.json'):
        (out/file).write_bytes((OUT/file).read_bytes())
    charts(out,summary,curves,speed)
    readable=summary[['cell','seed','ADE','FDE','F1','Accuracy','PR_AUC','N','reused']].round(4)
    lines=[
        '# JAAD 光流 × 图像编码器 2×2 · 第 1 部分',
        f'本地代码 `{prepared["commit"]}`，基于 `{prepared["parent"]}`。只用完整 JAAD train 与 validation。'
        '输入 16 帧、预测 15 帧（0.5 秒），2006 个训练窗口、616 个验证窗口。'
        '四格统一开 LCF，batch 2、22 epoch、lr 0.001，按训练内最低 val ADE 选 checkpoint；最终评价 FP32，'
        '共享外部 VAE 噪声 seed 0。每格 3 个训练 seed。沿用 7 个已有 checkpoint 和逐窗口评价，新训练 5 次。未启动第 2 部分。',
        'ConvLSTM 用最旧 5 帧；MobileNetV3-Small 使用 ImageNet 预训练后全量微调，GRU 接原预测头，使用最新 5 帧。'
        '两者都用整图 W240×H426。新训练复用之前逐元素核对过的 RGB 读取优化。'
        '有光流格使用相同的官方 RAFT 960×540 RGBA 缓存和原 ResNet-50 光流分支。未重算缓存。'
        'D1 使用此前 FP16 检查里的 FP32 同噪声结果，其他已有格子使用补充验证 A 的中间结果。'
        '窗口顺序、训练设置、seed、checkpoint 校验及光流缓存覆盖见 preflight.json。',
        '配对差为候选减对照。交互作用为 MobileNet 下去掉光流的配对差减去 ConvLSTM 下相同的配对差。'
        '95% CI 来自 10,000 次整视频聚类 bootstrap，同一抽样用于所有配对和 seed。'
        'PR-AUC 使用 average precision，F1 和 Accuracy 使用 0.5 阈值。逐窗口和分场景保留 N。',
        '时间在同一张 RX 9070 XT、batch 1、FP32 上计，30 次预热后记录 100 个样本。'
        '纯模型含 GPU forward，完整流程从解码后的原始帧及已有轨迹特征在内存中时开始，含缩放、归一化、传输、RAFT 与模型。'
        '主表的稳态结果对有光流格现场算一个新 RAFT 帧对，复用 15 张历史光流；另实测冷启动每窗口完整算 16 个帧对。'
        '沿用原光流 t→t+1 定义，稳态最晚的光流需要下一帧到达；视频末尾按原规则用前一帧。表内只计计算时间。'
        '模型时间、稳态与冷启动时间均含逐样本记录。实际训练/评价秒数见 summary.csv，学习曲线星号标最佳 checkpoint。',
        '第 2 部分耗时按新跑的两个原模型实际耗时及 1.0/1.5 秒已有的窗口数比例外推，上限给长解码和变动留 20% 余量。'
        '估算仅包含训练，缺失光流补算和评价需等确认方案后核定。',
        '## 逐 seed 指标\n\n```text\n'+readable.to_string(index=False)+'\n```',
        '## 三 seed 配对差值\n\n```text\n'+contrast[(contrast.seed=='mean')&contrast.metric.isin(['ADE','FDE'])][
                  ['contrast','metric','delta','low95','high95']].round(4).to_string(index=False)+'\n```',
        '## 推论时间（毫秒）\n\n```text\n'+speed.round(2).to_string(index=False)+'\n```',
        '## 第 2 部分训练估时\n\n```text\n'+estimate.round(2).to_string(index=False)+'\n```',
    ]
    (out/'README.md').write_text('\n\n'.join(lines)+'\n')
    final=OUT/'PTINet_JAAD_光流与图像编码器_2x2_第1部分.zip'
    tmp=final.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as bundle:
        for file in sorted(out.iterdir()):
            bundle.write(file,file.name)
    with zipfile.ZipFile(tmp) as bundle:
        assert bundle.testzip() is None
    tmp.replace(final)
    print('REPORT_READY',final,flush=True)


if __name__=='__main__':
    main()
