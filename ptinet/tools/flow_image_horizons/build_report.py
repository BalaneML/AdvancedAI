"""Build the validation-only Part 2 report and sharing archive."""
import json
import sys
import zipfile

import numpy as np
import pandas as pd

from horizons import (FOLLOW,HORIZONS,IDENTITY,METRICS,NOFLOW_MOBILE,FLOW_CONV,
                      OUT,PART1,ROOT,c,checkpoint,config,learning_curve,name,plan,read)

sys.path.insert(0,str(ROOT/'scripts/fp16_eval'))
from stats import cluster_bootstrap

CELLS=(FLOW_CONV,NOFLOW_MOBILE)


def load(prepared):
    prior=pd.read_csv(PART1/'summary.csv').set_index(['cell','seed'])
    prior_frames=pd.read_csv(PART1/'validation_windows.csv',float_precision='round_trip')
    old_curves=pd.read_csv(PART1/'epoch_curves.csv',float_precision='round_trip')
    summaries,frames,curves,groups,settings=[],{},[],[],[]
    for output in (15,30,45):
        for seed in range(3):
            for cell in CELLS:
                mobile=cell==NOFLOW_MOBILE
                if output==15:
                    saved=prior.loc[cell,seed]
                    run=saved.run
                    frame=prior_frames[(prior_frames.cell==cell)&(prior_frames.seed==seed)].reset_index(drop=True)
                    history=old_curves[(old_curves.cell==cell)&(old_curves.seed==seed)].to_dict('records')
                    cfg=next(row['config'] for row in read(PART1/'run_settings.json') if row['run']==run)
                    expected_n=616
                    timing=float(saved.train_seconds),float(saved.eval_seconds)
                    versions=saved.training_commit,saved.evaluation_commit
                    weight=saved.checkpoint_sha256
                    reused=True
                    noise=None # The Part 1 bundle already checked shared FP32 noise.
                    eval_reused=True
                else:
                    run=name(output,seed,mobile)
                    mark=prepared['reused'].get(run,{})
                    reused=bool(mark)
                    eval_reused=mark.get('evaluation_reused',False)
                    folder=(FOLLOW.parent if eval_reused else OUT)/run
                    saved=read(folder/'complete.json')
                    frame=pd.read_csv(folder/'windows.csv',float_precision='round_trip')
                    assert saved['evaluation_seed']==0 and saved['test_read'] is False
                    noise=saved['noise_sha256']
                    assert noise==prepared['noise_sha256'][str(output)]
                    expected_n=HORIZONS[output][1]
                    timing=saved['training_seconds'],saved['evaluation_seconds']
                    versions=saved['training_commit'],saved['evaluation_commit']
                    weight=saved['checkpoint_sha256']
                    cfg=config(run)
                    assert cfg['seed']==seed and cfg['output']==output and cfg['use_attribute']
                    assert cfg['use_image'] and cfg['use_opticalflow']!=mobile
                    history=learning_curve(run,cell,seed)
                assert len(frame)==expected_n and len(history)==22
                assert weight==c.sha(checkpoint(run))
                if (output,FLOW_CONV,0) in frames:
                    pd.testing.assert_frame_equal(frame[IDENTITY],frames[output,FLOW_CONV,0][IDENTITY])
                fields=dict(output=output,seconds=output/30,cell=cell,seed=seed,run=run)
                summary=c.metrics(frame)
                assert all(abs(summary[k]-saved[k])<1e-9 for k in METRICS)
                summaries.append(dict(**fields,**summary,N=expected_n,
                                      training_reused=reused,evaluation_reused=eval_reused,
                                      training_seconds=timing[0],evaluation_seconds=timing[1],
                                      training_commit=versions[0],evaluation_commit=versions[1],
                                      checkpoint_sha256=weight,noise_sha256=noise))
                frames[output,cell,seed]=frame
                curves.extend({**r,**fields} for r in history)
                groups.extend({**fields,**g} for g in c.grouped(frame))
                settings.append(dict(**fields,config=cfg,checkpoint_sha256=weight,
                                     training_commit=versions[0],evaluation_commit=versions[1]))
    return pd.DataFrame(summaries),frames,pd.DataFrame(curves),pd.DataFrame(groups),settings


def paired(frames):
    rows=[]
    for output in (15,30,45):
        data=[]
        for seed in range(3):
            ref=frames[output,FLOW_CONV,seed]
            candidate=frames[output,NOFLOW_MOBILE,seed]
            frame=ref[IDENTITY].copy()
            for k in ('ADE','FDE','score'):
                frame['baseline_'+k]=ref[k]
                frame['candidate_'+k]=candidate[k]
            data.append(frame)
        for seed,group in [(str(i),[p]) for i,p in enumerate(data)]+[('mean',data)]:
            delta,lo,hi,n,videos=cluster_bootstrap(group,'baseline','candidate')
            for i,metric in enumerate(METRICS):
                rows.append(dict(output=output,seconds=output/30,seed=seed,seed_count=len(group),
                                 metric=metric,N=n,videos=videos,delta=delta[i],low95=lo[i],high95=hi[i]))
    return pd.DataFrame(rows)


def across_horizons(summary,relative):
    output_rows=[]
    for output,g in summary.groupby('output'):
        entry=dict(output=output,seconds=output/30,N=int(g.N.iloc[0]),seed_count=3)
        for m in ('ADE','FDE'):
            for cell,k in [(FLOW_CONV,'original'),(NOFLOW_MOBILE,'final_scheme')]:
                v=g[g.cell==cell][m]
                entry.update({f'{k}_{m}_mean':v.mean(),f'{k}_{m}_SD':v.std(ddof=1)})
            one=relative[(relative.output==output)&(relative.seed=='mean')&(relative.metric==m)].iloc[0]
            entry.update({f'{m}_delta':one.delta,f'{m}_low95':one.low95,f'{m}_high95':one.high95})
        output_rows.append(entry)
    return pd.DataFrame(output_rows)


def plots(dest,epochs,effects):
    c.plot_setup()
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,2,figsize=(9,4),sharex=True)
    for metric,ax in zip(('ADE','FDE'),axes):
        rows=effects[effects.metric==metric]
        mean=rows[rows.seed=='mean'].sort_values('seconds')
        for seed,g in rows[rows.seed!='mean'].groupby('seed'):
            ax.scatter(g.seconds+(int(seed)-1)*.035,g.delta,s=17,alpha=.5,label=f'Seed {seed}')
        ax.errorbar(mean.seconds,mean.delta,yerr=[mean.delta-mean.low95,mean.high95-mean.delta],
                    fmt='o-',color='#172d47',capsize=4,label='Mean, 95% CI')
        ax.axhline(0,color='0.5',linewidth=.8)
        ax.set(xlabel='Prediction horizon (s)',ylabel=f'{metric} difference (px)',xticks=(.5,1.,1.5))
    axes[0].legend(loc='best',fontsize=8)
    fig.tight_layout()
    fig.savefig(dest/'horizon_paired_difference.png',dpi=160)
    plt.close(fig)

    for output,g in epochs.groupby('output'):
        fig,axes=plt.subplots(2,2,figsize=(10,6))
        for cell,axs,title in zip(CELLS,axes,('Original','Final scheme')):
            for seed,series in g[g.cell==cell].groupby('seed'):
                series=series.sort_values('epoch')
                line,=axs[0].plot(series.epoch,series.val_ADE,label=f'Seed {seed}')
                best=series[series.is_best_checkpoint]
                axs[0].scatter(best.epoch,best.val_ADE,marker='*',s=50,color=line.get_color())
                axs[1].plot(series.epoch,series.train_loss,color=line.get_color())
            axs[0].set(ylabel=f'{title} · val ADE (px)',xlabel='Epoch')
            axs[1].set(ylabel=f'{title} · train loss',xlabel='Epoch',yscale='symlog')
        axes[0,0].legend(fontsize=8)
        fig.suptitle(f'JAAD {output/30:g} s · validation ADE and training loss')
        fig.tight_layout()
        fig.savefig(dest/f'learning_curves_out{output}.png',dpi=150)
        plt.close(fig)


def main():
    prepared=plan()
    cache=read(OUT/'flow_completion.json')
    dest=OUT/'part2'
    dest.mkdir(exist_ok=True)
    summary,frames,epochs,scenes,settings=load(prepared)
    assert len(summary)==18 and len(epochs)==18*22
    effects=paired(frames)
    # Use the archived Part 1 numbers as an independent consistency gate.
    old=pd.read_csv(PART1/'paired_bootstrap.csv')
    old=old[old.contrast=='change_both_vs_original']
    check=effects[effects.output==15].merge(old,on=['seed','metric'],suffixes=('_new','_old'))
    assert len(check)==20
    for k in ('delta','low95','high95'):
        np.testing.assert_allclose(check[k+'_new'],check[k+'_old'],rtol=0,atol=1e-12)
    horizons=across_horizons(summary,effects)
    plot_inputs=pd.concat([frame.assign(output=o,cell=cell,seed=s,run=summary.loc[
                           (summary.output==o)&(summary.cell==cell)&(summary.seed==s),'run'].item())
                           for (o,cell,s),frame in frames.items()],ignore_index=True)
    for label,frame in [('summary',summary),('horizon_comparison',horizons),('paired_bootstrap',effects),
                        ('validation_windows',plot_inputs),('epoch_curves',epochs),('scene_ade',scenes)]:
        frame.to_csv(dest/f'{label}.csv',index=False,float_format='%.17g')
    c.atomic(dest/'run_settings.json',settings)
    c.atomic(dest/'preflight.json',prepared)
    c.atomic(dest/'flow_completion.json',cache)
    plots(dest,epochs,effects)
    headline=effects[(effects.seed=='mean')&effects.metric.isin(['ADE','FDE'])]
    timed=summary.assign(training_hours=summary.training_seconds/3600)
    lines=[
        '# PTINet JAAD 第 2 部分 · 1.0 与 1.5 秒',
        '比较原模型（有光流＋ConvLSTM＋LCF）与最终方案（无光流＋MobileNetV3-Small＋GRU＋LCF）。'
        '用完整 JAAD 训练数据，batch 2、22 epoch、lr 0.001。观测 16 帧，预测 15／30／45 帧。'
        '两种模型均用整图 W240×H426。原模型用最旧 5 帧，最终方案用最新 5 帧。仅使用 train 和 validation。',
        f'第 2 部分本地 commit `{prepared["commit"]}`，基于第 1 部分 `{prepared["parent"]}`。'
        '新训练原模型 6 次，按 1.5 秒 seed 0、1、2 后接 1.0 秒 seed 0、1、2。'
        '沿用已完成的 6 个长时长 MobileNet checkpoint。'
        f'其中 {sum(m["evaluation_reused"] for m in prepared["reused"].values())} 个复用既有评价，其余按同一协议重新评价。'
        '0.5 秒直接沿用第 1 部分的同组对照。未访问 test，未重测推理时间。',
        '每次训练按最低验证 ADE 选 checkpoint。最终评价为 FP32、外部 VAE 噪声 seed 0、batch 2，保留末尾不足一批的窗口。'
        '同一预测时长内对齐两组的验证窗口顺序、标签与噪声 SHA256。'
        '训练中的验证沿用原训练代码的 drop_last，因此奇数窗口时末条只用于最终评价。',
        '配对差为最终方案减原模型。ADE/FDE 为负表示最终方案的误差更小。'
        '视频聚类 bootstrap 使用 10,000 次抽样，并对同一时长的各 seed 使用相同的抽样视频权重，'
        '三 seed 差值等权平均。区间反映固定的这三个训练 seed 下验证视频的变化。'
        '三个时长分别使用可用的验证窗口，表内差值按时长独立估计。'
        'F1、Accuracy 的阈值严格大于 0.5，PR-AUC 按 average precision 计算。',
        f'原 960×540 RGBA 彩色光流缓存所需并集为 {cache["required_unique"]:,} 张，补算 {cache["computed_total"]:,} 张。'
        f'本次补算阶段用时 {cache["elapsed_seconds"]:.1f} 秒。按时长分开统计见 flow_completion.json。'
        '如中断后续补，补算时间以最后一次作业记录单列。生成采用原版 RAFT-things、FP32、20 iter、相同帧对和色轮。',
        '训练耗时为每次完整训练的墙钟时间，训练中断时可包含暂停；逐模型见 summary.csv。'
        '学习曲线星标为所选 epoch，原始训练损失和验证 ADE 在 epoch_curves.csv。逐窗口结果见 validation_windows.csv。',
        '## 三个预测时长的配对结果\n\n```text\n'+headline[['seconds','N','metric','delta','low95','high95']].round(4).to_string(index=False)+'\n```',
        '## 每个模型的指标和训练用时\n\n```text\n'+timed[['seconds','cell','seed','N',*METRICS,'training_hours','training_reused','evaluation_reused']].round(4).to_string(index=False)+'\n```',
    ]
    (dest/'README.md').write_text('\n\n'.join(lines)+'\n')
    target=OUT/'PTINet_JAAD_第2部分_长时长原模型对照.zip'
    temp=target.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for item in sorted(dest.iterdir()):
            assert item.is_file() and item.stat().st_size
            z.write(item,item.name)
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
    temp.replace(target)
    print('REPORT_READY',target,flush=True)


if __name__=='__main__':
    main()
