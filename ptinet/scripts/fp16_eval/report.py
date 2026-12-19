"""Package reproducible validation metrics and paired numerical differences."""
import json
import os
from pathlib import Path
import zipfile

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[2] / 'reports/flow_study/.matplotlib_cache'))
from protocol import A_MODELS, COUNT, OUT, ROOT, PARENT, b_name, b_config, c, full_config
from stats import cluster_bootstrap
import numpy as np
import pandas as pd

METRICS=['ADE','FDE','F1','Accuracy','PR_AUC']
MODES=('fp32_seed0','fp16_seed0','fp32_seed1')
MODES_PAIR={'precision':('fp32_seed0','fp16_seed0'),
            'sampling':('fp32_seed0','fp32_seed1')}
DELTA_COLS=('maximum_trajectory_delta_px','maximum_probability_delta')

def cases():
    for cell,name in A_MODELS.items():
        cfg,cp=full_config(cell)
        yield 'A',cell,name,cfg,cp
    for output in COUNT:
        for seed in range(3):
            cfg,cp,_=b_config(output,seed)
            yield 'B','image_noflow',b_name(output,seed),cfg,cp

def metrics_for(frame, mode):
    result=frame[['label',*(f'{mode}_{key}' for key in ('ADE','FDE','score'))]].rename(
        columns={f'{mode}_{key}':key for key in ('ADE','FDE','score')}).dropna()
    assert len(result)
    return c.metrics(result),result

def records():
    summaries, scenes, extrema, distributions, audit, detailed, pairs, settings = ([] for _ in range(8))
    for scope, cell, name, cfg, cp in cases():
        case=json.loads((OUT/name/'complete.json').read_text())
        frame=pd.read_csv(OUT/name/'windows.csv',float_precision='round_trip')
        horizon=cfg['output']/30
        fields=dict(scope=scope,condition=cell,run=name,horizon_s=horizon,training_seed=cfg['seed'])
        assert case['scope']==scope and case['checkpoint_sha256']==c.sha(cp)
        assert len(frame)==case['N']==COUNT[cfg['output']]
        assert list(frame.series_index)==list(range(len(frame)))
        training=case['training'] or {}
        audit.append({**fields, 'evaluation_commit':case['evaluation_commit'], 'checkpoint_sha256':case['checkpoint_sha256'],
                      'noise_seed0_sha256':case['paired_noise_sha256']['0'],'noise_seed1_sha256':case['paired_noise_sha256']['1'],
                      'training_commit':training.get('commit_id'),'training_started_at':training.get('started_at'),
                      'training_finished_at':training.get('finished_at'),'training_seconds':training.get('elapsed_seconds'),
                      'evaluation_seconds':case['timing_seconds']})
        safe_cfg=dict(cfg)
        for path_key in ('data_dir','out_dir','study_report'):
            if path_key in safe_cfg:
                safe_cfg[path_key]=str(Path(cfg[path_key]).resolve().relative_to(ROOT))
        settings.append({**fields,'config':safe_cfg,'checkpoint':str(cp.relative_to(ROOT)),
                         'checkpoint_sha256':case['checkpoint_sha256']})
        for mode in MODES:
            aggregate, usable=metrics_for(frame,mode)
            summaries.append({**fields,'mode':mode,'N':len(frame),'N_usable':len(usable),
                              'nan_windows':int(frame[mode+'_nan'].sum()),
                              'inf_windows':int(frame[mode+'_inf'].sum()),**aggregate})
            annotated=frame[['pedestrian_motion','ego_motion']].join(usable,how='inner')
            scenes.extend({**fields,'mode':mode,**group} for group in c.grouped(annotated))
        for comparison in MODES_PAIR:
            for suffix in DELTA_COLS:
                key=f'{comparison}_{suffix}'
                values=frame[key].dropna()
                assert len(values)
                distributions.append({**fields,'comparison':comparison,'quantity':suffix,'N':len(values),
                   'median':float(values.median()),'P99':float(values.quantile(.99)),'maximum':float(values.max())})
                for _,r in frame.nlargest(10,key).iterrows():
                    identity={k:r[k] for k in ['series_index','video_id','start_frame','dataset_id','label','ego_motion','pedestrian_motion']}
                    extrema.append({**fields,'comparison':comparison,'quantity':suffix,**identity,'maximum_difference':r[key]})
        detailed.append(frame.assign(**fields))
        pairs.append((fields,frame))
    return (pd.DataFrame(summaries), pd.DataFrame(scenes), pd.DataFrame(extrema),
            pd.DataFrame(distributions),pd.DataFrame(audit),pd.concat(detailed,ignore_index=True),pairs,settings)

def compare(pairs, summaries):
    rows=[]
    baseline=summaries[(summaries.scope=='B') & (summaries['mode']=='fp32_seed0')]
    sd=baseline.groupby('horizon_s')[METRICS].std(ddof=1)
    groups=[(fields,[frame]) for fields,frame in pairs]
    for horizon in (.5,1.,1.5):
        frames=[frame for f,frame in pairs if f['scope']=='B' and f['horizon_s']==horizon]
        assert len(frames)==3
        groups.append((dict(scope='B',condition='image_noflow',run='mean_of_3_training_seeds',
                            horizon_s=horizon,training_seed='mean_3'),frames))
    for fields,frames in groups:
        for comparison,(a,b) in MODES_PAIR.items():
            result,loh,hih,n,videos=cluster_bootstrap(frames,a,b)
            for metric,delta,lo,hi in zip(METRICS,result,loh,hih):
                deviation=float(sd.loc[fields['horizon_s'],metric]) if fields['scope']=='B' else None
                ratio=abs(delta)/deviation if deviation is not None and deviation>0 else None
                rows.append({**fields,'comparison':comparison,'metric':metric,'candidate_minus_reference':delta,
                             'CI95_low':lo,'CI95_high':hi,'paired_N':n,'validation_videos':videos,
                             'FP32_training_seed_SD':deviation,'absolute_delta_divided_by_seed_SD':ratio})
    return pd.DataFrame(rows)

def figures(summaries,windows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fp=summaries[(summaries.scope=='B') & summaries['mode'].isin(MODES[:2])]
    fig, axes=plt.subplots(2,3,figsize=(10.5,6.5),layout='constrained')
    for i,metric in enumerate(('ADE','FDE')):
        for j,h in enumerate((.5,1.,1.5)):
            axis=axes[i,j]
            cell=fp[fp.horizon_s==h]
            for seed,color in zip(range(3),('#226e91','#ac5729','#496d40')):
                v=cell[cell.training_seed==seed].set_index('mode').loc[list(MODES[:2]),metric]
                axis.plot([0,1],v,'o-',label=f'Train seed {seed}',color=color)
            axis.set(xticks=[0,1],xticklabels=['FP32','FP16'],ylabel=f'{metric} (px)',
                     title=f'{h:.1f} s · N={int(cell.N.iloc[0])}')
            axis.grid(axis='y',alpha=.25)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Small JAAD image + LCF, no flow · fixed evaluation noise')
    fig.savefig(OUT/'precision_by_horizon.png',dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    for axis,suffix,unit in zip(axes,DELTA_COLS,('Maximum path deviation (px)','Maximum crossing probability deviation')):
        for name, subset,color in [('A full',windows[windows.scope=='A'],'#5b5b5b'),
            *[(f'B {h:.1f} s',windows[(windows.scope=='B') & (windows.horizon_s==h)],color)
              for h,color in zip((.5,1.,1.5),('#226e91','#ac5729','#496d40'))]]:
            for key,style in [('precision','-'),('sampling','--')]:
                values=np.sort(subset[f'{key}_{suffix}'].dropna().to_numpy())
                axis.step(values,np.linspace(1/len(values),1,len(values)),where='post',linestyle=style,
                          color=color,label=f'{name} · {key}')
        axis.set(xlabel=unit,ylabel='Fraction of validation windows',ylim=(0,1.02))
        axis.set_xscale('symlog',linthresh=.001 if 'px' in suffix else .0001)
        axis.grid(alpha=.22)
    axes[0].legend(fontsize=7)
    fig.savefig(OUT/'output_deviation_distribution.png',dpi=170)
    plt.close(fig)

def markdown(summaries,deltas,dist,audit):
    commit=audit.evaluation_commit.unique()
    assert len(commit)==1
    counts=summaries[['nan_windows','inf_windows']].sum()
    sections=[
        '# PTINet FP32 checkpoint 转 FP16 推论 · JAAD validation', '',
        '目的：区分精度切换造成的变化、VAE 随机采样造成的变化，以及训练 seed 波动。先验证完整去光流模型和 D1/D2，再验证缩小设定三个预测时长的九个 checkpoint。', '',
        f'代码以测速 {PARENT} 为基准。本次本地 commit {commit[0]} 提供默认关闭的 VAE 噪声输入，未推送。A 使用已存在的三个 FP32 checkpoint。B 固定 Step 10/11/12 的 61 个 train 视频、W120×H213、22 epoch、batch 2、lr 0.001、RGB 和 LCF 开启，光流关闭。按训练期间最低 val ADE 选择 checkpoint。0.5／1.0／1.5 秒分别输出 15／30／45 帧，验证 N=616／571／531。', '',
        '每个 checkpoint 只构建一次验证 DataLoader（batch 2，包含最后不足一批的窗口）。所有模式用同一批窗口、预处理、权重和 eval 模式。FP16 同测速：模型参数与浮点输入转换到 FP16，ConvLSTM 状态同 dtype，VAE 辅助损失的归约用 FP32。轨迹后处理和指标计算统一用 FP32 原始观测位置及 FP32 运算。没有混入 autocast。', '',
        'VAE 噪声在 CPU 以 FP32 生成，四个 VAE 各自使用确定性生成器，种子为 1000×评价 seed＋VAE 序号。两种精度的 seed 0 使用同一张量，只有 FP16 在使用前舍入到 FP16。FP32 seed 1 作为独立噪声对照，保留三个 pass 和噪声 SHA256。既有实验使用模型内部抽样，本报告新增的外部噪声协议与旧报告的噪声轨迹可能不同。', '',
        'ADE/FDE 是位置像素误差。横穿标签和评价口径沿用之前：窗口得分是各未来步横穿概率的最大值，F1/Accuracy 阈值严格大于 0.5，PR-AUC 采用 average precision。逐步输出偏差也对比 max 欧氏距离（x,y）和 max 概率绝对差。', '',
        f'检查计数（跨 checkpoint 和 pass）：NaN {int(counts.nan_windows)}、Inf {int(counts.inf_windows)} 个受影响窗口。检查模型输出、主要 VAE/图像/ResNet、轨迹和横穿头所返回的张量。标识计数是非有限值检查，不是所有算子内部的硬件溢出计数。若某模式有非有限值，报告该模式可用 N，配对统计使用共同有限窗口。', '',
        '置信区间按视频整群成对 bootstrap 10,000 次。对 F1、Accuracy、AP 同样在每次重抽样重新计算。三训练 seed 平均项对每次重抽样的三个配对差求均值，置信区间仅量化给定 checkpoint 的验证视频变动。FP32 三训练 seed 的 SD 独立列出；分母为 0 或不存在训练 seed 重复时，比值留空。', '',
        '| 条件 | 时长 | 训练 seed | FP32 ADE/FDE | FP16 ADE/FDE | FP16−FP32 ADE [95% CI] |', '|---|---:|---:|---:|---:|---:|'
    ]
    for name, rows in summaries.groupby('run',sort=False):
        a=rows[rows['mode']=='fp32_seed0'].iloc[0]
        b=rows[rows['mode']=='fp16_seed0'].iloc[0]
        d=deltas[(deltas.run==name)&(deltas.metric=='ADE')&(deltas.comparison=='precision')].iloc[0]
        sections.append(f'| {a.scope} {a.condition} | {a.horizon_s:.1f} s | {a.training_seed} | {a.ADE:.4f} / {a.FDE:.4f} | {b.ADE:.4f} / {b.FDE:.4f} | {d.candidate_minus_reference:+.4f} [{d.CI95_low:+.4f}, {d.CI95_high:+.4f}] |')
    sections += ['', '![三个时长对比](precision_by_horizon.png)', '',
                 '![输出偏差的累计分布](output_deviation_distribution.png)', '',
                 '输出偏差分布表和偏差最大的窗口见 output_deviation.csv 和 extreme_windows.csv。validation_windows.csv 属性及逐窗误差可重算 paired_deltas.csv。small_fp32_baselines.csv 单独列出 9 个后续用作基准的结果、相对 checkpoint 路径和权重 SHA256。checkpoint 本地保存在 runs/，ZIP 只放结果。', '',
                 '| 新训练 | 实际训练墙钟分钟 |', '|---|---:|']
    for r in audit[audit.scope=='B'].itertuples():
        sections.append(f'| {r.run} | {r.training_seconds/60:.2f} |')
    (OUT/'README.md').write_text('\n'.join(sections)+'\n')

def main():
    c.diag.block_test_reads()
    s,scenes,ext,dist,audit,windows,pairs,settings=records()
    assert len(s)==36 and len(pairs)==12 and len(audit[audit.scope=='B'])==9
    delta=compare(pairs,s)
    b=s[(s.scope=='B') & (s['mode']=='fp32_seed0')].merge(
       pd.DataFrame([{k:r[k] for k in ('run','checkpoint','checkpoint_sha256')} for r in settings]),on='run')
    b=b.merge(audit[['run','training_commit','evaluation_commit','training_seconds']],on='run')
    means=s[s.scope=='B'].groupby(['horizon_s','mode'])[METRICS].agg(['mean','std'])
    means.columns=['_'.join(x) for x in means.columns]
    means.to_csv(OUT/'small_metrics_mean_sd.csv')
    assert len(b)==9
    for filename, data in [('summary',s),('scene_ade',scenes),('extreme_windows',ext),
                           ('output_deviation',dist),('run_audit',audit),('validation_windows',windows),
                           ('paired_deltas',delta),('small_fp32_baselines',b)]:
        data.to_csv(OUT/(filename+'.csv'),index=False)
    (OUT/'settings.json').write_text(json.dumps(settings,ensure_ascii=False,indent=2))
    figures(s,windows)
    markdown(s,delta,dist,audit)
    files=['README.md','summary.csv','paired_deltas.csv','validation_windows.csv','scene_ade.csv',
           'output_deviation.csv','extreme_windows.csv','run_audit.csv','small_fp32_baselines.csv',
           'settings.json','preflight.json','small_metrics_mean_sd.csv','precision_by_horizon.png','output_deviation_distribution.png']
    target=OUT/'PTINet_提案2_FP16精度_结果.zip'
    temp=OUT/'.result.partial'
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in files:
            bundle.write(OUT/name,arcname=name)
    with zipfile.ZipFile(temp) as bundle:
        assert bundle.testzip() is None and bundle.namelist()==files
        assert all((b'/home/' + b'bell/') not in bundle.read(name) for name in files if not name.endswith('.png'))
    temp.replace(target)
    print(target,target.stat().st_size,flush=True)

if __name__=='__main__':
    main()
