"""Summarize Part 1 only and preserve the matched validation evidence."""
import json
import os
from pathlib import Path
import sys
import zipfile

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[2] / 'reports/flow_study/.matplotlib_cache'))
sys.dont_write_bytecode=True
from design import ROOT, OUT, c, FACTORS, launch, FULL
sys.path.insert(0,str(ROOT/'scripts/fp16_eval'))
from stats import cluster_bootstrap
import numpy as np
import pandas as pd

METRICS=('ADE','FDE','F1','Accuracy','PR_AUC')
IDENTITY=['series_index','video_id','dataset_id','start_frame','label','pedestrian_motion','ego_motion']
CONTRASTS={'image_when_lcf_off':('trajectory','image'),
           'image_when_lcf_on':('lcf','image_lcf'),
           'lcf_when_image_off':('trajectory','lcf'),
           'lcf_when_image_on':('image','image_lcf'),
           'image_lcf_joint_vs_trajectory':('trajectory','image_lcf')}
LABELS={'trajectory':'Trajectory only','image':'Image only added',
        'lcf':'LCF only added','image_lcf':'Image + LCF'}

def epoch_history(row):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    run_dir=ROOT/'runs'/row['run']
    history=pd.read_csv(run_dir/'data_final0.001_512.csv')
    assert list(history.epoch)==list(range(22))
    assert np.isfinite(history[['ade','fde','train_loss_s','train_loss_c']]).all().all()
    scalars={}
    for event in sorted(run_dir.glob('runs/*/events.out.tfevents*'),key=lambda p:p.stat().st_mtime_ns):
        ea=EventAccumulator(str(event),size_guidance={'scalars':0}).Reload()
        if 'Loss/train' in ea.Tags()['scalars']:
            scalars.update({value.step:value.value for value in ea.Scalars('Loss/train')})
    assert all(i in scalars and np.isfinite(scalars[i]) for i in range(22)),row['run']
    best=int(history.ade.idxmin())
    fields={name:row[name] for name in ('setting','cell','seed','run','training_commit')}
    data=[{**fields,'epoch':int(x.epoch)+1,'val_ADE':x.ade,'val_FDE':x.fde,
           'train_total_loss':scalars[int(x.epoch)],'train_speed_loss':x.train_loss_s,
           'train_crossing_loss':x.train_loss_c,'checkpoint_selected_epoch':int(x.epoch)==best}
          for x in history.itertuples()]
    over={**fields,'best_epoch':best+1,'best_val_ADE':float(history.ade.iloc[best]),
          'last_val_ADE':float(history.ade.iloc[-1]),'last5_mean_val_ADE':float(history.ade.iloc[-5:].mean()),
          'last_minus_best_val_ADE':float(history.ade.iloc[-1]-history.ade.iloc[best]),
          'loss_at_best':scalars[best],'loss_at_last':scalars[21],
          'last_minus_best_train_loss':scalars[21]-scalars[best],
          'train_loss_lower_and_val_ADE_higher_at_last':bool(scalars[21]<scalars[best] and history.ade.iloc[-1]>history.ade.iloc[best])}
    return data,over

def load(plan):
    summaries,windows,groups,epochs,overfits,settings= ([] for _ in range(6))
    identity=None
    for planned in plan['models']:
        run=planned['run']
        folder=OUT/run
        row=json.loads((folder/'complete.json').read_text())
        assert row['evaluation_commit']==plan['commit_id'] and row['evaluation_seed']==0
        assert all(row[k]==v for k,v in planned.items())
        frame=pd.read_csv(folder/'windows.csv',float_precision='round_trip')
        assert len(frame)==616 and not frame[['nan','inf']].any().any()
        if identity is None:
            identity=frame[IDENTITY].copy()
        else:
            pd.testing.assert_frame_equal(identity,frame[IDENTITY])
        recalc=c.metrics(frame)
        assert all(abs(recalc[k]-row[k])<1e-9 for k in METRICS)
        fields={k:row[k] for k in ['setting','cell','seed','run']}
        summaries.append(row)
        windows.append(frame.assign(**fields))
        groups.extend({**fields,**r} for r in c.grouped(frame))
        data, over=epoch_history(row)
        epochs.extend(data)
        overfits.append(over)
        config=dict(launch(run)['config'])
        for k in ('data_dir','out_dir','study_report'):
            if k in config:
                config[k]=str(Path(config[k]).resolve().relative_to(ROOT))
        settings.append({**fields,'config':config,'training_commit':row['training_commit'],
                         'checkpoint_sha256':row['checkpoint_sha256']})
    return (pd.DataFrame(summaries),pd.concat(windows,ignore_index=True),pd.DataFrame(groups),
            pd.DataFrame(epochs),pd.DataFrame(overfits),settings)

def align(a,b):
    frame=a[['series_index','video_id','dataset_id','start_frame','label']].reset_index(drop=True).copy()
    for prefix,sub in [('a',a),('b',b)]:
        for m in ('ADE','FDE','score'):
            frame[f'{prefix}_{m}']=sub[m].to_numpy()
    return frame

def paired(windows):
    rows=[]
    for setting,data in windows.groupby('setting'):
        for contrast,(base,candidate) in CONTRASTS.items():
            sa=set(data.loc[data.cell==base,'seed'])
            sb=set(data.loc[data.cell==candidate,'seed'])
            seeds=sorted(sa&sb)
            if not seeds:
                continue
            if setting=='full' and len(seeds)<3:
                assert seeds==[0]
            frames=[]
            for seed in seeds:
                a=data[(data.seed==seed)&(data.cell==base)]
                b=data[(data.seed==seed)&(data.cell==candidate)]
                assert a[IDENTITY].reset_index(drop=True).equals(b[IDENTITY].reset_index(drop=True))
                frames.append(align(a,b))
            groups=[(str(seed),[frame]) for seed,frame in zip(seeds,frames)]
            if len(frames)==3:
                groups.append(('mean_3_seeds',frames))
            for seed,items in groups:
                values,lo,hi,n,v=cluster_bootstrap(items,'a','b')
                rows.extend(dict(setting=setting,contrast=contrast,reference=base,candidate=candidate,seed=seed,metric=metric,
                                 candidate_minus_reference=x,ci95_low=l,ci95_high=h,N=n,videos=v)
                            for metric,x,l,h in zip(METRICS,values,lo,hi))
    return pd.DataFrame(rows)

def plots(epochs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for setting in ('small','full'):
        selected=epochs[epochs.setting==setting]
        fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
        for ax,(cell,label) in zip(axes.flat,LABELS.items()):
            frame=selected[selected.cell==cell]
            if frame.empty:
                ax.set_axis_off()
                continue
            loss=ax.twinx()
            for seed,color in zip(range(3),('#215c83','#b55b2b','#47754d')):
                line=frame[frame.seed==seed]
                if line.empty:
                    continue
                ax.plot(line.epoch,line.val_ADE,color=color,label=f'Seed {seed} val ADE')
                loss.plot(line.epoch,line.train_total_loss,color=color,linestyle='--',alpha=.55)
                best=line[line.checkpoint_selected_epoch]
                ax.scatter(best.epoch,best.val_ADE,marker='*',s=90,color=color,zorder=3)
            ax.set(title=label,xlabel='Epoch',ylabel='Validation ADE (px)',xticks=[1,5,10,15,22])
            loss.set_ylabel('Training total loss (dashed)')
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        fig.suptitle(f'{setting.title()} JAAD, 0.5 s · best checkpoints marked with stars')
        fig.savefig(OUT/f'{setting}_learning_curves.png',dpi=170)
        plt.close(fig)

def part2_estimate(summaries):
    # Use three model-forward tiers as proxies. Training includes backpropagation and
    # full-image reading, so retain uncertainty for fixed data- and nonimage costs.
    table=pd.read_csv(ROOT/'reports/proposal2_step1_timing/summary.csv').set_index('variant')
    full_med=float(table.loc['baseline','median_ms'])
    small_med=float(table.loc['resize50','median_ms'])
    candidates={'latest5':'latest5','latest3':'latest3','latest1':'latest1',
                'halve_resolution':'resize50','crop_large':'crop96','crop_small':'crop64',
                'paper_clstm':'paper','first32':'first32','mobile_finetuned':'mobile'}
    rows=[]
    for setting, anchor in [('small',('image','image_lcf')),('full',('image_lcf',))]:
        refs=summaries[(summaries.setting==setting)&summaries.cell.isin(anchor)].training_seconds
        lo_ref,hi_ref=float(refs.min()),float(refs.max())
        for condition, speed in candidates.items():
            ratio=float(table.loc[speed,'median_ms'])/full_med
            if setting=='small' and condition in ('halve_resolution','crop_large','crop_small'):
                speed={'halve_resolution':'resize25','crop_large':'crop96','crop_small':'crop64'}[condition]
                ratio=float(table.loc[speed,'median_ms'])/small_med
            # Training backward and input cost were not benchmarked on the light variants.
            # Keep baseline setup/I/O/other work as 20–60% of the reference time.
            low=3*lo_ref*(.20+.80*ratio)/3600
            high=3*hi_ref*(.60+.40*ratio)*1.12/3600
            rows.append(dict(setting=setting,variant=condition,training_seeds=3,
                             model_forward_ratio_proxy=ratio,hours_low=low,hours_high=high))
    return pd.DataFrame(rows)

def fmt(x):
    return f'{x:.4f}'

def document(plan, summary, means, effects, epoch_diff, estimates):
    lines=[
        '# 提案 2 精度验证 · 第 1 部分：图像与 LCF 的作用', '',
        '目的：先验证缩小设定是否保留图像贡献，再用独立训练检验完整数据中的图像贡献。只给实验结果，第二部分等待选择 S 或 F。', '',
        f'代码基于 FP16 精度检查 commit {plan["parent_commit"]}，本次本地 commit {plan["commit_id"]}。part1_image_factorial 默认关闭，仅用于约束对照实验为 JAAD、0.5 秒、无光流、validation-only 和可续跑。模型主体没有改变。', '',
        '协议：固定 61 个 train 视频和 W120×H213（缩小，353 个训练窗口），或完整 train、W240×H426（2006 个训练窗口）；val 都是同序 616 个窗口。input16/output15/stride16，batch2，22 epoch，lr0.001，workers8。各条件启停 RGB/LCF，关闭光流。最佳 checkpoint 取训练内最低 val ADE。全部 checkpoint 用同一验证顺序、FP32 和外部 VAE FP32 噪声 seed 0 重评。不同条件共享启用的 VAE 噪声流，同序验证，原轨迹结果不直接复用数值。', '',
        f'完整图像＋LCF seed0 取自 Step 4（实测 {plan["full_image_seed0_seconds"]/3600:.2f} 小时）。新增两个 seed 估计 {plan["full_image_two_extra_seconds"]/3600:.2f} 小时，超过 12 小时门槛，未跑。完整设定的图像效应只可比较 LCF 开启下的 seed0；没有完整图像单独组。缩小因素对照包含全部四格和三个 seed。', '',
        '指标：ADE/FDE 为像素误差；F1、Accuracy、PR-AUC 使用相同的逐窗最大横穿概率、阈值严格 >0.5 和 average precision 口径。配对差为候选减对照，ADE/FDE 负值表示误差更小。相同窗口按视频聚类重采样 10,000 次。三 seed 平均项在每次重采样内平均三个对应差值，区间反映验证视频波动。', '',
        '| 设定 | 条件 | Seed 数 | ADE 均值 ± SD | FDE 均值 ± SD |', '|---|---|---:|---:|---:|']
    for row in means.itertuples():
        def stat(mean,sd):
            return f'{mean:.4f}' if pd.isna(sd) else f'{mean:.4f} ± {sd:.4f}'
        lines.append(f'| {row.setting} | {row.cell} | {row.seeds} | {stat(row.ADE_mean,row.ADE_std)} | {stat(row.FDE_mean,row.FDE_std)} |')
    lines+=['','| 设置 | 配对 | Seed | ADE 差 [95% CI] | FDE 差 [95% CI] |','|---|---|---|---:|---:|']
    for key,group in effects.groupby(['setting','contrast','seed'],sort=False):
        if key[2]!='mean_3_seeds' and not (key[0]=='full' and key[1] in ('image_when_lcf_on','image_lcf_joint_vs_trajectory')):
            continue
        p=group.set_index('metric')
        values=' | '.join(f'{p.loc[k].candidate_minus_reference:+.4f} [{p.loc[k].ci95_low:+.4f}, {p.loc[k].ci95_high:+.4f}]' for k in ('ADE','FDE'))
        lines.append(f'| {key[0]} | {key[1]} | {key[2]} | {values} |')
    lines+=['',
            '学习曲线的实线是每轮验证 ADE，虚线是 TensorBoard total train loss，星号是实际选择的 checkpoint。不同 LCF 条件的损失项组成不同，因此训练损失只在同一 run 内比较。训练损失下降而验证 ADE 上升是晚期恶化的迹象，也可能受随机 VAE 验证或优化波动影响。下表列出每个缩小图像条件从最佳轮到第 22 轮的变化。','',
            '| 缩小条件 | Seed | 最佳轮 | 第 22 轮 − 最佳轮 ADE (px) | 同期总训练损失变化 |',
            '|---|---:|---:|---:|---:|']
    for row in epoch_diff[(epoch_diff.setting=='small')&epoch_diff.cell.isin(['image','image_lcf'])].itertuples():
        lines.append(f'| {row.cell} | {row.seed} | {row.best_epoch} | {row.last_minus_best_val_ADE:+.4f} | {row.last_minus_best_train_loss:+.4f} |')
    lines+=['','![缩小设定曲线](small_learning_curves.png)','','![完整数据曲线](full_learning_curves.png)','',
            '实际训练时间（每个 run 的墙钟耗时，旧模型照录）：','',
            '| 设置 | 条件 | seed | 训练分钟 | 复用 |','|---|---|---:|---:|---|']
    for row in summary.itertuples():
        lines.append(f'| {row.setting} | {row.cell} | {row.seed} | {row.training_seconds/60:.2f} | {row.reused} |')
    lines+=['',
            '第 2 部分估算仅用于排期。9 档 × 3 seed，使用实际基准训练耗时；各档缩放借用第 1 步的推论耗时比例，假定 20–60% 基准耗时来自数据和其他不能同比缩短的工作。上界再留 12% 余量。训练反向、图像解码、预训练微调和新档位均未实测，授权后需要先做对应冒烟和单轮复核。','',
            '| Part 2 设定 | 27 次训练估计（小时） |','|---|---:|']
    for setting,frame in estimates.groupby('setting'):
        lines.append(f'| {setting} | {frame.hours_low.sum():.1f}–{frame.hours_high.sum():.1f} |')
    lines+=['',
            '如果完整设定超过两天，按方案缩减时可先保留最关心的少数档位，每档仍保留 3 seed。分档估算见 part2_time_estimate.csv。此处未启动任何第二部分训练。','',
            '共享包包含逐窗 ADE/FDE、横穿分数与分组标签，所有每 seed 结果、视频聚类 CI、分场景 ADE/FDE 和 N、每轮验证及训练损失、实现与 checkpoint 哈希。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')

def main():
    c.diag.block_test_reads()
    plan=json.loads((OUT/'plan.json').read_text())
    summary, windows, groups, epochs, overfits, settings=load(plan)
    assert len(summary)==len(plan['models']) and len(epochs)==len(summary)*22
    means=summary.groupby(['setting','cell'])[list(METRICS)].agg(['mean','std'])
    means.columns=['_'.join(m) for m in means.columns]
    means['seeds']=summary.groupby(['setting','cell']).seed.nunique()
    means['N']=616
    means=means.reset_index()
    effects=paired(windows)
    estimates=part2_estimate(summary)
    tables={'summary':summary,'mean_sd':means,'paired_bootstrap':effects,'scene_ade':groups,
            'epoch_curves':epochs,'learning_curve_changes':overfits,'validation_windows':windows,
            'part2_time_estimate':estimates}
    for name,frame in tables.items():
        frame.to_csv(OUT/(name+'.csv'),index=False)
    (OUT/'run_settings.json').write_text(json.dumps(settings,ensure_ascii=False,indent=2))
    plots(epochs)
    document(plan,summary,means,effects,overfits,estimates)
    names=['README.md','plan.json','run_settings.json','small_learning_curves.png','full_learning_curves.png']
    names+=[n+'.csv' for n in tables]
    target=OUT/'PTINet_提案2_精度验证_第1部分_结果.zip'
    temp=OUT/'.bundle.partial'
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(OUT/name,arcname=name)
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None and z.namelist()==names
        assert all((b'/home/' + b'bell/') not in z.read(name) for name in names if not name.endswith('.png'))
    temp.replace(target)
    print(target,target.stat().st_size,flush=True)

if __name__=='__main__':
    main()
