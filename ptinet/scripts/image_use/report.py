"""Write the interim (groups 1–3) or authorized final (groups 1–4) bundle."""
import json
import os
from pathlib import Path
import sys
import zipfile

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[2] / 'reports/flow_study/.matplotlib_cache'))
sys.dont_write_bytecode=True
from design import ROOT,OUT,GROUPS,c,control_name,name
sys.path.insert(0,str(ROOT/'scripts/fp16_eval'))
from stats import cluster_bootstrap
import numpy as np
import pandas as pd

METRICS=('ADE','FDE','F1','Accuracy','PR_AUC')
ALIGN=['series_index','video_id','dataset_id','start_frame','label','pedestrian_motion','ego_motion']
CONTROL=ROOT/'reports/proposal2_image_factorial'
SHORT={0:'Trajectory only',1:'Mobile · full/latest',2:'Mobile · 2× crop/latest',
       3:'ConvLSTM · 2× crop/latest',4:'ConvLSTM · full/latest'}

def learning_curve(run,group,seed):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    path=ROOT/'runs'/run
    original=pd.read_csv(path/'data_final0.001_512.csv')
    assert list(original.epoch)==list(range(22))
    losses={}
    for event in sorted(path.glob('runs/*/events.out.tfevents*'),key=lambda p:p.stat().st_mtime_ns):
        ea=EventAccumulator(str(event),size_guidance={'scalars':0}).Reload()
        if 'Loss/train' in ea.Tags()['scalars']:
            losses.update({v.step:v.value for v in ea.Scalars('Loss/train')})
    assert all(e in losses and np.isfinite(losses[e]) for e in range(22)),run
    best=int(original.ade.idxmin())
    return [dict(run=run,group=group,seed=seed,epoch=e+1,val_ADE=original.ade.iloc[e],
                 val_FDE=original.fde.iloc[e],train_loss=losses[e],is_best_checkpoint=e==best) for e in range(22)]

def load(max_group,plan):
    summaries,windows,groups,epochs,configs=[],[],[],[],[]
    ident=None
    for group in range(max_group+1):
        for seed in range(3):
            run=control_name(seed) if group==0 else name(group,seed)
            folder=(CONTROL if group==0 else OUT)/run
            record=json.loads((folder/'complete.json').read_text())
            frame=pd.read_csv(folder/'windows.csv',float_precision='round_trip')
            assert len(frame)==record['N']==616 and record['evaluation_seed']==0
            if group:
                assert record['commit_id']==plan['commit_id'] and record['group']==group
            else:
                assert record['checkpoint_sha256']==plan['control'][seed]['checkpoint_sha256']
            if ident is None:
                ident=frame[ALIGN].copy()
            else:
                pd.testing.assert_frame_equal(frame[ALIGN],ident)
            recalc=c.metrics(frame)
            assert all(abs(recalc[k]-record[k])<1e-9 for k in METRICS)
            meta=json.loads((ROOT/'runs'/run/'launch.json').read_text())
            config=meta['config']
            if group:
                assert config['image_latency_variant']==GROUPS[group]['architecture']
                assert config['image_study_crop']==GROUPS[group]['crop']
                assert config['image_study_latest'] and config['image_study_frames']==5
            cp=ROOT/'runs'/run/'model_best0.001_512.pkl'
            assert c.sha(cp)==record['checkpoint_sha256']
            for key in ('study_report','out_dir','data_dir','image_study_cache'):
                if config.get(key):
                    config[key]=str(Path(config[key]).resolve().relative_to(ROOT))
            fields=dict(group=group,seed=seed,run=run)
            configs.append({**fields,'config':config,'training_commit':meta['commit_id'],
                            'checkpoint_sha256':record['checkpoint_sha256']})
            summaries.append({**record,**fields,'reused':group==0,'training_commit':meta['commit_id']})
            windows.append(frame.assign(**fields))
            groups.extend({**fields,**g} for g in c.grouped(frame))
            epochs.extend(learning_curve(run,group,seed))
    for seed in range(3):
        # The two activated VAEs use the same noise stream in every group.
        assert len({r['noise_sha256'] for r in summaries if r['seed']==seed})==1
    return pd.DataFrame(summaries),pd.concat(windows,ignore_index=True),pd.DataFrame(groups),pd.DataFrame(epochs),configs

def compare(windows,max_group):
    rows=[]
    contrasts=[(g,0,f'group{g}_vs_trajectory') for g in range(1,max_group+1)]
    contrasts.extend([(2,1,'mobile_crop'),(2,3,'mobile_vs_convlstm_on_crop')])
    if max_group==4:
        contrasts.extend([(1,4,'mobile_vs_convlstm_full_frame_latest'),
                          (3,4,'convlstm_crop_latest')])
    for subset,values in [('all',windows),('pedestrian_stationary',windows[windows.pedestrian_motion=='stationary']),
                          ('ego_stopped',windows[windows.ego_motion=='stopped'])]:
        for candidate,base,label in contrasts:
            frames=[]
            for seed in range(3):
                a=values[(values.seed==seed)&(values.group==base)]
                b=values[(values.seed==seed)&(values.group==candidate)]
                af=a[ALIGN].reset_index(drop=True)
                assert af.equals(b[ALIGN].reset_index(drop=True))
                for m in ('ADE','FDE','score'):
                    af[f'a_{m}']=a[m].to_numpy()
                    af[f'b_{m}']=b[m].to_numpy()
                frames.append(af)
            for seed,items in [(str(i),[f]) for i,f in enumerate(frames)]+[('mean_3_seeds',frames)]:
                diff,lo,hi,n,v=cluster_bootstrap(items,'a','b')
                rows.extend(dict(subset=subset,contrast=label,candidate=candidate,reference=base,seed=seed,
                                 N=n,videos=v,metric=metric,delta=x,CI95_low=l,CI95_high=h)
                            for metric,x,l,h in zip(METRICS,diff,lo,hi))
    return pd.DataFrame(rows)

def d1_reference(windows,max_group):
    """Secondary matched seed-0 reference with image, flow and LCF enabled."""
    folder=ROOT/'reports/proposal2_fp16_accuracy/jaad_corr_lcf_out15_s0'
    source=pd.read_csv(folder/'windows.csv',float_precision='round_trip')
    meta=json.loads((folder/'complete.json').read_text())
    assert meta['N']==616 and meta['train_seed']==0
    assert all(n==0 for n in meta['nan_inf_public_or_inspected_intermediates']['fp32_seed0'].values())
    rows=[]
    for group in range(max_group+1):
        candidate=windows[(windows.group==group) & (windows.seed==0)].reset_index(drop=True)
        assert len(candidate)==616
        assert source[ALIGN].equals(candidate[ALIGN])
        combined=source[ALIGN].copy()
        for metric in ('ADE','FDE','score'):
            combined['a_'+metric]=source['fp32_seed0_'+metric].to_numpy()
            combined['b_'+metric]=candidate[metric].to_numpy()
        difference,lower,upper,n,videos=cluster_bootstrap([combined],'a','b')
        baseline=c.metrics(source.rename(columns={f'fp32_seed0_{m}':m for m in ('ADE','FDE','score')}))
        candidate_summary=c.metrics(candidate)
        rows.extend(dict(group=group,seed=0,reference='D1_all_modalities',
                         metric=metric,reference_value=baseline[metric],candidate_value=candidate_summary[metric],
                         delta=diff,CI95_low=lo,CI95_high=hi,N=n,videos=videos,
                         D1_checkpoint_sha256=meta['checkpoint_sha256'],
                         D1_evaluation_commit=meta['evaluation_commit'])
                    for metric,diff,lo,hi in zip(METRICS,difference,lower,upper))
    return pd.DataFrame(rows)


def timings(max_group):
    for group in range(max_group+1):
        j=json.loads((OUT/f'latency_group{group}.json').read_text())
        assert len(j['rows'])==100
        yield j

def figures(folder,effects,epochs,timing,max_group):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.6),layout='constrained',sharey=True,
                          gridspec_kw={'width_ratios':[3,2]})
    selected=effects[(effects.subset=='all') & (effects.reference==0) & (effects.metric=='ADE')]
    for seed,offset,marker in [('0',-.23,'o'),('1',-.08,'s'),('2',.08,'^'),('mean_3_seeds',.23,'D')]:
        p=selected[selected.seed==seed]
        x=p.candidate.to_numpy()+offset
        axes[0].hlines(x,p.CI95_low,p.CI95_high,color='#34739a',alpha=.75)
        axes[0].scatter(p.delta,x,marker=marker,label='Mean' if seed=='mean_3_seeds' else f'Seed {seed}',s=29)
    axes[0].axvline(0,color='#555',ls='--')
    axes[0].set(yticks=range(max_group+1),yticklabels=[SHORT[g] for g in range(max_group+1)],
                xlabel='Validation ADE difference (px)',title='Group − trajectory')
    axes[0].legend(fontsize=8,ncol=2)
    axes[1].barh([r['group'] for r in timing],[r['median_ms'] for r in timing],color='#c57539',height=.62)
    for r in timing:
        axes[1].text(r['median_ms']+2,r['group'],f'{r["median_ms"]:.1f}',va='center',fontsize=8)
    for ms in (33.3,100):
        axes[1].axvline(ms,color='#777',ls=':',lw=.8)
    axes[1].set(xlabel='FP32 forward median (ms)',title='RX 9070 XT')
    axes[1].set_xlim(right=max(120,max(r['median_ms'] for r in timing)*1.14))
    axes[0].invert_yaxis()
    fig.savefig(folder/'ADE_and_latency.png',dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for cell,axis in enumerate(axes.flat):
        if cell>max_group:
            axis.set_axis_off()
            continue
        selected=epochs[epochs.group==cell]
        loss=axis.twinx()
        for seed,color in zip(range(3),('#237a9e','#b04d1c','#417949')):
            p=selected[selected.seed==seed]
            axis.plot(p.epoch,p.val_ADE,color=color,label=f'Seed {seed}')
            loss.plot(p.epoch,p.train_loss,color=color,linestyle='--',alpha=.5)
            best=p[p.is_best_checkpoint]
            axis.scatter(best.epoch,best.val_ADE,marker='*',s=64,color=color)
        axis.set(title=SHORT[cell],xlabel='Epoch',ylabel='Validation ADE (px)')
        loss.set_ylabel('Training total loss (dashed)')
        axis.grid(alpha=.15)
    axes[0,0].legend(fontsize=8)
    fig.savefig(folder/'learning_curves.png',dpi=170)
    plt.close(fig)

def readme(folder,plan,max_group,means,effects,summary,epochs,timing,d1):
    lines=[f'# 完整 JAAD 0.5 秒 · 图像分支对照（第 1–{max_group} 组）','',
        '目的：以完整数据和仅轨迹为对照，分别观察最新帧、行人裁剪以及预训练 MobileNetV3+GRU 的精度和推论耗时。各模型关闭 LCF 和光流。训练均 FP32，2006 个训练窗口、616 个验证窗口，batch 2、22 epoch、lr 0.001，训练 seed 0/1/2。挑选训练期间最低 val ADE checkpoint。仅用 train 和 validation。','',
        f'模型代码从 {plan["parent_commit"]} 开始，本地 commit {plan["commit_id"]}，默认不开启帧选择读法与视图缓存，未推送。学习率以分组表为准：1–5 组 0.001，6 组与其额外仅轨迹参考用 1e-4。第 5、6 组未纳入本轮，因为启动前总估计约 75–110 小时，超过 72 小时；两组保留待确认。','',
        '第 1、2 组使用测速版的 MobileNetV3-Small ImageNet 预训练特征和 GRU32，CNN 与 GRU 整体微调；不做冻结组。第 3、4 组保留原 ConvLSTM 结构。第 1–4 组均选输入 16 帧的最新 5 帧。整图输入保持 W240×H426；裁剪档是每帧真实行人框中心、向两边扩张到 2 倍后限制在图内，用 Pillow bicubic 缩放到 W96×H160。所有方法使用既有的下游图像投影。','',
        f'读取优化：仅缓存实际使用的最新 5 帧，训练与验证共 {plan["cache"]["source_frames"]:,} 张原始帧，生成 {plan["cache"]["view_count"]:,} 个 RGB uint8 视图。整图按帧、裁剪按帧和对应行人框缓存，取视图后以和原实现同样的 to_tensor 完成 /255。独立复算旧读取的最新五帧切片及测速脚本的裁剪，在 {len(plan["exact_input_checks"])} 个 batch 2 上比较，最大绝对差均 0。','',
        '同序 616 个验证窗口，使用第 1 部分的外部 FP32 VAE 噪声 seed 0；活跃 VAE 的噪声指纹在所有组一致。轨迹误差用像素，意图用既有 F1、Accuracy、average precision。配对差为候选减对照，ADE/FDE 负值表示误差减小。每个 seed 和 3 seed 平均都用视频整群 bootstrap 10,000 次。区间刻画给定训练 seed 的验证视频波动。','',
        '测速用各组 seed 0 checkpoint，batch 1，GPU 前后同步，25 次预热后取同一批 100 个窗口 Model forward 时间。以前测速的模型有 LCF，本轮全部关闭 LCF，且 MobileNet 裁剪是新组合，因此统一补测四组和仅轨迹。历史可对应的时间见 latency_summary.csv 的附列。','',
        '| 组 | ADE 均值 ± SD | FDE 均值 ± SD | F1 | Accuracy | PR-AUC | 推论中位数 ms |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in means.itertuples():
        ms=next(t['median_ms'] for t in timing if t['group']==r.group)
        values=' | '.join(f'{getattr(r,m+"_mean"):.4f} ± {getattr(r,m+"_std"):.4f}' for m in METRICS)
        lines.append(f'| {SHORT[r.group]} | {values} | {ms:.2f} |')
    lines+=['','| 子组 | 配对 | N | ADE 差 [95% CI] | FDE 差 [95% CI] |','|---|---|---:|---:|---:|']
    f=effects[effects.seed=='mean_3_seeds']
    for (subset,label),rows in f.groupby(['subset','contrast'],sort=False):
        if subset!='all' and int(rows.reference.iloc[0])!=0:
            continue
        values=' | '.join(f'{r.delta:+.4f} [{r.CI95_low:+.4f}, {r.CI95_high:+.4f}]' for r in (
            rows[rows.metric=='ADE'].iloc[0],rows[rows.metric=='FDE'].iloc[0]))
        lines.append(f'| {subset} | {label} | {int(rows.N.iloc[0])} | {values} |')
    lines+=['', '## 补充：原始完整 baseline D1（图像＋光流＋LCF）', '',
            '采用 FP16 检查中 D1 的 FP32/评价 seed 0，验证窗口顺序、标签和启用的共同 VAE 噪声协议一致。D1 只有一个训练 seed，因此此处与各组 seed 0 配对；同时改变了多种输入和模型设置，不能把差值单独归因于图像。完整表见 d1_seed0_comparison.csv。', '',
            '| 方案 | ADE (px) | 对 D1 的 ADE 差 [95% CI] |', '|---|---:|---:|']
    baseline=d1[d1.metric=='ADE'].iloc[0]
    lines.append(f'| D1 | {baseline.reference_value:.4f} | — |')
    for row in d1[d1.metric=='ADE'].itertuples():
        lines.append(f'| {SHORT[row.group]} | {row.candidate_value:.4f} | {row.delta:+.4f} [{row.CI95_low:+.4f}, {row.CI95_high:+.4f}] |')
    lines+=['',
        '第 5 组缺席，3 vs 5 和 4 vs 5 暂无结果。第 3 vs 4 组更直接地隔离 ConvLSTM 下的裁剪效果，因为两组均用最新五帧。在后续 3 vs 5 中，裁剪和帧时序会同时变化。' if max_group==4 else
        '该中间报告覆盖 1–3 组。第 4 组在写完中间包后继续；包含 4 的配对留到本轮最终包，5、6 待用户确认。','',
        '![时延及 ADE](ADE_and_latency.png)','','![学习曲线](learning_curves.png)','',
        '学习曲线的实线为每 epoch val ADE，虚线为总训练损失，星号为实际使用的最佳 epoch。可在 learning_curve_changes.csv 查看末轮相对最佳轮的差。验证尖峰和最小值选择会影响这个差，曲线只能描述训练/验证走势。','',
        '| 组 | Seed | 实际训练小时 |','|---:|---:|---:|']
    for row in summary.itertuples():
        lines.append(f'| {row.group} | {row.seed} | {row.training_seconds/3600:.3f} |')
    lines+=['','逐窗指标、分场景和每轮数据可独立复算。ZIP 仅包含指标、图表和配置，模型文件保存在本机 runs/。']
    (folder/'README.md').write_text('\n'.join(lines)+'\n')

def main(max_group):
    assert max_group in (3,4)
    plan=json.loads((OUT/'plan.json').read_text())
    dest=OUT/('interim_groups_1_3' if max_group==3 else 'final_groups_1_4')
    dest.mkdir(exist_ok=True)
    s,w,groups,epochs,settings=load(max_group,plan)
    assert len(s)==3*(max_group+1) and len(epochs)==22*len(s)
    effects=compare(w,max_group)
    timing=list(timings(max_group))
    d1=d1_reference(w,max_group)
    means=s.groupby('group')[list(METRICS)].agg(['mean','std'])
    means.columns=['_'.join(c) for c in means.columns]
    means=means.reset_index()
    latency=pd.DataFrame([{k:r[k] for k in ('group','gpu','median_ms','P90_ms','checkpoint_sha256')}
                          for r in timing])
    history=pd.read_csv(ROOT/'reports/proposal2_step1_timing/summary.csv').set_index('variant')
    latency['prior_shape_matched_median_ms']=latency.group.map({
        1:history.loc['mobile','median_ms'],3:history.loc['crop96','median_ms'],
        4:history.loc['latest5','median_ms']})
    changes=[]
    for (_,seed), p in epochs.groupby(['group','seed']):
        best=p[p.is_best_checkpoint].iloc[0]
        end=p.iloc[-1]
        changes.append(dict(group=end.group,seed=seed,best_epoch=best.epoch,
                           val_ADE_last_minus_best=end.val_ADE-best.val_ADE,
                           train_loss_last_minus_best=end.train_loss-best.train_loss))
    tables={'summary':s,'mean_sd':means,'paired_bootstrap':effects,'validation_windows':w,
            'scene_ade':groups,'epoch_curves':epochs,'learning_curve_changes':pd.DataFrame(changes),
            'latency_summary':latency,'d1_seed0_comparison':d1,'latency_samples':pd.DataFrame([
                {'group':r['group'],**v} for r in timing for v in r['rows']])}
    for key,f in tables.items():
        f.to_csv(dest/(key+'.csv'),index=False)
    for key,value in [('plan',plan),('run_settings',settings),('latency_protocol',[
            {k:v for k,v in x.items() if k!='rows'} for x in timing])]:
        (dest/(key+'.json')).write_text(json.dumps(value,ensure_ascii=False,indent=2))
    figures(dest,effects,epochs,timing,max_group)
    readme(dest,plan,max_group,means,effects,s,epochs,timing,d1)
    files=['README.md','plan.json','run_settings.json','latency_protocol.json',
           'ADE_and_latency.png','learning_curves.png',*(name+'.csv' for name in tables)]
    archive=OUT/f'PTINet_完整数据图像对照_第1至{max_group}组.zip'
    temp=archive.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(dest/f,arcname=f)
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None and z.namelist()==files
        assert all((b'/home/' + b'bell/') not in z.read(f) for f in files if not f.endswith('.png'))
    temp.replace(archive)
    print('REPORT_READY',str(archive),archive.stat().st_size,flush=True)

if __name__=='__main__':
    main(int(sys.argv[1]))
