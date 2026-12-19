"""Summarize nine runs and video-cluster paired differences on validation."""
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/flow_study'))
import common as c
from eval_job import paired_compare
import numpy as np
import pandas as pd

OUT = c.OUT / 'step10_rawflow'
CONDITIONS = {'trajectory': '軌跡のみ', 'trajectory_flow': '軌跡＋カラー光フロー', 'rawflow': '軌跡＋原始光フロー'}

def load(condition, seed):
    if seed == 0 and condition != 'rawflow':
        name = f'jaad_small_{condition}_out15_s0'
        source = c.OUT / 'step5_information' / name
        dest = OUT / name
        dest.mkdir(exist_ok=True)
        training = json.loads((ROOT / 'runs' / name / 'complete.json').read_text())
        launch = json.loads((ROOT / 'runs' / name / 'launch.json').read_text())
        assert launch['commit_id'] == training['commit_id'] == 'fa962404d7f18bee4b47084d0b8ffb4efcc8dfa0'
        row = pd.read_csv(source / 'summary.csv', float_precision='round_trip').iloc[0].to_dict()
        frame = pd.read_csv(source / 'samples.csv', float_precision='round_trip')
        start = datetime.fromisoformat(launch['started_at'])
        row.update(condition=condition, run=name, seed=seed, evaluation_seed=0, started_at=start.isoformat(),
                   ended_at=(start + timedelta(seconds=training['elapsed_seconds'])).isoformat(),
                   training_seconds=training['elapsed_seconds'], reused=True)
        pd.DataFrame([row]).to_csv(dest / 'summary.csv', index=False)
    else:
        name = f'jaad_small_{condition}_out15_s{seed}_step10'
        dest = OUT / name
        row = json.loads((dest / 'run_complete.json').read_text())
        frame = pd.read_csv(dest / 'samples.csv', float_precision='round_trip')
    assert len(frame) == 616 and np.isfinite(frame[['ADE', 'FDE']]).all().all()
    for metric in ('ADE', 'FDE'):
        assert abs(row[metric] - frame[metric].mean()) < 1e-9
    return frame, row

def main():
    rows, groups, pairs, stopped_pairs = [], [], [], []
    comparison = OUT / 'comparisons'
    for seed in range(3):
        frames = {}
        for condition in CONDITIONS:
            frame, row = load(condition, seed)
            frames[condition] = frame
            rows.append(row)
            groups.extend(dict(condition=condition, seed=seed, **g) for g in c.grouped(frame))
        for baseline in ('trajectory', 'trajectory_flow'):
            for stratum in ('all', 'ego_stopped'):
                a, b = frames[baseline], frames['rawflow']
                if stratum == 'ego_stopped':
                    a, b = a[a.ego_motion == 'stopped'], b[b.ego_motion == 'stopped']
                folder = comparison / f'seed{seed}_{baseline}_{stratum}'
                folder.mkdir(parents=True, exist_ok=True)
                results = paired_compare(a, b, folder)
                results['mean_ADE_difference_rawflow_minus_reference'] = results.pop('mean_ADE_difference_noflow_minus_D1')
                results.update(seed=seed, reference=baseline, stratum=stratum, videos=int(a.video_id.nunique()))
                pd.DataFrame([results]).to_csv(folder / 'paired_test.csv', index=False)
                samples = folder / 'paired_samples.csv'
                pd.read_csv(samples).rename(columns={'D1_ADE': 'reference_ADE',
                                                      'noflow_ADE': 'rawflow_ADE'}).to_csv(samples, index=False)
                (pairs if stratum == 'all' else stopped_pairs).append(results)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / 'summary.csv', index=False)
    averages = frame.groupby('condition', sort=False)[['ADE', 'FDE']].agg(['mean', 'std'])
    averages.columns = ['_'.join(x) for x in averages.columns]
    averages.to_csv(OUT / 'mean_sd.csv')
    pd.DataFrame(groups).to_csv(OUT / 'groups.csv', index=False)
    pd.DataFrame(pairs + stopped_pairs).to_csv(OUT / 'paired_bootstrap.csv', index=False)
    os.environ.setdefault('MPLCONFIGDIR', str(c.OUT / '.matplotlib_cache'))
    c.plot_setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.8), layout='constrained')
    colors = ['#245690', '#ab551d', '#32765a']
    for seed, color in enumerate(colors):
        points = frame[frame.seed == seed].set_index('condition').loc[list(CONDITIONS), 'ADE']
        ax.plot(range(3), points, 'o-', color=color, label=f'Seed {seed}', alpha=.8)
    ax.scatter(range(3), averages.loc[list(CONDITIONS), 'ADE_mean'], marker='D', color='black', label='平均', zorder=4)
    ax.set_xticks(range(3), list(CONDITIONS.values()))
    ax.set_ylabel('検証 ADE (px)')
    ax.grid(axis='y', alpha=.25)
    ax.legend(ncol=2)
    fig.savefig(OUT / 'ADE_by_seed.png', dpi=170)
    plt.close(fig)

    qc = json.loads((OUT / 'flow_qc.json').read_text())
    moving = [x for x in qc['checks'] if x['vehicle_moving']]
    outward = sum(x['left_u_median'] < 0 < x['right_u_median'] for x in moving)
    png_error = max(x['png_rgb_mean_absolute_difference'] for x in qc['checks'])
    text = [
        '# 提案 1 · 原始数值光流', '',
        f'JAAD validation 616 条系列，train 使用固定 61 个视频的 353 条系列。全部模型训练 22 epoch，学习率 0.001，batch 2，评价固定 seed 0。原始光流 seed 0 完整训练和评价通过后，继续其余六次。仅 validation，未读 test。', '',
        f'用同一个 RAFT-things 权重、960×540 输入、20 次迭代、FP32 和原帧对规则，生成 {qc["frames"]:,} 个观测帧。',
        '缓存是 H426×W240×2 float16 NPY。Pillow bicubic 保留原有宽高写反的尺寸，u 乘 240/960，v 乘 426/540。缩小读取到 W120×H213，再对两轴分别乘相应比例。',
        f'送入网络前除以训练集去重帧在 W120×H213 下、合并 u/v 像素的全局标准差 **{qc["train_global_std"]:.8f}**，不减均值。原始分支 conv1 接受两通道并与彩色分支一样重新初始化 conv1。',
        f'抽查 {len(qc["checks"])} 条记录。旧 PNG 与从原尺寸 u/v 重新渲染的 RGB 的最大逐帧平均绝对差为 {png_error:.6f}/255。{len(moving)} 条标注行驶样本中，{outward} 条满足左右外侧 u 中位数分别朝左/朝右。逐帧范围和符号见 flow_qc.json，外扩检验仅是方向抽查，不将场景内容简化为统一外扩。',
        f'光流阶段最后一次运行耗时 {qc["elapsed_seconds"]/60:.2f} 分钟。用户取消了原指令的日间和 23:00 限制，连续执行。', '',
        'Step 5 的仅轨迹和彩色光流 seed 0 沿用原 checkpoint 评价。其结束时间为原启动时间加原耗时。其余七次为本轮新训练，开关默认关闭，独立本地 commit。训练中断时从上一完整 epoch 恢复。若有中断，墙钟时长包含暂停，最后运行片段耗时另存 run complete.json。', '',
        '| 条件 | seed | ADE (px) | FDE (px) | 训练分钟 | Commit |', '|---|---:|---:|---:|---:|---|',
    ]
    for row in rows:
        text.append(f'| {row["condition"]} | {row["seed"]} | {row["ADE"]:.4f} | {row["FDE"]:.4f} | {row["training_seconds"]/60:.2f} | `{row["commit_id"][:8]}` |')
    text.extend(['', '| 条件 | ADE 均值 ± SD | FDE 均值 ± SD |', '|---|---:|---:|'])
    for name, a in averages.iterrows():
        text.append(f'| {name} | {a.ADE_mean:.4f} ± {a.ADE_std:.4f} | {a.FDE_mean:.4f} ± {a.FDE_std:.4f} |')
    text.extend(['', 'SD 为 3 个 seed 的样本标准差。差值为 rawflow − 对照，视频聚类 bootstrap 重采样 10,000 次。每个 seed 一行，负差表示原始光流 ADE 较小。', '',
                 '| seed | 对照 | ADE 差 (px) | 视频聚类 95% CI | 自车停止 ADE 差 (px) | 自车停止 95% CI |',
                 '|---:|---|---:|---|---:|---|'])
    for row, stop in zip(pairs, stopped_pairs):
        def interval(r):
            return f'[{r["video_cluster_bootstrap_CI95_low"]:.4f}, {r["video_cluster_bootstrap_CI95_high"]:.4f}]'
        key = 'mean_ADE_difference_rawflow_minus_reference'
        text.append(f'| {row["seed"]} | {row["reference"]} | {row[key]:.4f} | {interval(row)} | {stop[key]:.4f} | {interval(stop)} |')
    text.extend(['', '完整分组 ADE（横穿、行人移动、自车移动等）见 [groups.csv](groups.csv)。自车停止组各条件的 ADE 同样在该表。每次训练的起止时间见 [summary.csv](summary.csv)。', '',
                 '![各条件和 seed 的 ADE](ADE_by_seed.png)', ''])
    temp = OUT / 'README.partial'
    temp.write_text('\n'.join(text))
    temp.replace(OUT / 'README.md')

if __name__ == '__main__':
    main()
