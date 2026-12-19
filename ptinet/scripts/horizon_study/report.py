"""Audit and summarize the 0.5/1.0/1.5 s JAAD horizon comparison."""
import json
import os
import re
from pathlib import Path
import sys
import zipfile

sys.dont_write_bytecode = True
from preflight import CONDITIONS, OUT, ROOT, c
import numpy as np
import pandas as pd

STEP10 = c.OUT / 'step10_rawflow'
STEP11 = c.OUT / 'step11_searaft'
METRICS = ['ADE', 'FDE', 'F1', 'Accuracy', 'PR_AUC']
OUTPUTS = (15, 30, 45)
SECONDS = {15: .5, 30: 1., 45: 1.5}
COUNT = {15: 616, 30: 571, 45: 531}
IDENTITY = ['video_id', 'dataset_id', 'start_frame']
ALIGN = ['series_index', *IDENTITY, 'label', 'pedestrian_motion', 'ego_motion']

def existing():
    summary = pd.read_csv(STEP11 / 'summary.csv', float_precision='round_trip')
    for cell in CONDITIONS:
        for seed in range(3):
            result = summary[(summary.variant == cell) & (summary.seed == seed)]
            assert len(result) == 1
            row = result.iloc[0].to_dict()
            run = row['run']
            paths = [STEP11 / run, STEP10 / run, c.OUT / 'step5_information' / run]
            samples = next(x / 'samples.csv' for x in paths if (x / 'samples.csv').exists())
            yield 15, cell, seed, row, samples

def new():
    for output in (30, 45):
        for cell in CONDITIONS:
            for seed in range(3):
                run = f'jaad_small_{cell}_out{output}_s{seed}_step12'
                folder = OUT / run
                row = json.loads((folder / 'run_complete.json').read_text())
                assert row['condition'] == cell and row['seed'] == seed
                yield output, cell, seed, row, folder / 'samples.csv'

def training_epoch_seconds(run):
    entries = {}
    for line in (OUT / (run + '.log')).read_text().splitlines():
        if not line.startswith('EPOCH '):
            continue
        entry = json.loads(line.removeprefix('EPOCH '))
        entries[int(entry['epoch'])] = float(entry['seconds'])
    assert set(entries).issubset(range(1, 23)), run
    # If interrupted between a durable checkpoint and its log line, a timing
    # entry can be missing even though the validation history is complete.
    return (sum(entries.values()) if len(entries) == 22 else None), len(entries)

def load():
    reports, windows, groups, epochs, configs = [], [], [], [], []
    identity_per_horizon = {}
    for output, cell, seed, row, path in [*existing(), *new()]:
        frame = pd.read_csv(path, float_precision='round_trip')
        assert len(frame) == COUNT[output] == row['val_samples'] and row['evaluation_seed'] == 0
        assert np.isfinite(frame[['ADE', 'FDE', 'score']]).all().all()
        assert not frame.duplicated(IDENTITY).any()
        if output in identity_per_horizon:
            pd.testing.assert_frame_equal(frame[ALIGN], identity_per_horizon[output])
        else:
            identity_per_horizon[output] = frame[ALIGN].copy()
        recalculated = c.metrics(frame)
        for name in METRICS:
            assert np.isclose(recalculated[name], row[name], rtol=0, atol=1e-9), (output, cell, seed, name)
        run = row['run']
        directory = ROOT / 'runs' / run
        launch = json.loads((directory / 'launch.json').read_text())
        assert row['commit_id'] == launch['commit_id']
        cfg = launch['config']
        expected = dict(dataset='jaad', input=16, output=output, stride=16, skip=1,
                        n_epochs=22, batch_size=2, lr=.001, loader_workers=8,
                        train_video_fraction=.25, image_resize_width=120, image_resize_height=213,
                        use_image=False, use_attribute=False, seed=seed,
                        use_opticalflow=cell != 'trajectory', skip_test=True)
        assert all(cfg[k] == value for k, value in expected.items()), run
        if output != 15:
            assert cfg['jaad_horizon_study'] and cfg['resume_epochs']
        for key in ('data_dir', 'out_dir', 'study_report', 'flow_png_root'):
            if key in cfg:
                cfg[key] = str(Path(cfg[key]).relative_to(ROOT))
        fields = dict(output_frames=output, horizon_s=SECONDS[output], variant=cell, seed=seed)
        configs.append({**fields, 'run': run, 'commit_id': launch['commit_id'], 'config': cfg})
        row = {k: row[k] for k in [*METRICS, 'val_samples', 'run', 'commit_id', 'evaluation_seed',
                                   'checkpoint_sha256', 'started_at', 'ended_at', 'training_seconds']}
        active, timed_epochs = training_epoch_seconds(run) if output != 15 else (None, None)
        reports.append({**fields, **row, 'reused_from_step11': output == 15,
                        'logged_epoch_seconds_sum': active, 'timed_epochs': timed_epochs})
        windows.append(frame[ALIGN + ['ADE', 'FDE', 'score']].assign(**fields))
        groups.extend({**fields, **g} for g in c.grouped(frame))
        history = pd.read_csv(directory / 'data_final0.001_512.csv')
        assert list(history.epoch) == list(range(22)) and np.isfinite(history[['ade', 'fde']]).all().all()
        best = int(history.ade.idxmin())
        epochs.extend({**fields, 'run': run, 'commit_id': launch['commit_id'], 'epoch': int(r.epoch)+1,
                       'val_ADE': r.ade, 'val_FDE': r.fde, 'best_ADE_checkpoint_epoch': int(r.epoch)==best}
                      for r in history.itertuples())
    return (pd.DataFrame(reports), pd.concat(windows, ignore_index=True),
            pd.DataFrame(groups), pd.DataFrame(epochs), configs)

def cluster_ci(delta):
    sums = delta.groupby(level='video_id', sort=True).agg(['sum', 'count'])
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(sums), size=(10000, len(sums)))
    vals = sums['sum'].to_numpy()[draws].sum(axis=1) / sums['count'].to_numpy()[draws].sum(axis=1)
    lo, hi = np.quantile(vals, [.025, .975])
    return dict(mean_improvement_px=float(delta.mean()), ci95_low=float(lo), ci95_high=float(hi),
                N=len(delta), videos=len(sums), bootstrap_draws=10000, bootstrap_seed=0)

def paired(windows):
    ids = [set(x[IDENTITY].itertuples(index=False, name=None))
           for _, x in windows.groupby('output_frames')]
    common = set.intersection(*ids)
    assert common
    selected = windows[IDENTITY].apply(tuple, axis=1).isin(common)
    records, trends = [], []
    for scope, dataset in [('all', windows), ('common_windows', windows[selected])]:
        for metric in ('ADE', 'FDE'):
            effects = {}
            for output, subset in dataset.groupby('output_frames'):
                wide = subset.pivot(index=IDENTITY, columns=['variant', 'seed'], values=metric).sort_index()
                assert len(wide.columns) == 9 and not wide.isna().any().any()
                for flow in ('raft960', 'raft426'):
                    improvements = wide['trajectory'] - wide[flow]
                    values = {s: improvements[s] for s in (0, 1, 2)}
                    values['mean_3_seeds'] = improvements.mean(axis=1)
                    for seed, delta in values.items():
                        effects[output, flow, seed] = delta
                        records.append({'scope': scope, 'horizon_s': SECONDS[output], 'metric': metric,
                                        'variant': flow, 'seed': seed, **cluster_ci(delta)})
            if scope == 'common_windows':
                for flow in ('raft960', 'raft426'):
                    for output in (30, 45):
                        for seed in (0, 1, 2, 'mean_3_seeds'):
                            baseline, longer = effects[15, flow, seed], effects[output, flow, seed]
                            assert longer.index.equals(baseline.index)
                            trends.append({'horizon_s': SECONDS[output], 'reference_horizon_s': .5,
                                           'metric': metric, 'variant': flow, 'seed': seed,
                                           **cluster_ci(longer - baseline)})
    return pd.DataFrame(records), pd.DataFrame(trends), len(common)

def plot(deltas):
    os.environ.setdefault('MPLCONFIGDIR', str(c.OUT / '.matplotlib_cache'))
    c.plot_setup()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout='constrained')
    labels = {'raft960': 'RAFT 960×540', 'raft426': 'RAFT 426×240'}
    markers = {0: 'o', 1: 's', 2: '^', 'mean_3_seeds': 'D'}
    for metric, axis in zip(('ADE', 'FDE'), axes):
        for cell, color, offset in [('raft960', '#2569a8', -.095), ('raft426', '#c35724', .095)]:
            base = deltas[(deltas.scope == 'all') & (deltas.metric == metric) & (deltas.variant == cell)]
            for i, (seed, marker) in enumerate(markers.items()):
                sample = base[base.seed == seed].sort_values('horizon_s')
                x = sample.horizon_s.to_numpy() + offset + (i - 1.5)*.038
                y = sample.mean_improvement_px.to_numpy()
                low, high = sample.ci95_low.to_numpy(), sample.ci95_high.to_numpy()
                alpha = 1 if seed == 'mean_3_seeds' else .55
                axis.vlines(x, low, high, color=color, alpha=alpha, linewidth=1.8, zorder=2)
                axis.scatter(x, y, marker=marker, color=color, alpha=alpha, s=32, zorder=3)
        axis.axhline(0, color='#7b7b7b', linestyle='--', linewidth=1)
        axis.set(xticks=[.5, 1., 1.5], xlabel='Prediction horizon (s)',
                 ylabel=f'{metric} improvement (px)', title=metric)
        axis.grid(axis='y', alpha=.2)
    from matplotlib.lines import Line2D
    legend = [Line2D([], [], color=color, lw=2, label=label)
              for label, color in zip(labels.values(), ['#2569a8', '#c35724'])]
    legend += [Line2D([], [], color='#414141', marker=marker, lw=0,
                      label='Mean of 3 seeds' if seed == 'mean_3_seeds' else f'Seed {seed}')
               for seed, marker in markers.items()]
    axes[0].legend(handles=legend, fontsize=8, ncol=2)
    fig.suptitle('JAAD validation · improvement over trajectory only (positive is better)')
    fig.savefig(OUT / 'horizon_vs_flow_improvement.png', dpi=180)
    plt.close(fig)

def markdown(aggregates, paired_results, runs, common_n):
    pre = json.loads((OUT / 'preflight.json').read_text())
    new_runs = runs[~runs.reused_from_step11]
    commits = ', '.join(sorted(new_runs.commit_id.unique()))
    lines = [
        '# JAAD 缩小设定 · 光流在不同预测时长的作用', '',
        '目的：在 0.5 秒已有结果的基础上，检验预测扩展至 1.0 或 1.5 秒时，彩色光流是否带来更大的轨迹误差改善。每个时长内部用仅轨迹做配对对照。', '',
        f'代码：Step 11 基准 {pre["step11_base_commit"]}；新实验本地 commit {commits}。新开关 jaad_horizon_study 默认关闭，正常训练路径保持原样。新 run 只改变输出长度；Step 11 的 0.5 秒三条件各三 seed 直接复用。', '',
        '设定：固定 61 个训练视频（25%）、input 16、stride 16、skip 1、W120×H213、22 epoch、batch 2、lr 0.001、workers 8、关闭 RGB 和 LCF。训练 seed 0/1/2，按训练中最低 val ADE 选 checkpoint。固定评价 seed 0。只读取 train/validation。', '',
        f'预检：两个新时长合计需要 {pre["required_unique_frames"]:,} 个不同的观测帧。每个 RAFT 缓存均完整并通过 RGBA PNG 校验，补算 0 帧。沿用 Step 11 的 RAFT-things / FP32 / 20 迭代，低分辨率矢量先换算回 W960×H540 后用同一色轮保存。训练和验证的窗口数分别为 353/616、327/571、297/531。', '',
        'ADE 和 FDE 为像素距离，F1 与 Accuracy 使用 max 每步横穿概率 > 0.5 的窗口预测，PR-AUC 使用 average precision。表中 ± 是三个训练 seed 的样本标准差。', '',
        '| 时长 | 条件 | N | ADE | FDE | F1 | Accuracy | PR-AUC |',
        '|---:|---|---:|---:|---:|---:|---:|---:|',
    ]
    for (h, cell), r in aggregates.iterrows():
        metrics = ' | '.join(f'{r[m+"_mean"]:.4f} ± {r[m+"_sd"]:.4f}' for m in METRICS)
        lines.append(f'| {h:.1f} s | {cell} | {int(r.N)} | {metrics} |')
    lines.extend(['', '改善量 = 仅轨迹 − 带光流，正值更好。各 seed 在同一批窗口配对；3-seed 版本先逐窗口平均三个训练 seed 的差值，再按视频整群 bootstrap 10,000 次。CI 反映验证视频抽样不确定性，训练 seed 的不确定性由各点和 SD 呈现。', '',
                  '| 时长 | 条件 | 平均 ADE 改善 [95% CI] | 平均 FDE 改善 [95% CI] |', '|---:|---|---:|---:|'])
    mean = paired_results[(paired_results.scope == 'all') & (paired_results.seed == 'mean_3_seeds')]
    for (h, cell), rows in mean.groupby(['horizon_s', 'variant']):
        row = rows.set_index('metric')
        metrics = ' | '.join(f'{row.loc[m].mean_improvement_px:+.4f} [{row.loc[m].ci95_low:+.4f}, {row.loc[m].ci95_high:+.4f}]'
                             for m in ('ADE', 'FDE'))
        lines.append(f'| {h:.1f} s | {cell} | {metrics} |')
    lines.extend(['', '![三个预测时长的光流改善量](horizon_vs_flow_improvement.png)', '',
                  f'跨时长敏感性分析：按 (video_id, dataset_id, start_frame) 对齐，三个时长共有 {common_n} 条观测窗口。paired_improvements.csv 同时列全窗口和共同窗口；horizon_effect_change.csv 仅用共同窗口估计相对 0.5 秒的改善增量。各时长模型的训练窗口仍按设定自然变化。', '',
                  'runs.csv 给出逐 seed 指标、起止和实测耗时。新训练的 logged_epoch_seconds_sum 在 22 轮计时齐全时累计 epoch 计时，training_seconds 为从启动到完成的墙钟时间。epoch_validation.csv 含各新旧 run 的 22 轮训练内验证值及最佳轮次。训练内验证用既有 drop_last=True，最终评价包含全部窗口，因此 571 和 531 的最后一个窗口只计入最终评价。', '',
                  'scene_ade.csv 含分场景 ADE/FDE 和 N；validation_windows.csv 含可复算的逐窗口 ADE/FDE、横穿标签和得分；run_settings.json 含完整训练设定。分享包中不包含训练日志。', '',
                  '| 时长 | 条件 | Seed | 训练墙钟分钟 |', '|---:|---|---:|---:|'])
    for row in new_runs.itertuples():
        lines.append(f'| {row.horizon_s:.1f} s | {row.variant} | {row.seed} | {row.training_seconds/60:.2f} |')
    (OUT / 'README.md').write_text('\n'.join(lines) + '\n')

def main():
    c.diag.block_test_reads()
    runs, windows, scene, epochs, cfg = load()
    assert len(runs) == 27 and len(epochs) == 27*22
    runs.to_csv(OUT / 'runs.csv', index=False)
    windows.to_csv(OUT / 'validation_windows.csv', index=False)
    scene.to_csv(OUT / 'scene_ade.csv', index=False)
    epochs.to_csv(OUT / 'epoch_validation.csv', index=False)
    (OUT / 'run_settings.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
    aggregate = runs.groupby(['horizon_s', 'variant'])[METRICS].agg(['mean', 'std'])
    aggregate.columns = [f'{metric}_{"sd" if stat == "std" else stat}' for metric, stat in aggregate.columns]
    aggregate['N'] = runs.groupby(['horizon_s', 'variant']).val_samples.first()
    aggregate.to_csv(OUT / 'mean_sd.csv')
    improvements, trend, common_n = paired(windows)
    assert len(improvements) == 96 and len(trend) == 32
    improvements.to_csv(OUT / 'paired_improvements.csv', index=False)
    trend.to_csv(OUT / 'horizon_effect_change.csv', index=False)
    plot(improvements)
    markdown(aggregate, improvements, runs, common_n)
    files = ['README.md', 'preflight.json', 'run_settings.json', 'runs.csv', 'mean_sd.csv',
             'paired_improvements.csv', 'horizon_effect_change.csv', 'scene_ade.csv', 'epoch_validation.csv',
             'validation_windows.csv', 'horizon_vs_flow_improvement.png']
    target = OUT / 'PTINet_预测时长_光流对比_结果.zip'
    temp = OUT / '.bundle.partial'
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(OUT / name, name)
    with zipfile.ZipFile(temp) as archive:
        assert archive.testzip() is None and archive.namelist() == files
        assert all((b'/home/' + b'bell/') not in archive.read(name) for name in files if not name.endswith('.png'))
    temp.replace(target)
    print(f'VERIFIED {target.name} {target.stat().st_size:,} bytes {len(files)} files')

if __name__ == '__main__':
    main()
