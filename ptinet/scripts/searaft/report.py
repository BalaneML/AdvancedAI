"""Build a shareable report and include the rows needed to reproduce it."""
import json
from pathlib import Path
import sys
import zipfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/flow_study'))
import common as c
import numpy as np
import pandas as pd

OUT = c.OUT / 'step11_searaft'
PRIOR = c.OUT / 'step10_rawflow'
CELLS = {'trajectory': 'Trajectory only', 'raft960': 'RAFT 960×540', 'raft426': 'RAFT 426×240',
         'sea960': 'SEA-RAFT 960×540', 'sea426': 'SEA-RAFT 426×240'}
CONTRASTS = {
    'resolution_with_raft': {'raft426': 1, 'raft960': -1},
    'algorithm_at_960': {'sea960': 1, 'raft960': -1},
    'combined_vs_original': {'sea426': 1, 'raft960': -1},
    'resolution_with_sea': {'sea426': 1, 'sea960': -1},
    'algorithm_at_426': {'sea426': 1, 'raft426': -1},
    'resolution_algorithm_interaction': {'sea426': 1, 'sea960': -1, 'raft426': -1, 'raft960': 1},
    **{f'{cell}_vs_trajectory': {cell: 1, 'trajectory': -1} for cell in CELLS if cell != 'trajectory'}
}
KEYS = ['series_index', 'video_id', 'start_frame', 'dataset_id', 'label', 'pedestrian_motion', 'ego_motion']

def load_runs():
    summaries, frames, groups, configs = [], [], [], []
    prior = pd.read_csv(PRIOR / 'summary.csv', float_precision='round_trip')
    reference_keys = None
    for variant in CELLS:
        for seed in range(3):
            reused = variant in ('trajectory', 'raft960')
            if reused:
                condition = 'trajectory_flow' if variant == 'raft960' else variant
                old = prior[(prior.condition == condition) & (prior.seed == seed)]
                assert len(old) == 1
                row = old.iloc[0].to_dict()
                dest = PRIOR / row['run']
                if not (dest / 'samples.csv').exists():
                    dest = c.OUT / 'step5_information' / row['run']
            else:
                dest = OUT / f'jaad_small_{variant}_out15_s{seed}_step11'
                row = json.loads((dest / 'run_complete.json').read_text())
            assert int(row['evaluation_seed']) == 0 and int(row['seed']) == seed
            frame = pd.read_csv(dest / 'samples.csv', float_precision='round_trip')
            assert len(frame) == 616 and np.isfinite(frame[['ADE', 'FDE']]).all().all()
            if reference_keys is None:
                reference_keys = frame[KEYS].copy()
            else:
                pd.testing.assert_frame_equal(reference_keys, frame[KEYS])
            for metric in ('ADE', 'FDE'):
                assert abs(frame[metric].mean() - row[metric]) < 1e-9
            launch = json.loads((ROOT / 'runs' / row['run'] / 'launch.json').read_text())
            assert launch['commit_id'] == row['commit_id']
            cfg = dict(launch['config'])
            expected = dict(input=16, output=15, stride=16, skip=1, n_epochs=22, batch_size=2,
                            lr=.001, loader_workers=8, train_video_fraction=.25, image_resize_width=120,
                            image_resize_height=213, use_image=False, use_attribute=False, seed=seed,
                            use_opticalflow=variant != 'trajectory', skip_test=True)
            assert all(cfg[key] == value for key, value in expected.items()), (variant, seed)
            for key in ('data_dir', 'out_dir', 'study_report', 'flow_png_root'):
                if key in cfg:
                    cfg[key] = str(Path(cfg[key]).relative_to(ROOT))
            configs.append({'variant': variant, 'seed': seed, 'training_commit': launch['commit_id'],
                            'config': cfg})
            row.pop('checkpoint', None)
            row.update(variant=variant, reused=reused, original_condition=row.pop('condition'))
            summaries.append(row)
            frames.append(frame[KEYS + ['ADE', 'FDE']].assign(variant=variant, seed=seed))
            groups.extend(dict(variant=variant, seed=seed, **group) for group in c.grouped(frame))
    return pd.DataFrame(summaries), pd.concat(frames, ignore_index=True), pd.DataFrame(groups), configs

def compare(frames):
    results = []
    for seed in range(3):
        subset = frames[frames.seed == seed]
        for stratum, sample in [('all', subset), ('ego_stopped', subset[subset.ego_motion == 'stopped'])]:
            for metric in ['ADE', 'FDE']:
                wide = sample.pivot(index=['series_index', 'video_id'], columns='variant', values=metric)
                assert len(wide) == (616 if stratum == 'all' else 45) and not wide.isna().any().any()
                for contrast, weights in CONTRASTS.items():
                    delta = sum(wide[cell] * weight for cell, weight in weights.items())
                    grouped = delta.groupby(level='video_id', sort=True).agg(['sum', 'count'])
                    rng = np.random.default_rng(0)
                    draws = rng.integers(0, len(grouped), size=(10000, len(grouped)))
                    boot = grouped['sum'].to_numpy()[draws].sum(axis=1) / grouped['count'].to_numpy()[draws].sum(axis=1)
                    lo, hi = np.quantile(boot, [0.025, 0.975])
                    results.append(dict(seed=seed, stratum=stratum, metric=metric, contrast=contrast,
                                        series=len(wide), videos=len(grouped), mean_delta=float(delta.mean()),
                                        ci95_low=lo, ci95_high=hi, bootstrap_draws=10000, bootstrap_seed=0))
    return pd.DataFrame(results)

def speed():
    flows, ptinets, batches, summary = [], [], [], []
    flow_ids = pt_ids = None
    for cell in CELLS:
        pt = json.loads((OUT / f'{cell}_ptinet_latency.json').read_text())
        ids = [r['series_index'] for r in pt['rows']]
        assert len(ids) == 50 and (pt_ids is None or ids == pt_ids)
        pt_ids = ids
        ptinets += [dict(variant=cell, **r) for r in pt['rows']]
        row = dict(variant=cell, ptinet_gpu_median_ms=float(np.median([r['gpu_ms'] for r in pt['rows']])))
        if cell != 'trajectory':
            flow = json.loads((OUT / f'{cell}_benchmark.json').read_text())
            ids = [(r['video'], r['frame']) for r in flow['rows']]
            assert len(ids) == 50 and (flow_ids is None or ids == flow_ids)
            flow_ids = ids
            flows += [dict(variant=cell, **r) for r in flow['rows']]
            row.update(flow_gpu_median_ms=float(np.median([r['gpu_ms'] for r in flow['rows']])),
                       flow_encode_pipeline_median_ms=float(np.median([r['sequential_png_memory_ms'] for r in flow['rows']])))
            if cell != 'raft960':
                gen = json.loads((OUT / f'{cell}_generation.json').read_text())
                assert gen['frame_count'] == gen['frames_written'] + gen['existing_validated'] == 9826
                batches.append(dict(variant=cell, **gen))
                row.update(cache_generation_seconds=gen['elapsed_seconds'], cache_bytes=gen['total_png_bytes'])
        else:
            row['flow_gpu_median_ms'] = 0.0
        row['gpu_sum_reference_ms'] = row['flow_gpu_median_ms'] + row['ptinet_gpu_median_ms']
        summary.append(row)
    pd.DataFrame(flows).to_csv(OUT / 'flow_latency_samples.csv', index=False)
    pd.DataFrame(ptinets).to_csv(OUT / 'ptinet_latency_samples.csv', index=False)
    pd.DataFrame(batches).to_csv(OUT / 'cache_generation.csv', index=False)
    return pd.DataFrame(summary)

def write_readme(averages, timing, comparisons):
    lines = [
        '# JAAD 光流算法 × 输入分辨率', '',
        '目的：在同一 PTINet 缩小设定中，区分更换光流算法、降低输入分辨率及两者叠加对耗时和轨迹精度的影响。仅轨迹作为额外对照，判断光流是否提供额外信息。', '',
        '四组为原版 RAFT-things（20 次更新）及 SEA-RAFT Medium（4 次更新），各输入 W960×H540 或 W426×H240。SEA-RAFT 使用公开的通用 Tartan-C-T-TSKH432x960-M 权重。仅做模型必需的 padding。权重 SHA256、上游 commit 和硬件信息位于测速 JSON。加载 SEA-RAFT 权重时根据模型实际共享的 BatchNorm 张量恢复 safetensors 省略的别名，再严格加载。', '',
        'JAAD 使用固定 61 个训练视频、353 条训练窗口和 616 条验证窗口。沿用逐窗口的观测帧、帧对和顺序。训练均为 22 epoch、batch 2、lr 0.001、workers 8、input16/output15/stride16、PTINet W120×H213、关闭 RGB/LCF。训练 seed 为 0/1/2，checkpoint 按训练期间的最低 val ADE 选出。最终评价统一使用固定 seed 0 和现有 ADE/FDE 定义，仅用 validation。', '',
        '复用原版 RAFT 960×540 和仅轨迹各三个 seed 的精度。三组替代光流每组训练三个新 seed。低分辨率 u/v 先恢复到 W960×H540 像素坐标（分别对宽和高缩放），然后用相同的 RAFT 色轮转 RGBA PNG。所有 PTINet 条件用相同的 PNG 解码和缩放。与 Step 10 的原始 u/v 输入实验分开解释。', '',
        '测速在同一 AMD GPU 上逐方案执行。光流使用同样 50 对验证帧、预热 5 对、batch 1，同步 GPU 前后，只计模型及 padding。另列顺序读图、传输、推理、PNG 内存编码时间与整套缓存生成耗时。PTINet 统一 50 条验证窗口和 5 条预热，使用各组 seed 0 checkpoint，单独计 batch 1 GPU forward。下表的相加时间是单对帧光流和单窗口 PTINet 中位耗时之和，属于参考估算。', '',
        '| 条件 | ADE 均值 ± SD (px) | FDE 均值 ± SD (px) | 光流 GPU (ms) | PTINet GPU (ms) | 相加参考 (ms) |',
        '|---|---:|---:|---:|---:|---:|'
    ]
    timing = timing.set_index('variant')
    for name, label in CELLS.items():
        a, t = averages.loc[name], timing.loc[name]
        lines.append(f'| {label} | {a.ADE_mean:.4f} ± {a.ADE_std:.4f} | {a.FDE_mean:.4f} ± {a.FDE_std:.4f} | {t.flow_gpu_median_ms:.2f} | {t.ptinet_gpu_median_ms:.2f} | {t.gpu_sum_reference_ms:.2f} |')
    lines += ['', '配对差值基于相同验证窗口，按视频整群重采样 10,000 次。每个 seed 单独计算；负数表示首项误差更低。交互项为 (SEA426 − SEA960) − (RAFT426 − RAFT960)。区间反映该 seed 在验证视频上的不确定性，seed 间的波动用样本 SD 表示。',
              '', '| 比较 | seed 0 ADE 差 [95% CI] | seed 1 | seed 2 |', '|---|---:|---:|---:|']
    selected = comparisons[(comparisons.stratum == 'all') & (comparisons.metric == 'ADE')]
    for key in list(CONTRASTS)[:6]:
        subset = selected[selected.contrast == key].sort_values('seed')
        values = [f'{r.mean_delta:+.4f} [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}]' for r in subset.itertuples()]
        lines.append('| ' + ' | '.join([key, *values]) + ' |')
    lines += ['', 'validation_windows.csv 提供逐窗口指标和场景标签，可独立复算。paired_bootstrap.csv 包含 ADE/FDE 配对和自车停止子组，groups.csv 为分场景结果。summary.csv 记录各 seed 的起止时间、commit、权重哈希和复用标记。run_settings.json 包含各组原始训练配置。cache_generation.csv 记录新光流生成耗时。', '',
              '![ADE by seed](ADE_by_seed.png)', '']
    (OUT / 'README.md').write_text('\n'.join(lines))

def package():
    top = ['README.md', 'summary.csv', 'mean_sd.csv', 'groups.csv', 'paired_bootstrap.csv',
           'validation_windows.csv', 'latency_summary.csv', 'flow_latency_samples.csv',
           'ptinet_latency_samples.csv', 'cache_generation.csv', 'ADE_by_seed.png', 'run_settings.json']
    names = top + [p.name for pattern in ('*_benchmark.json', '*_ptinet_latency.json')
                   for p in sorted(OUT.glob(pattern))]
    temp = OUT / '.results.partial'
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(OUT / name, arcname=name)
    with zipfile.ZipFile(temp) as archive:
        assert archive.testzip() is None and archive.namelist() == names
        assert all((b'/home/' + b'bell/') not in archive.read(name) for name in names if not name.endswith('.png'))
    temp.replace(OUT / 'PTINet_SEA-RAFT_2x2_结果.zip')

def main():
    c.diag.block_test_reads()
    run, frames, groups, configs = load_runs()
    (OUT / 'run_settings.json').write_text(json.dumps(configs, ensure_ascii=False, indent=2) + '\n')
    assert len(run) == 15 and run.reused.sum() == 6
    run.to_csv(OUT / 'summary.csv', index=False)
    frames.to_csv(OUT / 'validation_windows.csv', index=False)
    groups.to_csv(OUT / 'groups.csv', index=False)
    averages = run.groupby('variant')[['ADE', 'FDE']].agg(['mean', 'std'])
    averages.columns = ['_'.join(parts) for parts in averages.columns]
    averages.to_csv(OUT / 'mean_sd.csv')
    comparisons = compare(frames)
    comparisons.to_csv(OUT / 'paired_bootstrap.csv', index=False)
    timing = speed()
    timing.to_csv(OUT / 'latency_summary.csv', index=False)
    c.plot_setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.5), layout='constrained')
    for seed in range(3):
        values = run[run.seed == seed].set_index('variant').loc[list(CELLS), 'ADE']
        ax.plot(range(len(CELLS)), values, 'o-', alpha=.7, label=f'Seed {seed}')
    ax.scatter(range(len(CELLS)), averages.loc[list(CELLS), 'ADE_mean'], color='black',
               marker='D', zorder=4, label='Mean')
    ax.set_xticks(range(len(CELLS)), list(CELLS.values()))
    ax.set_ylabel('Validation ADE (px)')
    ax.grid(axis='y', alpha=.25)
    ax.legend(ncol=4)
    fig.savefig(OUT / 'ADE_by_seed.png', dpi=170)
    plt.close(fig)
    write_readme(averages, timing, comparisons)
    package()

if __name__ == '__main__':
    main()
