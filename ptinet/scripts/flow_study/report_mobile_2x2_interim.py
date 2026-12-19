"""Publish the MobileNet results once its three completed validation files exist."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import zipfile

os.environ['OPENBLAS_NUM_THREADS'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'PTINet_corrected/tools/flow_image_2x2'))
from build_report import cluster_bootstrap, pd, csv
from study import (D1, FLOW_MOBILE, NOFLOW_MOBILE, FOLLOW, FP16, IDENTITY, METRICS, OUT,
                   c, checkpoint, learning_curve, plan, run_name)

FILES = [run_name(FLOW_MOBILE, seed) for seed in range(3)]
STATUS = OUT / 'mobile_interim_status.json'
BUNDLE = OUT / 'PTINet_JAAD_2x2_MobileNet阶段结果.zip'


def read(path):
    return json.loads(path.read_text())


def publish():
    prepared = plan()
    stage = OUT / 'mobile_interim'
    stage.mkdir(exist_ok=True)
    old = pd.read_csv(FOLLOW / 'validation_windows.csv', float_precision='round_trip')
    reference = pd.read_csv(FP16 / D1 / 'windows.csv', float_precision='round_trip')
    poses = ['ADE', 'FDE', 'score']
    original = reference[IDENTITY].copy()
    for column in poses:
        original[column] = reference['fp32_seed0_' + column]

    details, curves, scenes, sample_tables, matched = [], [], [], [], []
    for seed, run in enumerate(FILES):
        folder = OUT / run
        result = read(folder / 'complete.json')
        assert result['seed'] == seed and result['evaluation_seed'] == 0 and result['test_read'] is False
        assert result['evaluation_commit'] == prepared['commit']
        assert result['noise_sha256'] == prepared['reused'][D1]['noise_sha256']
        assert result['checkpoint_sha256'] == c.sha(checkpoint(run))
        flow = pd.read_csv(folder / 'windows.csv', float_precision='round_trip')
        control = run_name(NOFLOW_MOBILE, seed)
        noflow = old[old.run == control].reset_index(drop=True)
        pd.testing.assert_frame_equal(flow[IDENTITY], noflow[IDENTITY])
        pd.testing.assert_frame_equal(flow[IDENTITY], original[IDENTITY])
        assert len(flow) == 616 and len(noflow) == 616
        for cell, name, frame in [(FLOW_MOBILE, run, flow), (NOFLOW_MOBILE, control, noflow)]:
            fields = {'cell': cell, 'seed': seed, 'run': name}
            metrics = c.metrics(frame)
            seconds = result['training_seconds'] if cell == FLOW_MOBILE else None
            details.append({**fields, **metrics, 'new_training_seconds': seconds})
            columns = [*IDENTITY, *poses]
            sample_tables.append(frame[columns].assign(**fields))
            if cell == FLOW_MOBILE:
                assert all(abs(result[k] - metrics[k]) < 1e-9 for k in METRICS)
                curves.extend(learning_curve(name, cell, seed))
            scenes.extend({**fields, **row} for row in c.grouped(frame))
        pair = flow[IDENTITY].copy()
        for k in poses:
            pair['flow_' + k], pair['noflow_' + k], pair['d1_' + k] = flow[k], noflow[k], original[k]
        matched.append(pair)

    effects = []
    def estimate(label, seed, frames, control, candidate):
        delta, low, high, n, videos = cluster_bootstrap(frames, control, candidate)
        effects.extend(dict(contrast=label, seed=seed, metric=k, delta=delta[i],
                            low95=low[i], high95=high[i], N=n, videos=videos)
                       for i, k in enumerate(METRICS))

    for seed, pair in enumerate(matched):
        estimate('去掉光流（MobileNet）', str(seed), [pair], 'flow', 'noflow')
    estimate('去掉光流（MobileNet）', 'mean', matched, 'flow', 'noflow')
    estimate('有光流下换图像分支（仅 seed 0）', '0', matched[:1], 'd1', 'flow')
    details.append(dict(cell='flow_conv', seed=0, run=D1, **c.metrics(original)))
    sample_tables.append(original.assign(cell='flow_conv', seed=0, run=D1))
    summary = pd.DataFrame(details)
    mean = summary.groupby('cell')[list(METRICS)].agg(['mean', 'std'])
    contrast = pd.DataFrame(effects)
    summary.to_csv(stage / 'summary.csv', index=False)
    mean.stack(0, future_stack=True).to_csv(stage / 'mean_sd.csv')
    csv(stage, 'paired_bootstrap', contrast)
    csv(stage, 'epoch_curves_mobile_flow', curves)
    csv(stage, 'scene_ade', scenes)
    csv(stage, 'validation_windows', pd.concat(sample_tables, ignore_index=True))
    measures = contrast[contrast.metric.isin(['ADE', 'FDE']) & ((contrast.seed == 'mean') | (contrast.contrast.str.contains('仅 seed 0')))]
    (stage / 'README.md').write_text(
        '# JAAD 光流 × 图像编码器 2×2 · MobileNet 阶段结果\n\n'
        f'代码 commit `{prepared["commit"]}`。0.5 秒，完整训练集，LCF 开启。评价仅用 616 个 validation 窗口，'
        'FP32 固定外部 VAE 噪声 seed 0。MobileNet 使用整图最新 5 帧。\n\n'
        '三个新训的有光流 MobileNet 与已有的三个无光流 MobileNet 按 seed 配对。'
        '保留光流只换图像分支的比较暂用已有 D1 seed 0。完整原模型三 seed 比较、交互作用和统一测速随后汇报。\n\n'
        '平均值按 seed 等权；95% CI 采用 10,000 次视频聚类 bootstrap。轨迹误差差值为候选减对照。\n\n'
        '## 逐 seed 指标\n\n```text\n'
        + summary[['cell', 'seed', *METRICS, 'val_samples', 'new_training_seconds']].round(4).to_string(index=False)
        + '\n```\n\n## 配对差值（px）\n\n```text\n'
        + measures[['contrast', 'seed', 'metric', 'delta', 'low95', 'high95']].round(4).to_string(index=False)
        + '\n```\n'
    )
    temp = BUNDLE.with_suffix('.partial')
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for f in sorted(stage.iterdir()):
            bundle.write(f, f.name)
    with zipfile.ZipFile(temp) as bundle:
        assert bundle.testzip() is None
    temp.replace(BUNDLE)
    c.atomic(STATUS, dict(state='ready', updated_at=c.now(), archive=str(BUNDLE),
                          archive_bytes=BUNDLE.stat().st_size, completed_models=FILES))


def main():
    with (OUT / 'mobile_interim.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            while True:
                completed = [run for run in FILES if (OUT / run / 'complete.json').exists()]
                if len(completed) == len(FILES):
                    publish()
                    return
                running = read(OUT / 'status.json')
                if running['state'] in ('failed', 'interrupted'):
                    c.atomic(STATUS, dict(state='waiting_for_queue_resume', updated_at=c.now(),
                                          completed_models=completed))
                    return
                previous = read(STATUS) if STATUS.exists() else {}
                if previous.get('completed_models') != completed or previous.get('state') != 'waiting':
                    c.atomic(STATUS, dict(state='waiting', updated_at=c.now(), completed_models=completed))
                time.sleep(45)
        except Exception as error:
            c.atomic(STATUS, dict(state='failed', updated_at=c.now(), error=str(error)))
            raise


if __name__ == '__main__':
    main()
