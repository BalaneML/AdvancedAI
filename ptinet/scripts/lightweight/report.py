"""Audit timings, write a standalone README and package sample CSVs."""
from pathlib import Path
import json
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/proposal2_step1_timing'
MODULES = [
    ('Image branch total', 'image_branch_ms'),
    ('Trajectory/speed VAE', 'trajectory_speed_encoding_ms'),
    ('LCF-related encoding', 'LCF_ms'),
    ('Trajectory fusion/decoder', 'trajectory_decoder_ms'),
    ('Crossing fusion/decoder', 'crossing_decoder_ms'),
    ('Other inside forward', 'other_ms'),
    ('Wall time outside timed regions', 'wall_outside_regions_ms'),
]
NOTES = {
    'baseline': 'Original oldest 5 of 16; no optical flow',
    'latest5': 'Newest 5 of 16; same network as baseline',
    'latest3': 'Newest 3 of 16',
    'latest1': 'Newest frame',
    'resize50': 'Original oldest 5; bicubic W120×H213',
    'resize25': 'Original oldest 5; bicubic W60×H106',
    'crop96': '2.0× box clipped to source; bicubic W96×H160',
    'crop64': '1.5× box clipped to source; bicubic W64×H112',
    'paper': '3 layers of 32; K5 with input stride 2, recurrent stride 1 and max pool 2',
    'first32': 'First layer changed 128→32; rest preserved',
    'first64': 'First layer changed 128→64; rest preserved',
    'mobile': 'ImageNet MobileNetV3 Small features, batch of 5, then GRU32',
    'mobilecached': 'CNN on one new frame; 4 cached vectors; GRU on all 5',
    'out30': 'Original image branch, output=30',
    'out45': 'Original image branch, output=45',
}
HALF = 'FP16 params/inputs; auxiliary VAE loss reductions FP32'
BASE_KEYS = {'paper16': 'paper', 'first3216': 'first32', 'first6416': 'first64',
             'mobile16': 'mobile', 'mobilecached16': 'mobilecached', 'fp16': 'baseline'}

def summarize(data, column):
    values = data[column]
    return float(values.median()), float(values.quantile(.90)), float(values.mean())

def aggregate(run):
    rows, data = [], []
    for variant in run['variants']:
        frame = pd.read_csv(OUT / (variant['key']+'_samples.csv'))
        assert list(frame.series_index) == list(range(10,110))
        assert np.isfinite(frame.select_dtypes('number')).all().all()
        data.append(frame)
        med,p90,avg = summarize(frame,'ms')
        image_fraction = frame.image_branch_ms.mean() / frame.profiled_wall_ms.mean()
        key = variant['key']
        note = NOTES[BASE_KEYS.get(key,key)]
        if variant['fp16']:
            note += ' | ' + HALF
        rows.append(dict(variant=key, group=variant['group'], label=variant['name'], median_ms=med,
                         p90_ms=p90, mean_ms=avg, params=variant['params'], MACs=variant['MACs'],
                         warmup_count=variant['warmup_count'], warmup_plateau=variant['warmup_stable'],
                         profiled_image_share=float(image_fraction),
                         profiled_image_median_ms=float(frame.image_branch_ms.median()),
                         estimated_image_median_ms=med*image_fraction, notes=note))
    results = pd.DataFrame(rows)
    baseline = float(results.set_index('variant').loc['baseline','median_ms'])
    results['saved_ms'] = baseline-results.median_ms
    results['saved_percent'] = 100*results.saved_ms/baseline
    results['estimated_other_median_ms'] = results.median_ms-results.estimated_image_median_ms
    return results, pd.concat(data, ignore_index=True)

def breakdown(frame):
    frame = frame[frame.variant=='baseline'].copy()
    frame['other_ms'] = frame.other_pre_decoder_ms+frame.other_post_decoder_ms
    wall = frame.profiled_wall_ms.mean()
    parts = []
    for label, col in MODULES + [('Image core (within image total)','image_core_ms'),
                                 ('Image pre/post (within image total)','image_pre_post_ms'),
                                 ('Profiled wall total','profiled_wall_ms'),
                                 ('Unprofiled wall total','ms')]:
        median,p90,mean = summarize(frame,col)
        parts.append(dict(module=label, mean_ms=mean, median_ms=median,
                          p90_ms=p90, share_percent=100*mean/wall))
    parts = pd.DataFrame(parts)
    assert abs(parts.iloc[:len(MODULES)].mean_ms.sum()-wall) < 1e-6
    return parts

def pipeline():
    data = pd.read_csv(OUT/'pipeline_samples.csv')
    columns = ['disk_read_16_ms', 'png_decode_16_ms', 'resize_ms',
               'tensor_normalize_ms', 'h2d_ms', 'forward_ms', 'camera_memory_to_output_ms']
    rows = []
    assert len(data) == 200
    data['preprocess_total_ms'] = data.resize_ms + data.tensor_normalize_ms + data.h2d_ms
    for mode, frame in data.groupby('mode'):
        assert list(frame.series_index) == list(range(10,110))
        total = frame.camera_memory_to_output_ms.mean()
        assert np.allclose(frame.preprocess_total_ms+frame.forward_ms, frame.camera_memory_to_output_ms, atol=1e-6)
        for key in [*columns,'preprocess_total_ms']:
            med,p90,avg=summarize(frame,key)
            percent = None if key in ('disk_read_16_ms','png_decode_16_ms') else 100*avg/total
            rows.append(dict(mode=mode,stage=key,median_ms=med,p90_ms=p90,mean_ms=avg,share_percent=percent))
    return pd.DataFrame(rows)

def bars(results, historical):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r = results.iloc[::-1]
    fig, ax=plt.subplots(figsize=(12, max(6,len(r)*.38+1.3)), layout='constrained')
    y=np.arange(len(r))
    ax.barh(y,r.estimated_image_median_ms,color='#316e9b',label='Image share × unprofiled median')
    ax.barh(y,r.estimated_other_median_ms,left=r.estimated_image_median_ms,color='#a8b5c0',label='Other share × unprofiled median')
    ax.set_yticks(y,r.label)
    ax.set_xlabel('Model forward median (ms) · JAAD · RX 9070 XT')
    ax.grid(axis='x',alpha=.20)
    for med, pos in zip(r.median_ms,y):
        ax.text(med+1.4,pos,f'{med:.1f}',va='center',fontsize=8)
    for limit,name,color,style in [(historical,'Historical baseline','#7e4057','-.'),
                                    (100,'100 ms','#6a6a6a','--'),(33.3,'33.3 ms','#32835a',':')]:
        ax.axvline(limit,label=name,color=color,linestyle=style,linewidth=1.4)
    ax.axvline(float(results.iloc[0].median_ms),label='This run baseline',color='#242424',linestyle=':',linewidth=1.3)
    ax.legend(ncol=2,fontsize=8,loc='lower right')
    ax.set_xlim(right=max(r.median_ms.max(),historical)*1.17)
    fig.savefig(OUT/'inference_comparison.png',dpi=180)
    plt.close(fig)

def document(gate, meta, results, modules, preprocessing):
    base = results.set_index('variant').loc['baseline']
    image = modules.iloc[0]
    starts = [
        '# 提案 2 第 1 步 · 去光流 PTINet 的推论测速', '',
        '目的：对去光流完整模型直接按模块计时，比较不同图像轻量化设定的实际推论耗时。此轮仅测速，未训练、未比较精度。', '',
        f'代码本地 commit {meta["commit_id"]}，默认关闭替代图像模块。基准复测时源代码 {gate["commit_id"]}。GPU {meta["gpu"]}，PyTorch {meta["torch"]}。',
        f'Step 2 历史去光流中位 {gate["historical_ms"]:.2f} ms；按原三模型轮换复测 {gate["reproduced_ms"]:.2f} ms（P90 {gate["p90_ms"]:.2f} ms，差 {gate["relative_difference"]:+.1%}）。预设 ±20% 门槛，该项通过。本轮总表统一用同一流程的新基准 {base.median_ms:.2f} ms 计算缩短幅度。轮换复测与逐档计时的 GPU 负载不同。', '',
        '数据来自 Step 2 同一段 JAAD validation 窗口，batch 1，索引 10–109 各测一次，前后同步 GPU。只读 validation。预处理、输入转换和 GPU 传输放在模型计时外。每配置先预热 25 次以上，比较最近两个连续 10 次的中位数；变化 <12% 记为稳定，最多 70 次。warmup_ms 记录在 run_metadata.json。', '',
        '模型使用 Step 4 的去光流完整设定。LCF 开启，基准用 16 帧中最早 5 帧，Pillow 宽 W240、高 H426，输出 15 步。1.0/1.5 秒档仅改为 30/45 输出。所有随机权重使用 seed 0，MobileNetV3-Small 用 torchvision IMAGENET1K_V1 特征层与 ImageNet RGB 归一化，GRU 随机初始化。', '',
        f'基准的图像分支在直接分段中占 {image.share_percent:.1f}%（平均 {image.mean_ms:.2f} ms；中位 {image.median_ms:.2f} ms）。同一次 forward 用 CUDA events 划分各阶段，包含 GPU 队列发射间隙；以同次同步墙钟时间减去分段总和得到余项，各项平均值可以相加。单项中位数一般不能直接相加。图中分色取同配置的分段平均占比乘未插桩中位时间。', '',
        '完整流程从已经解码到内存中的 RGB PIL 帧开始。all16 为作者数据路径等效的 16 帧预处理和传输；consumed5 只预处理实际会被 ConvLSTM 用到的 5 帧。预处理分列 bicubic resize、转 tensor 和 /255、GPU 传输；文件读取与 PNG 解码另计，含操作系统缓存影响。输入元数据张量已在 CPU 准备。', '',
        '实现细节：最新帧档在 16 帧中选后 5/3/1 帧。论文结构档用 3×32、输入卷积 K5/stride2，隐状态卷积 stride1，保留 2×2 池化。第 3 层输入宽 15 时，按卷积实际输出宽 8 分配隐状态，旧 floor 初始化会给 7。仅改首层档保留后四层结构。裁剪按每帧真实人框中心与扩张系数裁剪，裁剪范围限制在图像内。', '',
        'Mobile 在线档模拟连续五帧的滑窗，缓存前四帧 CNN 特征，在计时内只编码该窗最后一帧并重跑五步 GRU。缓存构建不计入在线时间；前四个特征分别用 batch 1 生成，在线档与五次独立 CNN 加一次 GRU 的图像状态做有效性校验。另记录与一次送 5 帧的差值。首次 FP16 缓存等价检查把两种批大小当作同一数值路径，出现差异后改用逐帧参考，见下方抽查结果。GRU 单个 32 维状态同时接给原来的 h、c 两路 32→512 投影。', '',
        'FP16 档的权重、输入、图像隐藏状态及轨迹/横穿输出为半精度。VAE 辅助重建和 KL 损失的归约保留 FP32，防止像素坐标平方溢出。代码的推论路径仍返回这些辅助量。参数量含模型中定义但未执行的 attrib 分支；MACs 计实际执行的 Conv/Linear/LSTM/GRU 矩阵乘，未计元素级运算、池化和数据搬运。', '',
        '| 方案 | 档位 | 中位 ms | P90 ms | 缩短 ms | 缩短 % | 参数量 | MACs（G） |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for row in results.itertuples():
        starts.append(f'| {row.group} | {row.label} | {row.median_ms:.2f} | {row.p90_ms:.2f} | {row.saved_ms:+.2f} | {row.saved_percent:+.1f} | {row.params:,} | {row.MACs/1e9:.3f} |')
    starts += ['', '![各设定的推论时间](inference_comparison.png)', '',
               '| 模块 | 均值 ms | 中位 ms | 同次墙钟占比 |', '|---|---:|---:|---:|']
    for row in modules.itertuples():
        starts.append(f'| {row.module} | {row.mean_ms:.2f} | {row.median_ms:.2f} | {row.share_percent:.1f}% |')
    starts += ['', '| 原始帧处理 | 流程中位 ms | 预处理中位 ms | 预处理占总时间 |',
               '|---|---:|---:|---:|']
    for mode, frame in preprocessing.groupby('mode'):
        f=frame.set_index('stage')
        prep=f.loc['preprocess_total_ms']
        starts.append(f'| {mode} | {f.loc["camera_memory_to_output_ms","median_ms"]:.2f} | {prep.median_ms:.2f} | {prep.share_percent:.1f}% |')
    starts += ['', 'summary.csv 有各档备注和计时。timing_samples.csv、pipeline_samples.csv、baseline_gate_samples.csv 为逐样本数据。module_breakdown.csv 和 pipeline_summary.csv 可查独立模块及预处理分解。']
    if not all(results.warmup_plateau):
        failed = ', '.join(results.loc[~results.warmup_plateau,'variant'])
        starts += ['', '到达预热上限仍未达到中位数稳定门槛的档位：' + failed + '。这些档位的时间应结合预热序列谨慎比较。']
    starts += ['', '| 在线档缓存校验 | 与五次逐帧 CNN 的状态最大绝对差 | 与一次 batch 5 CNN 的状态最大绝对差 |', '|---|---:|---:|']
    for entry in meta['variants']:
        check = entry.get('cache_check')
        if check:
            starts.append(f'| {entry["key"]} | {check["serial_max_abs_error"]:.8f} | {check["batch5_max_abs_difference"]:.8f} |')
    if meta['errors']:
        starts += ['', '未完成的档位及原因：']
        starts += [f'- {e["variant"]} · {e["error"]}' for e in meta['errors']]
    (OUT/'README.md').write_text('\n'.join(starts)+'\n')

def main():
    gate=json.loads((OUT/'baseline_gate.json').read_text())
    assert gate['passed']
    meta=json.loads((OUT/'run_metadata.json').read_text())
    assert len(meta['variants']) + len(meta['errors'])==21
    results, samples=aggregate(meta)
    modules=breakdown(samples)
    preprocess=pipeline()
    for name, frame in [('summary',results),('module_breakdown',modules),('pipeline_summary',preprocess),
                        ('timing_samples',samples)]:
        frame.to_csv(OUT/(name+'.csv'),index=False)
    bars(results,gate['historical_ms'])
    document(gate,meta,results,modules,preprocess)
    files=['README.md','summary.csv','module_breakdown.csv','pipeline_summary.csv','timing_samples.csv',
           'pipeline_samples.csv','baseline_gate_samples.csv','baseline_gate.json','run_metadata.json',
           'inference_comparison.png']
    temp=OUT/'.package.partial'
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(OUT/name,name)
    with zipfile.ZipFile(temp) as archive:
        assert archive.testzip() is None and archive.namelist()==files
    target=OUT/'PTINet_提案2_轻量化测速_结果.zip'
    temp.replace(target)
    print(target.name,target.stat().st_size,len(files),flush=True)

if __name__=='__main__':
    main()
