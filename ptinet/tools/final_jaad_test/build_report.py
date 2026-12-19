"""Package one-pass test results, matched-video effects and validation reference."""
import sys
import zipfile

import numpy as np
import pandas as pd

from final_test import OUT,ROOT,SCOPE,CELLS,IDENTITY,METRICS,VALIDATION,c,plan,read
sys.path.insert(0,str(ROOT/'scripts/fp16_eval'))
from stats import cluster_bootstrap


def main():
    prepared=plan()
    target=OUT/'PTINet_JAAD_test_最终评价.zip'
    dest=OUT/'final'
    dest.mkdir(exist_ok=True)
    windows={}
    clean_windows={}
    rows=[]
    for record in prepared['records']:
        run=record['run']
        folder=OUT/run
        result=read(folder/'complete.json')
        frame=pd.read_csv(folder/'windows.csv',float_precision='round_trip')
        out,cell,seed=(record[k] for k in ('output','cell','seed'))
        expected=prepared['windows'][str(out)]
        assert result['N']==len(frame)==expected['N'] and result['noise_sha256']==expected['noise_sha256']
        assert result['checkpoint_sha256']==record['checkpoint_sha256']
        ident=pd.read_csv(OUT/f'window_identity_out{out}.csv')
        pd.testing.assert_frame_equal(frame[IDENTITY],ident[IDENTITY])
        key=(out,cell,seed)
        windows[key]=frame.assign(output=out,cell=cell,seed=seed,run=run)
        clean_windows[key]=frame.copy()
        clean_windows[key].loc[frame.nonfinite,['ADE','FDE','score']]=np.nan
        rows.append(result)
    assert len(windows)==len(rows)==18
    summary=pd.DataFrame(rows)
    assert not summary.duplicated(['output','cell','seed']).any()
    paired=[]
    for out in SCOPE:
        refs=[]
        for seed in range(3):
            left=clean_windows[out,CELLS[0],seed]
            right=clean_windows[out,CELLS[1],seed]
            data=left[IDENTITY].copy()
            for m in ('ADE','FDE','score'):
                data['original_'+m]=left[m]
                data['final_'+m]=right[m]
            refs.append(data)
        for seed,r in [(str(i),[d]) for i,d in enumerate(refs)]+[('mean',refs)]:
            n=len(r[0])
            keys=[f'{side}_{m}' for side in ('original','final') for m in ('ADE','FDE','score')]
            valid=np.logical_and.reduce([np.isfinite(f[keys]).all(axis=1).to_numpy() for f in r])
            if valid.any():
                delta,lo,hi,n_pair,v=cluster_bootstrap(r,'original','final')
            else:
                delta=lo=hi=[None]*len(METRICS)
                n_pair=v=0
            for j,metric in enumerate(METRICS):
                paired.append(dict(output=out,horizon_seconds=out/30,seed=seed,metric=metric,
                                   delta=delta[j],low95=lo[j],high95=hi[j],N=n,N_paired=n_pair,videos=v))
    effects=pd.DataFrame(paired)
    val=pd.read_csv(VALIDATION/'part2/summary.csv',float_precision='round_trip')
    assert len(val)==18
    merged=val[['output','cell','seed','checkpoint_sha256','N',*METRICS]].merge(
        summary[['output','cell','seed','checkpoint_sha256','N','valid_N',*METRICS]],
        on=['output','cell','seed','checkpoint_sha256'],suffixes=('_val','_test'),validate='one_to_one')
    assert len(merged)==18
    comparison=[]
    for (out,cell),block in merged.groupby(['output','cell']):
        row=dict(output=out,horizon_seconds=out/30,cell=cell,seed_count=3,
                 validation_N=int(block.N_val.iloc[0]),test_N=int(block.N_test.iloc[0]),
                 test_valid_N_min=int(block.valid_N.min()))
        for m in METRICS:
            for origin,part in [('validation','val'),('test','test')]:
                x=block[m+'_'+part]
                row[f'{origin}_{m}_mean']=x.mean(skipna=False)
                row[f'{origin}_{m}_SD']=x.std(ddof=1,skipna=False)
        comparison.append(row)
    table=pd.DataFrame(comparison)
    for filename,frame in [('test_per_checkpoint',summary),('test_paired_bootstrap',effects),
                           ('validation_test_by_model',table),('validation_test_per_checkpoint',merged),
                           ('test_windows',pd.concat(windows.values(),ignore_index=True))]:
        frame.to_csv(dest/(filename+'.csv'),index=False,float_format='%.17g')
    cache=read(OUT/'flow_completion.json')
    c.atomic(dest/'checkpoint_manifest.json',prepared)
    c.atomic(dest/'flow_completion.json',cache)
    delta=effects[(effects.seed=='mean')&effects.metric.isin(['ADE','FDE'])]
    numbers=table[['horizon_seconds','cell','validation_N','test_N','validation_ADE_mean',
                   'test_ADE_mean','validation_FDE_mean','test_FDE_mean']]
    invalid=int((summary.N-summary.valid_N).sum())
    lines=[
        '# PTINet JAAD test 集最终评价',
        '冻结第 1、2 部分按 validation 最低 ADE 选出的 18 个 checkpoint。'
        '原模型为有光流＋ConvLSTM＋LCF，最终方案为无光流＋MobileNetV3-Small＋GRU＋LCF。'
        '三个时长各含训练 seed 0、1、2。未重新训练、换权重或改预测设置。',
        f'评价本地 commit `{prepared["commit"]}`。'
        '沿用 FP32、外部 VAE 噪声 seed 0、batch 2，使用最后一个不足一批的窗口。'
        '同一时长的所有 checkpoint 对齐窗口顺序、标签和噪声哈希。RGB 在线采用与此前缓存相同的读取与缩放。',
        '配对差为最终方案减原模型。ADE、FDE 为负表示最终方案误差更小。'
        '置信区间来自 10,000 次按视频聚类 bootstrap，跨 seed 使用相同的重采样权重。'
        '三 seed 平均比较中，三个配对的差值等权。F1 和 Accuracy 的阳性阈值为严格大于 0.5，PR-AUC 使用 average precision。',
        f'共评价 {len(summary)} 个 checkpoint，非有限窗口累计 {invalid} 个。'
        '若有非有限输出，汇报总窗口数与可用窗口数，配对比较只使用两边共同有效的窗口。',
        f'光流所需窗口帧去重后 {cache["required_unique"]:,} 张，补算 {cache["computed"]:,} 张，'
        f'本次补算阶段用时 {cache["seconds"]:.1f} 秒。沿用官方 RAFT-things、FP32、20 次迭代、'
        '960×540 RGBA、原有帧对和色轮。',
        '## Validation 与 test 并列（3 seed 平均，单位 px）\n\n```text\n'+numbers.round(4).to_string(index=False)+'\n```',
        '## Test 逐模型结果\n\n```text\n'+summary[['output','cell','seed','N','valid_N','best_epoch',*METRICS]].round(4).to_string(index=False)+'\n```',
        '## Test 配对差（3 seed 平均，单位 px）\n\n```text\n'+delta[['horizon_seconds','metric','N_paired','delta','low95','high95']].round(4).to_string(index=False)+'\n```',
        '逐 seed 区间见 test_paired_bootstrap.csv，所有 validation 与 test 指标见两个 validation_test 表。'
        'test_windows.csv 保存逐窗口数据，checkpoint_manifest.json 保存锁定的权重哈希及验证集最佳轮次。',
    ]
    (dest/'README.md').write_text('\n\n'.join(lines)+'\n')
    temp=target.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for item in sorted(dest.iterdir()):
            assert item.is_file() and item.stat().st_size>0
            z.write(item,item.name)
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
    temp.replace(target)
    print('REPORT_READY',target,flush=True)


if __name__=='__main__':
    main()
