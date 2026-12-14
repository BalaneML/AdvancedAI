# PTINet JAAD test 集最终评价

冻结第 1、2 部分按 validation 最低 ADE 选出的 18 个 checkpoint。原模型为有光流＋ConvLSTM＋LCF，最终方案为无光流＋MobileNetV3-Small＋GRU＋LCF。三个时长各含训练 seed 0、1、2。未重新训练、换权重或改预测设置。

评价本地 commit `d0066a98e037382df7c14d53ed28019dd8ca856c`。沿用 FP32、外部 VAE 噪声 seed 0、batch 2，使用最后一个不足一批的窗口。同一时长的所有 checkpoint 对齐窗口顺序、标签和噪声哈希。RGB 在线采用与此前缓存相同的读取与缩放。

配对差为最终方案减原模型。ADE、FDE 为负表示最终方案误差更小。置信区间来自 10,000 次按视频聚类 bootstrap，跨 seed 使用相同的重采样权重。三 seed 平均比较中，三个配对的差值等权。F1 和 Accuracy 的阳性阈值为严格大于 0.5，PR-AUC 使用 average precision。

共评价 18 个 checkpoint，非有限窗口累计 0 个。若有非有限输出，汇报总窗口数与可用窗口数，配对比较只使用两边共同有效的窗口。

光流所需窗口帧去重后 3,556 张，补算 0 张，本次补算阶段用时 0.0 秒。沿用官方 RAFT-things、FP32、20 次迭代、960×540 RGBA、原有帧对和色轮。

## Validation 与 test 并列（3 seed 平均，单位 px）

```text
 horizon_seconds          cell  validation_N  test_N  validation_ADE_mean  test_ADE_mean  validation_FDE_mean  test_FDE_mean
             0.5     flow_conv           616     416              11.8164        11.8090              23.2086        22.5077
             0.5 noflow_mobile           616     416              11.4885        11.2002              22.2683        20.8252
             1.0     flow_conv           571     373              25.1056        23.7854              57.2107        49.5195
             1.0 noflow_mobile           571     373              23.7943        21.8818              53.6949        46.1992
             1.5     flow_conv           531     337              42.0423        36.1638             103.8955        81.6500
             1.5 noflow_mobile           531     337              41.0928        35.8878              99.9969        80.3839
```

## Test 逐模型结果

```text
 output          cell  seed   N  valid_N  best_epoch     ADE     FDE     F1  Accuracy  PR_AUC
     15     flow_conv     0 416      416          22 12.3124 23.5045 0.0000    0.9399  0.1426
     15 noflow_mobile     0 416      416          15 11.0945 20.7585 0.0000    0.9399  0.1188
     15     flow_conv     1 416      416          20 11.4395 21.6180 0.0000    0.9399  0.1184
     15 noflow_mobile     1 416      416          11 11.2146 20.6127 0.0000    0.9399  0.1665
     15     flow_conv     2 416      416          17 11.6751 22.4007 0.0000    0.9399  0.0721
     15 noflow_mobile     2 416      416          13 11.2914 21.1044 0.0000    0.9399  0.0845
     30     flow_conv     0 373      373          21 25.2741 52.6050 0.0000    0.8713  0.2345
     30 noflow_mobile     0 373      373          22 21.2286 45.7231 0.0000    0.8713  0.3728
     30     flow_conv     1 373      373          16 22.9649 47.5434 0.0000    0.8713  0.2668
     30 noflow_mobile     1 373      373          15 23.5098 49.3210 0.0000    0.8713  0.1649
     30     flow_conv     2 373      373           8 23.1172 48.4103 0.0000    0.8713  0.2202
     30 noflow_mobile     2 373      373          15 20.9071 43.5534 0.0000    0.8713  0.2366
     45     flow_conv     0 337      337          13 37.0405 82.0052 0.0000    0.7982  0.3447
     45 noflow_mobile     0 337      337          14 36.5238 79.7628 0.0000    0.7982  0.5492
     45     flow_conv     1 337      337          18 35.2914 81.2160 0.3398    0.5964  0.3051
     45 noflow_mobile     1 337      337          19 35.7906 81.2435 0.0000    0.7982  0.4580
     45     flow_conv     2 337      337           7 36.1593 81.7288 0.0000    0.7982  0.2640
     45 noflow_mobile     2 337      337          21 35.3489 80.1455 0.0000    0.7982  0.2177
```

## Test 配对差（3 seed 平均，单位 px）

```text
 horizon_seconds metric  N_paired   delta   low95  high95
             0.5    ADE       416 -0.6088 -1.3574 -0.0899
             0.5    FDE       416 -1.6825 -3.3432 -0.5470
             1.0    ADE       373 -1.9035 -3.3181 -0.4090
             1.0    FDE       373 -3.3204 -6.6146  0.1041
             1.5    ADE       337 -0.2760 -2.1997  1.4914
             1.5    FDE       337 -1.2661 -5.5362  3.0090
```

逐 seed 区间见 test_paired_bootstrap.csv，所有 validation 与 test 指标见两个 validation_test 表。test_windows.csv 保存逐窗口数据，checkpoint_manifest.json 保存锁定的权重哈希及验证集最佳轮次。


本目录发布汇总、图表及学习曲线。历史实验说明中的本机产物、原始数据、权重和逐窗口输出不随仓库分发。
