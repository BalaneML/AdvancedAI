# PTINet JAAD 第 2 部分 · 1.0 与 1.5 秒

比较原模型（有光流＋ConvLSTM＋LCF）与最终方案（无光流＋MobileNetV3-Small＋GRU＋LCF）。用完整 JAAD 训练数据，batch 2、22 epoch、lr 0.001。观测 16 帧，预测 15／30／45 帧。两种模型均用整图 W240×H426。原模型用最旧 5 帧，最终方案用最新 5 帧。仅使用 train 和 validation。

第 2 部分本地 commit `482a7705e4dcc71af5287bac3972b3946fa4bc2b`，基于第 1 部分 `3278a2d7cfd218b20e87f84f5dc6c111d8398c69`。新训练原模型 6 次，按 1.5 秒 seed 0、1、2 后接 1.0 秒 seed 0、1、2。沿用已完成的 6 个长时长 MobileNet checkpoint。其中 6 个复用既有评价，其余按同一协议重新评价。0.5 秒直接沿用第 1 部分的同组对照。未访问 test，未重测推理时间。

每次训练按最低验证 ADE 选 checkpoint。最终评价为 FP32、外部 VAE 噪声 seed 0、batch 2，保留末尾不足一批的窗口。同一预测时长内对齐两组的验证窗口顺序、标签与噪声 SHA256。训练中的验证沿用原训练代码的 drop_last，因此奇数窗口时末条只用于最终评价。

配对差为最终方案减原模型。ADE/FDE 为负表示最终方案的误差更小。视频聚类 bootstrap 使用 10,000 次抽样，并对同一时长的各 seed 使用相同的抽样视频权重，三 seed 差值等权平均。区间反映固定的这三个训练 seed 下验证视频的变化。三个时长分别使用可用的验证窗口，表内差值按时长独立估计。F1、Accuracy 的阈值严格大于 0.5，PR-AUC 按 average precision 计算。

原 960×540 RGBA 彩色光流缓存所需并集为 24,010 张，补算 0 张。本次补算阶段用时 0.0 秒。按时长分开统计见 flow_completion.json。如中断后续补，补算时间以最后一次作业记录单列。生成采用原版 RAFT-things、FP32、20 iter、相同帧对和色轮。

训练耗时为每次完整训练的墙钟时间，训练中断时可包含暂停；逐模型见 summary.csv。学习曲线星标为所选 epoch，原始训练损失和验证 ADE 在 epoch_curves.csv。逐窗口结果见 validation_windows.csv。

## 三个预测时长的配对结果

```text
 seconds   N metric   delta   low95  high95
     0.5 616    ADE -0.3280 -0.7111  0.0869
     0.5 616    FDE -0.9403 -1.7719 -0.0694
     1.0 571    ADE -1.3113 -2.3755 -0.3655
     1.0 571    FDE -3.5158 -6.3679 -0.8356
     1.5 531    ADE -0.9495 -2.3376  0.3088
     1.5 531    FDE -3.8986 -7.4959 -0.8140
```

## 每个模型的指标和训练用时

```text
 seconds          cell  seed   N     ADE      FDE     F1  Accuracy  PR_AUC  training_hours  training_reused  evaluation_reused
     0.5     flow_conv     0 616 12.1602  23.9062 0.0000    0.8831  0.2359          8.4274             True               True
     0.5 noflow_mobile     0 616 11.3214  22.1186 0.0000    0.8831  0.1762          0.7496             True               True
     0.5     flow_conv     1 616 11.4755  22.5142 0.0000    0.8831  0.1630          7.0885             True               True
     0.5 noflow_mobile     1 616 11.8363  22.8915 0.0000    0.8831  0.1487          0.6627             True               True
     0.5     flow_conv     2 616 11.8135  23.2055 0.0000    0.8831  0.1389          7.6179             True               True
     0.5 noflow_mobile     2 616 11.3077  21.7948 0.0000    0.8831  0.1485          0.7029             True               True
     1.0     flow_conv     0 571 24.2313  55.1370 0.0000    0.7653  0.3404          6.9288            False              False
     1.0 noflow_mobile     0 571 23.3743  53.1273 0.0000    0.7653  0.4251          0.7160             True               True
     1.0     flow_conv     1 571 24.9792  57.0332 0.0000    0.7653  0.3669          6.7664            False              False
     1.0 noflow_mobile     1 571 24.2446  53.9236 0.0000    0.7653  0.3095          0.6737             True               True
     1.0     flow_conv     2 571 26.1063  59.4620 0.0000    0.7653  0.3004          6.7653            False              False
     1.0 noflow_mobile     2 571 23.7639  54.0338 0.0000    0.7653  0.3201          0.7178             True               True
     1.5     flow_conv     0 531 41.0539 100.6755 0.0000    0.6384  0.4884          6.4729            False              False
     1.5 noflow_mobile     0 531 41.2972  99.9520 0.0000    0.6384  0.5792          0.7674             True               True
     1.5     flow_conv     1 531 40.9281 101.8389 0.5367    0.6911  0.5963          6.3919            False              False
     1.5 noflow_mobile     1 531 41.5383 100.9222 0.0000    0.6384  0.6059          0.7774             True               True
     1.5     flow_conv     2 531 44.1449 109.1721 0.0000    0.6384  0.4810          6.5234            False              False
     1.5 noflow_mobile     2 531 40.4429  99.1166 0.0000    0.6384  0.3490          0.8212             True               True
```


本目录发布汇总、图表及学习曲线。历史实验说明中的本机产物、原始数据、权重和逐窗口输出不随仓库分发。
