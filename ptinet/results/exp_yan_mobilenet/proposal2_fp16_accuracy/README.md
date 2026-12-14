# PTINet FP32 checkpoint 转 FP16 推论 · JAAD validation

目的：区分精度切换造成的变化、VAE 随机采样造成的变化，以及训练 seed 波动。先验证完整去光流模型和 D1/D2，再验证缩小设定三个预测时长的九个 checkpoint。

代码以测速 70bbe6c3852bf88ebd845db7eab52521271fa651 为基准。本次本地 commit 8f34b5ef68ff179889d9c6070a22eafc216dea64 提供默认关闭的 VAE 噪声输入，未推送。A 使用已存在的三个 FP32 checkpoint。B 固定 Step 10/11/12 的 61 个 train 视频、W120×H213、22 epoch、batch 2、lr 0.001、RGB 和 LCF 开启，光流关闭。按训练期间最低 val ADE 选择 checkpoint。0.5／1.0／1.5 秒分别输出 15／30／45 帧，验证 N=616／571／531。

每个 checkpoint 只构建一次验证 DataLoader（batch 2，包含最后不足一批的窗口）。所有模式用同一批窗口、预处理、权重和 eval 模式。FP16 同测速：模型参数与浮点输入转换到 FP16，ConvLSTM 状态同 dtype，VAE 辅助损失的归约用 FP32。轨迹后处理和指标计算统一用 FP32 原始观测位置及 FP32 运算。没有混入 autocast。

VAE 噪声在 CPU 以 FP32 生成，四个 VAE 各自使用确定性生成器，种子为 1000×评价 seed＋VAE 序号。两种精度的 seed 0 使用同一张量，只有 FP16 在使用前舍入到 FP16。FP32 seed 1 作为独立噪声对照，保留三个 pass 和噪声 SHA256。既有实验使用模型内部抽样，本报告新增的外部噪声协议与旧报告的噪声轨迹可能不同。

ADE/FDE 是位置像素误差。横穿标签和评价口径沿用之前：窗口得分是各未来步横穿概率的最大值，F1/Accuracy 阈值严格大于 0.5，PR-AUC 采用 average precision。逐步输出偏差也对比 max 欧氏距离（x,y）和 max 概率绝对差。

检查计数（跨 checkpoint 和 pass）：NaN 0、Inf 0 个受影响窗口。检查模型输出、主要 VAE/图像/ResNet、轨迹和横穿头所返回的张量。标识计数是非有限值检查，不是所有算子内部的硬件溢出计数。若某模式有非有限值，报告该模式可用 N，配对统计使用共同有限窗口。

置信区间按视频整群成对 bootstrap 10,000 次。对 F1、Accuracy、AP 同样在每次重抽样重新计算。三训练 seed 平均项对每次重抽样的三个配对差求均值，置信区间仅量化给定 checkpoint 的验证视频变动。FP32 三训练 seed 的 SD 独立列出；分母为 0 或不存在训练 seed 重复时，比值留空。

本轮观测：在缩小设定下，0.5／1.0／1.5 秒的三 seed 平均 ADE 差（FP16−FP32）依次为 −0.00037／−0.00080／−0.00044 px，FDE 差依次为 −0.00059／−0.00125／−0.00123 px。六个视频聚类区间均包含 0。相比之下，FP32 更换评价噪声 seed 的平均 ADE 差绝对值为 0.030／0.152／0.144 px。阈值 0.5 下全部 12 个模型的 F1 和 Accuracy 在精度切换前后一致。

1.0 秒缩小设定的 PR-AUC 平均值从 0.27086 到 0.24722，差 −0.02364，给定三个 checkpoint 的视频聚类区间 [−0.05604, −0.00299]。三个训练 seed 的 PR-AUC 差分别为 −0.05979、−0.01126、+0.00013，各 seed 的区间都包含 0。FP32 训练 seed 标准差为 0.03614。这里列的是逐项区间，未做多重比较校正。

| 条件 | 时长 | 训练 seed | FP32 ADE/FDE | FP16 ADE/FDE | FP16−FP32 ADE [95% CI] |
|---|---:|---:|---:|---:|---:|
| A noflow | 0.5 s | 0 | 11.6130 / 22.9458 | 11.6129 / 22.9455 | -0.0001 [-0.0011, +0.0007] |
| A D1 | 0.5 s | 0 | 12.1602 / 23.9062 | 12.1616 / 23.9091 | +0.0013 [-0.0005, +0.0033] |
| A D2 | 0.5 s | 0 | 12.1703 / 23.7912 | 12.1691 / 23.7883 | -0.0012 [-0.0023, -0.0001] |
| B image_noflow | 0.5 s | 0 | 13.9619 / 27.1499 | 13.9628 / 27.1516 | +0.0009 [+0.0001, +0.0016] |
| B image_noflow | 0.5 s | 1 | 14.0096 / 27.6554 | 14.0100 / 27.6554 | +0.0003 [-0.0006, +0.0015] |
| B image_noflow | 0.5 s | 2 | 13.5449 / 26.2235 | 13.5426 / 26.2199 | -0.0023 [-0.0045, +0.0001] |
| B image_noflow | 1.0 s | 0 | 28.8876 / 66.8048 | 28.8848 / 66.7989 | -0.0028 [-0.0055, +0.0003] |
| B image_noflow | 1.0 s | 1 | 29.2021 / 66.1541 | 29.2006 / 66.1523 | -0.0015 [-0.0034, +0.0005] |
| B image_noflow | 1.0 s | 2 | 28.1419 / 64.2450 | 28.1438 / 64.2489 | +0.0019 [+0.0003, +0.0035] |
| B image_noflow | 1.5 s | 0 | 50.1398 / 123.8317 | 50.1386 / 123.8292 | -0.0012 [-0.0038, +0.0016] |
| B image_noflow | 1.5 s | 1 | 53.9666 / 134.3054 | 53.9666 / 134.3054 | -0.0000 [-0.0024, +0.0023] |
| B image_noflow | 1.5 s | 2 | 49.6743 / 124.9753 | 49.6742 / 124.9741 | -0.0000 [-0.0030, +0.0029] |

![三个时长对比](precision_by_horizon.png)

![输出偏差的累计分布](output_deviation_distribution.png)

输出偏差分布表和偏差最大的窗口见 output_deviation.csv 和 extreme_windows.csv。validation_windows.csv 属性及逐窗误差可重算 paired_deltas.csv。small_fp32_baselines.csv 单独列出 9 个后续用作基准的结果、相对 checkpoint 路径和权重 SHA256。checkpoint 本地保存在 runs/，ZIP 只放结果。

| 新训练 | 实际训练墙钟分钟 |
|---|---:|
| jaad_small_image_noflow_out15_s0_fp16accuracy | 37.44 |
| jaad_small_image_noflow_out15_s1_fp16accuracy | 37.22 |
| jaad_small_image_noflow_out15_s2_fp16accuracy | 36.96 |
| jaad_small_image_noflow_out30_s0_fp16accuracy | 35.57 |
| jaad_small_image_noflow_out30_s1_fp16accuracy | 35.43 |
| jaad_small_image_noflow_out30_s2_fp16accuracy | 35.48 |
| jaad_small_image_noflow_out45_s0_fp16accuracy | 34.07 |
| jaad_small_image_noflow_out45_s1_fp16accuracy | 33.92 |
| jaad_small_image_noflow_out45_s2_fp16accuracy | 34.00 |


本目录发布汇总、图表及学习曲线。历史实验说明中的本机产物、原始数据、权重和逐窗口输出不随仓库分发。
