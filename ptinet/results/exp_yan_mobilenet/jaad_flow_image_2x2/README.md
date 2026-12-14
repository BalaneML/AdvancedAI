# JAAD 光流 × 图像编码器 2×2 · 第 1 部分

本地代码 `3278a2d7cfd218b20e87f84f5dc6c111d8398c69`，基于 `9dd612037bb30f725cc00c87b66ec015425471a5`。只用完整 JAAD train 与 validation。输入 16 帧、预测 15 帧（0.5 秒），2006 个训练窗口、616 个验证窗口。四格统一开 LCF，batch 2、22 epoch、lr 0.001，按训练内最低 val ADE 选 checkpoint；最终评价 FP32，共享外部 VAE 噪声 seed 0。每格 3 个训练 seed。沿用 7 个已有 checkpoint 和逐窗口评价，新训练 5 次。未启动第 2 部分。

ConvLSTM 用最旧 5 帧；MobileNetV3-Small 使用 ImageNet 预训练后全量微调，GRU 接原预测头，使用最新 5 帧。两者都用整图 W240×H426。新训练复用之前逐元素核对过的 RGB 读取优化。有光流格使用相同的官方 RAFT 960×540 RGBA 缓存和原 ResNet-50 光流分支。未重算缓存。D1 使用此前 FP16 检查里的 FP32 同噪声结果，其他已有格子使用补充验证 A 的中间结果。窗口顺序、训练设置、seed、checkpoint 校验及光流缓存覆盖见 preflight.json。

配对差为候选减对照。交互作用为 MobileNet 下去掉光流的配对差减去 ConvLSTM 下相同的配对差。95% CI 来自 10,000 次整视频聚类 bootstrap，同一抽样用于所有配对和 seed。PR-AUC 使用 average precision，F1 和 Accuracy 使用 0.5 阈值。逐窗口和分场景保留 N。

时间在同一张 RX 9070 XT、batch 1、FP32 上计，30 次预热后记录 100 个样本。纯模型含 GPU forward，完整流程从解码后的原始帧及已有轨迹特征在内存中时开始，含缩放、归一化、传输、RAFT 与模型。主表的稳态结果对有光流格现场算一个新 RAFT 帧对，复用 15 张历史光流；另实测冷启动每窗口完整算 16 个帧对。沿用原光流 t→t+1 定义，稳态最晚的光流需要下一帧到达；视频末尾按原规则用前一帧。表内只计计算时间。模型时间、稳态与冷启动时间均含逐样本记录。实际训练/评价秒数见 summary.csv，学习曲线星号标最佳 checkpoint。

第 2 部分耗时按新跑的两个原模型实际耗时及 1.0/1.5 秒已有的窗口数比例外推，上限给长解码和变动留 20% 余量。估算仅包含训练，缺失光流补算和评价需等确认方案后核定。

## 逐 seed 指标

```text
         cell  seed     ADE     FDE  F1  Accuracy  PR_AUC   N  reused
    flow_conv     0 12.1602 23.9062 0.0    0.8831  0.2359 616    True
    flow_conv     1 11.4755 22.5142 0.0    0.8831  0.1630 616   False
    flow_conv     2 11.8135 23.2055 0.0    0.8831  0.1389 616   False
  flow_mobile     0 11.4501 22.4724 0.0    0.8831  0.1186 616   False
  flow_mobile     1 11.7571 22.8250 0.0    0.8831  0.1256 616   False
  flow_mobile     2 11.9044 23.5779 0.0    0.8831  0.1085 616   False
  noflow_conv     0 11.6130 22.9458 0.0    0.8831  0.1416 616    True
  noflow_conv     1 12.2162 24.1092 0.0    0.8831  0.1723 616    True
  noflow_conv     2 11.3785 22.4083 0.0    0.8831  0.1341 616    True
noflow_mobile     0 11.3214 22.1186 0.0    0.8831  0.1762 616    True
noflow_mobile     1 11.8363 22.8915 0.0    0.8831  0.1487 616    True
noflow_mobile     2 11.3077 21.7948 0.0    0.8831  0.1485 616    True
```

## 三 seed 配对差值

```text
                   contrast metric   delta   low95  high95
       remove_flow_convlstm    ADE -0.0805 -0.3763  0.2535
       remove_flow_convlstm    FDE -0.0542 -0.7122  0.6810
         remove_flow_mobile    ADE -0.2154 -0.5934  0.2271
         remove_flow_mobile    FDE -0.6901 -1.5341  0.2538
   switch_encoder_with_flow    ADE -0.1126 -0.4892  0.2352
   switch_encoder_with_flow    FDE -0.2502 -1.1320  0.5368
switch_encoder_without_flow    ADE -0.2474 -0.5979  0.0705
switch_encoder_without_flow    FDE -0.8861 -1.6425 -0.2085
    change_both_vs_original    ADE -0.3280 -0.7111  0.0869
    change_both_vs_original    FDE -0.9403 -1.7719 -0.0694
                interaction    ADE -0.1348 -0.5168  0.2619
                interaction    FDE -0.6359 -1.5129  0.3043
```

## 推论时间（毫秒）

```text
         cell   mode   N  median_ms  P90_ms
    flow_conv   cold 100    3192.87 3328.27
    flow_conv  model 100     212.44  226.02
    flow_conv steady 100     456.70  475.57
  flow_mobile   cold 100    2787.39 3059.91
  flow_mobile  model 100      64.07   65.76
  flow_mobile steady 100     290.74  311.94
  noflow_conv  model 100     171.55  185.15
  noflow_conv steady 100     187.11  202.85
noflow_mobile  model 100      18.41   19.83
noflow_mobile steady 100      34.03   37.43
```

## 第 2 部分训练估时

```text
 output  train_windows_reference  val_windows_reference  estimated_three_runs_hours_low  estimated_three_runs_hours_high
     30                     1887                    571                           19.94                            25.71
     45                     1773                    531                           18.69                            24.10
```


本目录发布汇总、图表及学习曲线。历史实验说明中的本机产物、原始数据、权重和逐窗口输出不随仓库分发。
