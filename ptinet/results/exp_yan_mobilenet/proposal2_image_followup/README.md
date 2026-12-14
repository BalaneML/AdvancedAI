# PTINet 提案 2 · 完整 JAAD 图像分支补充验证

汇报范围为 final，源码 commit `9dd612037bb30f725cc00c87b66ec015425471a5`，基于 `000729fbd74ee21ba5d05aa1f91532efb624dfaf`。只读取完整训练集和 validation。训练 FP32、batch 2、22 epoch、lr 0.001、关闭光流，按训练中最低 val ADE 保留 checkpoint。最终评价使用 eval 模式、FP32、固定外部 VAE 噪声 seed 0，保留最后一批。已有 checkpoint 沿用并校验 SHA256。配置、实际训练和评价耗时分别见 run_settings.json 和 summary.csv。

MobileNetV3-Small 使用 ImageNet 预训练后全量微调，接 GRU 及原有投影。整图使用 W240×H426、PIL bicubic；在 16 个观测帧内取最新或最旧 5 帧。训练复用 RGB uint8 缓存。preflight.json 列出缓存硬链接复用、新增数和各时长新旧输入逐像素校验。

paired_bootstrap.csv 报告方法减对照，负 ADE/FDE 表示误差更小。每次 10,000 抽、整视频聚类、同一抽样权重用于同一对照的所有 seed，区间对应固定训练 seed 集合。每个 seed 和 seed 等权平均均列出。PR-AUC 按 average precision 计算，F1 与 Accuracy 阈值为严格大于 0.5。分场景使用既有标签规则，行人观测期首末中心距离 >5 px 记为移动，自车按多数帧动作分类。时长图使用各时长的完整 validation，三个时长的窗口数可能不同，图中改善等于配对差取负。0.5 秒跨时长图统一用 seed 0–2，第 B 部分单独给出 8 个 seed。1.0 和 1.5 秒未训练 ConvLSTM。

D 的 FP16 沿用半精度权重和输入、VAE 辅助损失归约及轨迹积分用 FP32。同一 checkpoint 和窗口共享同一组 FP32 噪声，另以 FP32 seed 1 测采样波动。完整流程从解码后的 RGB 和轨迹输入在内存中的时刻计，含缩放、转 tensor、GPU 同步传输及 forward，ImageNet 归一化在模型内并计入 forward。在线模式计入一个新帧、GRU 和缓存更新，旧四帧的已算特征在计时前准备。硬盘读取、PNG 解码和外部检测跟踪不计时。每档 50 次预热和 100 次同步计时，分开列 FP32 和 FP16。D 中间报告先评价已存在的第 1 组；A 的六个 MobileNet 模型的精度检查随训练补齐。

## 本阶段指标

```text
                                ADE       FDE   F1  Accuracy  PR_AUC
output cell
15     convlstm_oldest_lcf  11.7359   23.1544  0.0    0.8831  0.1494
       mobile_latest        11.1170   21.7098  0.0    0.8831  0.1377
       mobile_latest_lcf    11.4885   22.2683  0.0    0.8831  0.1578
       mobile_oldest_lcf    11.3029   21.8595  0.0    0.8831  0.1857
       trajectory           11.1607   21.8937  0.0    0.8831  0.1300
       trajectory_lcf       11.3560   21.9839  0.0    0.8831  0.1703
30     mobile_latest        23.2319   54.2093  0.0    0.7653  0.2834
       mobile_latest_lcf    23.7943   53.6949  0.0    0.7653  0.3516
       trajectory           23.6529   54.9882  0.0    0.7653  0.2700
45     mobile_latest        40.8542  103.4851  0.0    0.6384  0.4080
       mobile_latest_lcf    41.0928   99.9969  0.0    0.6384  0.5114
       trajectory           40.6966  103.3689  0.0    0.6384  0.4099
```

## 配对差与 95% 区间

```text
stage  output                cell           reference  seed_count metric   delta   low95  high95   N
    B      15       mobile_latest          trajectory           8    ADE -0.0438 -0.2634  0.1635 616
    B      15       mobile_latest          trajectory           8    FDE -0.1839 -0.6935  0.2799 616
    C      15       mobile_latest          trajectory           3    ADE -0.1468 -0.4601  0.1879 616
    C      15       mobile_latest          trajectory           3    FDE -0.2569 -1.0429  0.5382 616
    C      15   mobile_latest_lcf          trajectory           3    ADE  0.2629 -0.0377  0.5868 616
    C      15   mobile_latest_lcf          trajectory           3    FDE  0.3202 -0.3409  0.9534 616
    C      30       mobile_latest          trajectory           3    ADE -0.4210 -0.9631  0.0820 571
    C      30       mobile_latest          trajectory           3    FDE -0.7789 -1.9681  0.3618 571
    C      30   mobile_latest_lcf          trajectory           3    ADE  0.1414 -0.7906  0.8984 571
    C      30   mobile_latest_lcf          trajectory           3    FDE -1.2932 -3.9803  0.8963 571
    C      45       mobile_latest          trajectory           3    ADE  0.1576 -1.0746  1.4282 531
    C      45       mobile_latest          trajectory           3    FDE  0.1161 -3.0403  3.2990 531
    C      45   mobile_latest_lcf          trajectory           3    ADE  0.3962 -1.3284  1.8385 531
    C      45   mobile_latest_lcf          trajectory           3    FDE -3.3720 -8.6464  0.9889 531
    A      15   mobile_latest_lcf convlstm_oldest_lcf           3    ADE -0.2474 -0.5979  0.0705 616
    A      15   mobile_latest_lcf convlstm_oldest_lcf           3    FDE -0.8861 -1.6425 -0.2085 616
    A      15   mobile_oldest_lcf convlstm_oldest_lcf           3    ADE -0.4330 -1.0100  0.0348 616
    A      15   mobile_oldest_lcf convlstm_oldest_lcf           3    FDE -1.2949 -2.5041 -0.3272 616
    A      15   mobile_latest_lcf   mobile_oldest_lcf           3    ADE  0.1856 -0.1700  0.6125 616
    A      15   mobile_latest_lcf   mobile_oldest_lcf           3    FDE  0.4088 -0.3070  1.2557 616
    A      15   mobile_latest_lcf      trajectory_lcf           3    ADE  0.1324 -0.1305  0.4257 616
    A      15   mobile_latest_lcf      trajectory_lcf           3    FDE  0.2844 -0.3078  0.9381 616
    A      15   mobile_oldest_lcf      trajectory_lcf           3    ADE -0.0532 -0.3819  0.2524 616
    A      15   mobile_oldest_lcf      trajectory_lcf           3    FDE -0.1244 -0.7891  0.4944 616
    A      15 convlstm_oldest_lcf      trajectory_lcf           3    ADE  0.3799  0.0678  0.7749 616
    A      15 convlstm_oldest_lcf      trajectory_lcf           3    FDE  1.1705  0.5308  2.0201 616
```

## 完整流程时间（毫秒）

```text
               mode  median_total_ms  P90_total_ms
mobile_fp16_5frames           28.393        30.658
 mobile_fp16_online           24.202        24.966
mobile_fp32_5frames           29.508        33.639
 mobile_fp32_online           25.972        27.173
         trajectory           10.319        11.080
```

检查了 9 个 MobileNet checkpoint 的三个推论分支。各分支有 NaN 的窗口累计 0，有 Inf 的窗口累计 0。


本目录发布汇总、图表及学习曲线。历史实验说明中的本机产物、原始数据、权重和逐窗口输出不随仓库分发。
