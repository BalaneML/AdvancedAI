# 提案 2 精度验证 · 第 1 部分：图像与 LCF 的作用

目的：先验证缩小设定是否保留图像贡献，再用独立训练检验完整数据中的图像贡献。只给实验结果，第二部分等待选择 S 或 F。

代码基于 FP16 精度检查 commit 8f34b5ef68ff179889d9c6070a22eafc216dea64，本次本地 commit 0f3340ca1bfd89770381e3c0142a7ca7b471f75b。part1_image_factorial 默认关闭，仅用于约束对照实验为 JAAD、0.5 秒、无光流、validation-only 和可续跑。模型主体没有改变。

协议：固定 61 个 train 视频和 W120×H213（缩小，353 个训练窗口），或完整 train、W240×H426（2006 个训练窗口）；val 都是同序 616 个窗口。input16/output15/stride16，batch2，22 epoch，lr0.001，workers8。各条件启停 RGB/LCF，关闭光流。最佳 checkpoint 取训练内最低 val ADE。全部 checkpoint 用同一验证顺序、FP32 和外部 VAE FP32 噪声 seed 0 重评。不同条件共享启用的 VAE 噪声流，同序验证，原轨迹结果不直接复用数值。

完整图像＋LCF seed0 取自 Step 4（实测 6.36 小时）。新增两个 seed 估计 12.72 小时，超过 12 小时门槛，未跑。完整设定的图像效应只可比较 LCF 开启下的 seed0；没有完整图像单独组。缩小因素对照包含全部四格和三个 seed。

指标：ADE/FDE 为像素误差；F1、Accuracy、PR-AUC 使用相同的逐窗最大横穿概率、阈值严格 >0.5 和 average precision 口径。配对差为候选减对照，ADE/FDE 负值表示误差更小。相同窗口按视频聚类重采样 10,000 次。三 seed 平均项在每次重采样内平均三个对应差值，区间反映验证视频波动。

| 设定 | 条件 | Seed 数 | ADE 均值 ± SD | FDE 均值 ± SD |
|---|---|---:|---:|---:|
| full | image_lcf | 1 | 11.6130 | 22.9458 |
| full | lcf | 3 | 11.3560 ± 0.2001 | 21.9839 ± 0.4199 |
| full | trajectory | 3 | 11.2255 ± 0.1809 | 21.9481 ± 0.2721 |
| small | image | 3 | 12.9708 ± 0.2014 | 25.5496 ± 0.2896 |
| small | image_lcf | 3 | 13.8388 ± 0.2557 | 27.0096 ± 0.7262 |
| small | lcf | 3 | 13.4914 ± 0.2518 | 26.3749 ± 0.6771 |
| small | trajectory | 3 | 12.9136 ± 0.2667 | 25.6279 ± 0.7456 |

| 设置 | 配对 | Seed | ADE 差 [95% CI] | FDE 差 [95% CI] |
|---|---|---|---:|---:|
| full | image_when_lcf_on | 0 | +0.3470 [-0.1191, +0.9127] | +0.9566 [-0.0685, +2.2324] |
| full | lcf_when_image_off | mean_3_seeds | +0.1305 [-0.2377, +0.5036] | +0.0358 [-0.9205, +0.9260] |
| full | image_lcf_joint_vs_trajectory | 0 | +0.5188 [-0.0049, +1.1580] | +1.2755 [+0.0154, +2.7766] |
| small | image_when_lcf_off | mean_3_seeds | +0.0572 [-0.2553, +0.4228] | -0.0783 [-0.7669, +0.7002] |
| small | image_when_lcf_on | mean_3_seeds | +0.3474 [-0.0401, +0.7837] | +0.6347 [-0.2156, +1.5653] |
| small | lcf_when_image_off | mean_3_seeds | +0.5778 [+0.1108, +1.0273] | +0.7470 [-0.3143, +1.7679] |
| small | lcf_when_image_on | mean_3_seeds | +0.8680 [+0.3188, +1.4484] | +1.4600 [+0.2283, +2.7317] |
| small | image_lcf_joint_vs_trajectory | mean_3_seeds | +0.9252 [+0.2872, +1.6199] | +1.3817 [-0.0492, +2.8827] |

学习曲线的实线是每轮验证 ADE，虚线是 TensorBoard total train loss，星号是实际选择的 checkpoint。不同 LCF 条件的损失项组成不同，因此训练损失只在同一 run 内比较。训练损失下降而验证 ADE 上升是晚期恶化的迹象，也可能受随机 VAE 验证或优化波动影响。下表列出每个缩小图像条件从最佳轮到第 22 轮的变化。

| 缩小条件 | Seed | 最佳轮 | 第 22 轮 − 最佳轮 ADE (px) | 同期总训练损失变化 |
|---|---:|---:|---:|---:|
| image_lcf | 0 | 13 | +2.8795 | -18025.5000 |
| image | 0 | 8 | +3.6159 | -65273.1523 |
| image_lcf | 1 | 13 | +2.6123 | -12995.2773 |
| image | 1 | 10 | +7.0399 | -37849.6172 |
| image_lcf | 2 | 12 | +2.7126 | -25361.5605 |
| image | 2 | 16 | +0.7165 | -10863.6367 |

![缩小设定曲线](small_learning_curves.png)

![完整数据曲线](full_learning_curves.png)

实际训练时间（每个 run 的墙钟耗时，旧模型照录）：

| 设置 | 条件 | seed | 训练分钟 | 复用 |
|---|---|---:|---:|---|
| small | trajectory | 0 | 4.44 | True |
| small | image_lcf | 0 | 37.44 | True |
| small | image | 0 | 35.23 | False |
| small | lcf | 0 | 5.58 | False |
| full | trajectory | 0 | 14.19 | False |
| full | lcf | 0 | 19.26 | False |
| full | image_lcf | 0 | 381.54 | True |
| small | trajectory | 1 | 4.21 | True |
| small | image_lcf | 1 | 37.22 | True |
| small | image | 1 | 37.21 | False |
| small | lcf | 1 | 5.63 | False |
| full | trajectory | 1 | 14.12 | False |
| full | lcf | 1 | 19.62 | False |
| small | trajectory | 2 | 4.27 | True |
| small | image_lcf | 2 | 36.96 | True |
| small | image | 2 | 36.69 | False |
| small | lcf | 2 | 5.61 | False |
| full | trajectory | 2 | 14.34 | False |
| full | lcf | 2 | 19.42 | False |

第 2 部分估算仅用于排期。9 档 × 3 seed，使用实际基准训练耗时；各档缩放借用第 1 步的推论耗时比例，假定 20–60% 基准耗时来自数据和其他不能同比缩短的工作。上界再留 12% 余量。训练反向、图像解码、预训练微调和新档位均未实测，授权后需要先做对应冒烟和单轮复核。

| Part 2 设定 | 27 次训练估计（小时） |
|---|---:|
| full | 89.4–146.2 |
| small | 10.8–15.9 |

如果完整设定超过两天，按方案缩减时可先保留最关心的少数档位，每档仍保留 3 seed。分档估算见 part2_time_estimate.csv。此处未启动任何第二部分训练。

共享包包含逐窗 ADE/FDE、横穿分数与分组标签，所有每 seed 结果、视频聚类 CI、分场景 ADE/FDE 和 N、每轮验证及训练损失、实现与 checkpoint 哈希。


本目录发布汇总、图表及学习曲线。历史实验说明中的本机产物、原始数据、权重和逐窗口输出不随仓库分发。
