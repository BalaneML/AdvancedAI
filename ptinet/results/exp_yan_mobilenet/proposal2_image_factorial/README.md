# 提案 2：画像と LCF の寄与（第 1 部）

縮小設定で画像入力の寄与を確認できるかを調べ、完全設定の独立した学習とも比較しました。後続の軽量化比較で使う設定を決めるための実験です。

FP16 精度検証の `8f34b5ef68ff179889d9c6070a22eafc216dea64` を基に、ローカルコミット `0f3340ca1bfd89770381e3c0142a7ca7b471f75b` で実行しました。既定で無効の `part1_image_factorial` は、この対照実験を JAAD、0.5 秒、フローなし、validation のみ、再開可能な条件に制限するためのスイッチです。モデル本体の構成は共通です。

縮小設定は固定した 61 学習動画、W120×H213、学習 353 窓。完全設定は全学習動画、W240×H426、学習 2,006 窓です。検証は共通の 616 窓です。input16/output15/stride16、batch 2、22 epoch、学習率 0.001、workers 8 とし、RGB と LCF の有無を比較しました。光フローはすべて無効です。validation ADE 最小のチェックポイントを選び、同じ窓順、FP32、外部 VAE の FP32 ノイズ seed 0 で全条件を評価し直しました。共通して有効な VAE では同じノイズを使っています。

完全設定の画像＋LCF の seed 0 は Step 4（実測 6.36 時間）を再利用しました。残り 2 seed の見積もりが 12.72 時間で上限 12 時間を超えたため、学習は行いませんでした。完全設定で画像の寄与を比較できるのは LCF ありの seed 0 のみで、画像のみの条件はありません。縮小設定では全 4 条件を 3 seed で比較しました。

ADE・FDE は画素単位です。窓内最大の横断確率を使い、陽性閾値は 0.5 超、PR-AUC は average precision です。対応差は候補 − 対照で、負の ADE・FDE は誤差の減少を示します。同じ窓で動画を 10,000 回再標本化し、3 seed 集計は各回の差を等重みで平均しました。区間は検証動画のばらつきを反映しています。

| 設定 | 条件 | Seed 数 | ADE 平均 ± SD | FDE 平均 ± SD |
|---|---|---:|---:|---:|
| full | image_lcf | 1 | 11.6130 | 22.9458 |
| full | lcf | 3 | 11.3560 ± 0.2001 | 21.9839 ± 0.4199 |
| full | trajectory | 3 | 11.2255 ± 0.1809 | 21.9481 ± 0.2721 |
| small | image | 3 | 12.9708 ± 0.2014 | 25.5496 ± 0.2896 |
| small | image_lcf | 3 | 13.8388 ± 0.2557 | 27.0096 ± 0.7262 |
| small | lcf | 3 | 13.4914 ± 0.2518 | 26.3749 ± 0.6771 |
| small | trajectory | 3 | 12.9136 ± 0.2667 | 25.6279 ± 0.7456 |

| 設定 | 比較 | Seed | ADE 差 [95% CI] | FDE 差 [95% CI] |
|---|---|---|---:|---:|
| full | image_when_lcf_on | 0 | +0.3470 [-0.1191, +0.9127] | +0.9566 [-0.0685, +2.2324] |
| full | lcf_when_image_off | mean_3_seeds | +0.1305 [-0.2377, +0.5036] | +0.0358 [-0.9205, +0.9260] |
| full | image_lcf_joint_vs_trajectory | 0 | +0.5188 [-0.0049, +1.1580] | +1.2755 [+0.0154, +2.7766] |
| small | image_when_lcf_off | mean_3_seeds | +0.0572 [-0.2553, +0.4228] | -0.0783 [-0.7669, +0.7002] |
| small | image_when_lcf_on | mean_3_seeds | +0.3474 [-0.0401, +0.7837] | +0.6347 [-0.2156, +1.5653] |
| small | lcf_when_image_off | mean_3_seeds | +0.5778 [+0.1108, +1.0273] | +0.7470 [-0.3143, +1.7679] |
| small | lcf_when_image_on | mean_3_seeds | +0.8680 [+0.3188, +1.4484] | +1.4600 [+0.2283, +2.7317] |
| small | image_lcf_joint_vs_trajectory | mean_3_seeds | +0.9252 [+0.2872, +1.6199] | +1.3817 [-0.0492, +2.8827] |

学習曲線の実線は epoch ごとの validation ADE、破線は TensorBoard の総学習損失、星印は選んだチェックポイントです。LCF の有無で損失の構成が変わるため、学習損失は同じ run 内で比較します。学習損失の低下と検証 ADE の上昇は終盤の精度低下を示しますが、VAE の乱数や最適化のばらつきも影響します。表には縮小設定の最良 epoch から第 22 epoch までの変化を示します。

| 縮小条件 | Seed | 最良 epoch | 第 22 epoch − 最良 epoch ADE (px) | 同期間の総学習損失の変化 |
|---|---:|---:|---:|---:|
| image_lcf | 0 | 13 | +2.8795 | -18025.5000 |
| image | 0 | 8 | +3.6159 | -65273.1523 |
| image_lcf | 1 | 13 | +2.6123 | -12995.2773 |
| image | 1 | 10 | +7.0399 | -37849.6172 |
| image_lcf | 2 | 12 | +2.7126 | -25361.5605 |
| image | 2 | 16 | +0.7165 | -10863.6367 |

![縮小設定の学習曲線](small_learning_curves.png)

![完全設定の学習曲線](full_learning_curves.png)

各 run の学習時間です。既存モデルは当時の実測値を記載しました。

| 設定 | 条件 | seed | 学習時間（分） | 再利用 |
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

第 2 部の事前見積もりは 9 条件 × 3 seed です。基準の学習実測時間を、ステップ 1の推論時間の比で換算しました。データ読み込みなど比率どおりには短縮できない処理を基準時間の 20–60% と仮定し、上限に 12% の余裕を持たせました。新条件での逆伝播、デコードや微調整の時間は未計測です。

| Part 2 設定 | 27 run の推定学習時間（時間） |
|---|---:|
| full | 89.4–146.2 |
| small | 10.8–15.9 |

この時点では第 2 部の学習を開始していません。条件別の見積もりは [part2_time_estimate.csv](part2_time_estimate.csv) を参照してください。

seed 別の結果、対応差の CI、場面別 ADE・FDE と窓数、epoch ごとの検証結果と学習損失は、それぞれ [summary.csv](summary.csv)、[paired_bootstrap.csv](paired_bootstrap.csv)、[scene_ade.csv](scene_ade.csv)、[epoch_curves.csv](epoch_curves.csv) にあります。

このディレクトリでは集計結果と図を公開しています。元データ、学習済み重み、評価窓ごとの出力、実行ログは各自の実行環境で管理してください。
