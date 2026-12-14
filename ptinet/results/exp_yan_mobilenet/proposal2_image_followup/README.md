# 提案 2：JAAD 完全設定での画像分岐の追加検証

`000729fbd74ee21ba5d05aa1f91532efb624dfaf` を基にしたローカルコミット `9dd612037bb30f725cc00c87b66ec015425471a5` の最終集計です。JAAD の全 train と validation を使い、FP32、batch 2、22 epoch、学習率 0.001、フローなしで学習しました。validation ADE が最小のチェックポイントを eval モード、FP32、外部 VAE ノイズ seed 0 で評価し、端数バッチも含めています。既存チェックポイントは SHA256 を確認して再利用しました。実際の学習・評価時間は [summary.csv](summary.csv) にあります。

MobileNetV3-Small は ImageNet 事前学習済みの重みから全体を微調整し、GRU と既存の射影層に接続しました。全画面を PIL bicubic で W240×H426 にし、16 観測フレームの最初または最後の 5 枚を使いました。学習では RGB uint8 キャッシュを再利用し、各予測時間で元の読み込みとの画素単位の一致を確認しました。

[paired_bootstrap.csv](paired_bootstrap.csv) の差は候補 − 対照です。負の ADE・FDE は誤差の減少を示します。動画単位の 10,000 回の再標本化を seed 間で共通にし、各 seed と等重み平均を示しました。CI は固定した学習 seed に対する区間です。PR-AUC は average precision、F1 と Accuracy は 0.5 超で陽性にしました。歩行者は観測開始と終了の bbox 中心の距離が 5 px 超で移動とし、自車は観測中の多数フレームの動作ラベルで分類しました。予測時間別の図は各時間の全 validation を使い、改善量は対応差の符号を反転した値です。0.5 秒の予測時間比較は seed 0–2 を使い、B の 8 seed は別に集計しました。1.0 秒と 1.5 秒では ConvLSTM を学習していません。

D の FP16 は重みと入力を半精度にし、VAE 補助損失の集約と軌跡の積分は FP32 で実施しました。共通のチェックポイントと評価窓で同じ FP32 ノイズを使い、FP32 の評価 seed 1 でサンプリングによる差も確認しました。処理全体の計測は、メモリ上のデコード済み RGB と軌跡から、リサイズ、テンソル変換、同期 GPU 転送、forward までを含みます。ImageNet 正規化は forward に含まれます。オンライン設定では新しい 1 フレーム、GRU、キャッシュ更新を計測し、過去 4 フレームの特徴は事前に用意しました。ディスク読み込み、PNG のデコード、検出・追跡は計測範囲外です。各条件で 50 回ウォームアップし、100 回計測しました。D では最初に第 1 組を評価し、A の MobileNet 6 個は学習後に精度を確認しました。

## 評価結果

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

## 対応差と 95% 信頼区間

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

## 処理全体の時間（ms）

```text
               mode  median_total_ms  P90_total_ms
mobile_fp16_5frames           28.393        30.658
 mobile_fp16_online           24.202        24.966
mobile_fp32_5frames           29.508        33.639
 mobile_fp32_online           25.972        27.173
         trajectory           10.319        11.080
```

9 個の MobileNet チェックポイントについて、3 種類の推論条件を確認しました。いずれも NaN、Inf が出た窓は 0 件でした。

このディレクトリでは集計結果と図を公開しています。元データ、学習済み重み、評価窓ごとの出力、実行ログは各自の実行環境で管理してください。
