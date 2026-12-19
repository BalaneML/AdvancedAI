# JAAD の光フローと画像エンコーダの 2×2 比較（第 1 部）

ローカルコミット `3278a2d7cfd218b20e87f84f5dc6c111d8398c69` は `9dd612037bb30f725cc00c87b66ec015425471a5` を基にしています。JAAD の全 train・validation を使い、観測 16 フレーム、予測 15 フレーム（0.5 秒）、学習 2,006 窓、評価 616 窓としました。全 4 条件で LCF を有効にし、batch 2、22 epoch、学習率 0.001 で学習しました。validation ADE が最小のチェックポイントを選び、FP32 と共通の外部 VAE ノイズ（評価 seed 0）で再評価しています。各条件の学習 seed は 0、1、2。7 個のチェックポイントと評価を再利用し、5 個を新たに学習しました。

ConvLSTM は観測期間の最初の 5 フレーム、MobileNetV3-Small＋GRU は最後の 5 フレームを使います。MobileNetV3-Small は ImageNet 事前学習済みの重みから全体を微調整し、出力を既存の予測ヘッドに接続しました。画像は両方とも全画面の W240×H426 です。新規学習には、画素ごとの一致を確認済みの読み込み手順を使いました。フローありの条件では公式 RAFT の 960×540 RGBA キャッシュと元の ResNet-50 分岐を共通に使い、キャッシュの追加計算はありません。D1 は FP16 検証で得た FP32 の評価結果、それ以外の既存条件は画像分岐の補足検証 A の結果を用いました。

対応差は候補 − 対照、交互作用は「MobileNet でのフロー除去の差 − ConvLSTM でのフロー除去の差」です。95% 信頼区間は動画を単位とする 10,000 回のクラスターブートストラップで求め、比較と seed の間で同じ再標本化を使いました。PR-AUC は average precision、F1 と Accuracy は閾値 0.5 です。場面別の結果は [scene_ade.csv](scene_ade.csv) を参照してください。

RX 9070 XT、batch 1、FP32 で 30 回のウォームアップ後、100 サンプルを計測しました。モデルのみの時間は GPU の forward、処理全体の時間はメモリ上のデコード済みフレームと軌跡特徴から始めて、リサイズ、正規化、転送、RAFT、forward を含みます。定常時は新しい 1 組のフローを計算して過去 15 組を再利用し、初回は 16 組を計算します。フローは `t` から次のフレームへの向きで、動画の末尾は従来どおり前フレームを使います。次フレームの到着待ちは表の計算時間に含みません。学習・評価の実測秒数は [summary.csv](summary.csv)、学習曲線の星印は採用したチェックポイントです。

第 2 部の事前見積もりでは、新たに計測した原モデル 2 run の学習時間を長い予測時間での窓数の比で換算し、上限側に 20% の余裕を設けました。以下の見積もりは学習時間のみです。実際の時間と結果は [第 2 部](../jaad_flow_image_horizons/) にあります。

## 学習 seed 別の結果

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

## 3 seed の平均対応差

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

## 推論時間（ms）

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

## 第 2 部の学習時間の事前見積もり

```text
 output  train_windows_reference  val_windows_reference  estimated_three_runs_hours_low  estimated_three_runs_hours_high
     30                     1887                    571                           19.94                            25.71
     45                     1773                    531                           18.69                            24.10
```

このディレクトリでは集計結果と図を公開しています。元データ、学習済み重み、評価窓ごとの出力、実行ログは各自の実行環境で管理してください。
