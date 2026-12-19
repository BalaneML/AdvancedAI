# PTINet の軽量化 — JAAD 実験と再現手順

オプティカルフローを除き、画像の ConvLSTM を ImageNet 事前学習済みの MobileNetV3-Small＋GRU に置き換えました。0.5 秒モデルの一連の処理時間は RX 9070 XT で **457 → 34 ms**、モデルのみの推論時間は **212 → 18.4 ms** です。モデルのみの測定ではフローを事前計算済みとし、処理全体の測定にはフロー計算を含めます。

JAAD の test では、0.5 秒の ADE・FDE と 1.0 秒の ADE が改善し、動画単位の 95% CI は 0 をまたぎませんでした。1.0 秒の FDE、1.5 秒の ADE・FDE には明確な差がありませんでした。

## 学習と評価

引き継ぎは `main` から始めてください。実験コードと集計の初回公開版は `exp-yan-mobilenet-v1` タグで固定できます。

Python 3.12、PyTorch 2.9.1。AMD 測定環境は ROCm 7.2.1 です。異なる GPU の時間は同一条件の速度比較に混ぜないでください。Python 環境は [環境構築手順](README.md#5-環境構築) を参照してください。JAAD は提供元の条件に従って各自で取得します。データと学習済み重みは配布対象外です。既存の重みが手元にあれば評価から実行できます。

```bash
git clone --branch main https://github.com/BalaneML/AdvancedAI.git
cd AdvancedAI/ptinet
bash scripts/setup_env.sh rocm-wsl
export HSA_ENABLE_DXG_DETECTION=1
.venv/bin/python scripts/data/prepare_jaad.py --phase all --workers 8
```

NVIDIA 環境では環境構築の引数を `cuda` にしてください。元モデルの評価には公式 RAFT-things の FP32・20 iter・960×540 RGBA キャッシュが必要です。

| 条件 | 光フロー | 画像エンコーダ | LCF |
|---|---|---|---|
| `flow_conv` | 有効 | ConvLSTM、最も古い 5 フレーム | 有効 |
| `noflow_mobile` | 無効 | MobileNetV3-Small＋GRU、最新 5 フレーム | 有効 |

設定ファイルの名前で条件・出力長（15／30／45）・学習 seed（0／1／2）を選びます。以下は最終案・0.5 秒・seed 0 の例です。

```bash
config=configs/exp/mobilenet/noflow_mobile_out15_s0.json
.venv/bin/python tools/train.py --config "$config"
checkpoint=runs/repro_noflow_mobile_out15_s0/model_best0.001_512.pkl
.venv/bin/python tools/evaluate.py --config "$config" --checkpoint "$checkpoint" --noise paired
```

学習は validation ADE 最小のチェックポイントを保存します。`resume_epochs: true` の設定では、epoch完了後に中断した場合、同じ学習コマンドで再開できます。開発と条件選択には validation を使います。報告済みの test は設定やチェックポイントの再選択に使いません。test を再現する場合も全設定とチェックポイントを固定してから評価します。test を準備する際は上記データ準備コマンドに `--include-test`、評価コマンドに `--split test` を付けます。`--noise paired` の評価は FP32、外部 VAE ノイズ seed 0、batch 2、端数バッチを保持します。公開コマンドは再現用で、元のローカル実験のオーケストレーションと実測結果は別途保存しています。

## 軌跡の精度

すべて 3 学習 seed の平均、単位は px。差分は最終案 − 元モデル。負の値が改善です。

| データ | 予測 | N | ADE 元 → 最終 | ADE 差 [95% CI] | FDE 元 → 最終 | FDE 差 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| validation | 0.5 s | 616 | 11.82 → 11.49 | -0.33 [-0.71, +0.09] | 23.21 → 22.27 | -0.94 [-1.77, -0.07] |
| test | 0.5 s | 416 | 11.81 → 11.20 | -0.61 [-1.36, -0.09] | 22.51 → 20.83 | -1.68 [-3.34, -0.55] |
| validation | 1.0 s | 571 | 25.11 → 23.79 | -1.31 [-2.38, -0.37] | 57.21 → 53.69 | -3.52 [-6.37, -0.84] |
| test | 1.0 s | 373 | 23.79 → 21.88 | -1.90 [-3.32, -0.41] | 49.52 → 46.20 | -3.32 [-6.61, +0.10] |
| validation | 1.5 s | 531 | 42.04 → 41.09 | -0.95 [-2.34, +0.31] | 103.90 → 100.00 | -3.90 [-7.50, -0.81] |
| test | 1.5 s | 337 | 36.16 → 35.89 | -0.28 [-2.20, +1.49] | 81.65 → 80.38 | -1.27 [-5.54, +3.01] |

出典は [validation 集計](results/exp_yan_mobilenet/jaad_flow_image_horizons/horizon_comparison.csv)、[validation／test 集計](results/exp_yan_mobilenet/jaad_final_test/validation_test_by_model.csv)、[test の対応差](results/exp_yan_mobilenet/jaad_final_test/test_paired_bootstrap.csv) です。

## 統一条件の速度測定

RX 9070 XT、batch 1、100 サンプル。単位は ms。モデル部分は前処理と RAFT を除き、フローありの ResNet 分岐を含みます。「全体」はメモリ上の原画像から始まる定常処理時間です。

| モデル | モデル中央値 | モデル P90 | 全体中央値 | 全体 P90 |
|---|---:|---:|---:|---:|
| `flow_conv` | 212.44 | 226.02 | 456.70 | 475.57 |
| `flow_mobile` | 64.07 | 65.76 | 290.74 | 311.94 |
| `noflow_conv` | 171.55 | 185.15 | 187.11 | 202.85 |
| `noflow_mobile` | 18.41 | 19.83 | 34.03 | 37.43 |

[統一計測の CSV（初回処理を含む）](results/exp_yan_mobilenet/jaad_flow_image_2x2/latency_summary.csv)

30 fps の時間予算は 33.3 ms/フレームです。最終案はモデルのみで中央値 18.41 ms、前処理込みで 34.03 ms（P90 37.43 ms）でした。計測はデコード済みのフレームから始め、リサイズ、正規化、GPU 転送を含みます。フローありの定常計測では過去 15 組のフローを保持し、新しい 1 組を RAFT で計算します。動画のデコード、歩行者検出・追跡、車載機での処理時間は計測範囲外です。

## 0.5 秒の 2×2 比較から分かったこと

JAAD validation、616 窓、LCF あり、学習 seed 0–2。ADE/FDE は平均 ± SD、単位は px。

| 条件 | ADE | FDE |
|---|---:|---:|
| フローあり＋ConvLSTM | 11.82 ± 0.34 | 23.21 ± 0.70 |
| フローなし＋ConvLSTM | 11.74 ± 0.43 | 23.15 ± 0.87 |
| フローあり＋MobileNet | 11.70 ± 0.23 | 22.96 ± 0.56 |
| フローなし＋MobileNet | 11.49 ± 0.30 | 22.27 ± 0.56 |

フロー除去の ADE・FDE 差は両エンコーダで 95% CI が 0 をまたぎました。フローがない状態で MobileNet に置き換えると、FDE は −0.89 px［−1.64, −0.21］でした。4 条件の平均・SD と対応差は [集計 CSV](results/exp_yan_mobilenet/jaad_flow_image_2x2/mean_sd.csv) と [95% CI の CSV](results/exp_yan_mobilenet/jaad_flow_image_2x2/paired_bootstrap.csv) を参照してください。

## 次の実験を検討する場合

0.5 秒の validation で、正解ラベルを用いて停止時だけフローありの MobileNet の出力を選ぶと ADE は 11.53 px、常にフローを使わない場合は 11.49 px でした。停止は 7 動画・45 窓です。比較した切替条件では MobileNet の ADE は改善しませんでした。

場面別の 95% CI、切替の計算、車載時の制約、車速入力と bbox 内フローの検証案は [状況判定と後続実験](results/exp_yan_mobilenet/realtime_scene_followup/README.md) にまとめています。

## 比較条件と注意点

- JAAD のみ使用。公開コードに合わせた batch 2、22 epoch、学習率 0.001 で、論文記載の設定とは異なります。
- CI は各 split の動画を再標本化する対応付きクラスターブートストラップです。3 つの学習 seed は固定し、学習 seed 間のばらつきは CI に含みません。平均と SD は各集計 CSV にあります。
- 横断意図の F1 は大半の条件で 0。例外として 1.5 秒の元モデルは test の 3 seed 平均が 0.113、最終案は 0 です。
- `exp/yan-noflow` の 11 月 27 日版の ADE 12.14 → 11.62 は、学習 1 seed で評価時の VAE ノイズを共通化していない旧値です。比較には今回の表を使ってください。

## 実験ファイル

ローカル実験のコード ID と公開コミットの対応は [commit_map.csv](results/exp_yan_mobilenet/commit_map.csv) を参照してください。

| フォルダー | 内容 | ローカル実験コミット |
|---|---|---|
| [step10_rawflow](results/exp_yan_mobilenet/step10_rawflow/) | フローの生 u,v | `134e2e5` |
| [step11_searaft](results/exp_yan_mobilenet/step11_searaft/) | RAFT／SEA-RAFT と解像度 | `54b5fe3` |
| [step12_horizons](results/exp_yan_mobilenet/step12_horizons/) | 縮小設定で予測時間を変更 | `00a91a5` |
| [proposal2_step1_timing](results/exp_yan_mobilenet/proposal2_step1_timing/) | 軽量化の速度測定 | `70bbe6c3` |
| [proposal2_fp16_accuracy](results/exp_yan_mobilenet/proposal2_fp16_accuracy/) | FP16 の精度検証 | `8f34b5ef` |
| [proposal2_image_factorial](results/exp_yan_mobilenet/proposal2_image_factorial/) | 画像と LCF の寄与 | `0f3340ca` |
| [proposal2_image_use](results/exp_yan_mobilenet/proposal2_image_use/) | 画像入力とエンコーダの比較 | `000729fb` |
| [proposal2_image_followup](results/exp_yan_mobilenet/proposal2_image_followup/) | 追加 seed／LCF／長期予測 | `9dd61203` |
| [jaad_flow_image_2x2](results/exp_yan_mobilenet/jaad_flow_image_2x2/) | 0.5 秒の 2×2 比較と統一計測 | `3278a2d7` |
| [jaad_flow_image_horizons](results/exp_yan_mobilenet/jaad_flow_image_horizons/) | 1.0／1.5 秒の比較 | `482a7705` |
| [jaad_final_test](results/exp_yan_mobilenet/jaad_final_test/) | 18 チェックポイントの最終 test 評価 | `d0066a98` |
| [realtime_scene_followup](results/exp_yan_mobilenet/realtime_scene_followup/) | 0.5 秒 validation の場面別再集計・切替試算・後続実験案 | 元データは `3278a2d7` |


## 引き継ぎ

- 最終数値と図の基準はこの README が参照する CSV です。12 月 7 日の途中経過 PDF の 2×2 比較は[当日の中間集計](results/exp_yan_mobilenet/jaad_flow_image_2x2/dec07_meeting/) に基づきます。確定値は [0.5 秒の 2×2 集計](results/exp_yan_mobilenet/jaad_flow_image_2x2/) と [最終 test 集計](results/exp_yan_mobilenet/jaad_final_test/) を参照してください。
- 元の実験スクリプトには当時の入力・出力配置、固定コミット、前段の実行結果を前提にしたものがあります。新しい環境で最終案と元モデルを学習・評価する場合は上の再現コマンドを使ってください。
- 入力車速の追加と歩行者 bbox 内に限ったフローは今回の比較に含まれません。次の実験と担当はグループで決めます。
