# exp/yokoyama-clstm-speed：画像 ConvLSTM の推論高速化（再学習なし）

`baseline-v1` から作ったブランチ。画像 ConvLSTM（`model/clstm.py`）の推論を、出力を変えずに（または丸め誤差の範囲で）速くする。スイッチは既定 OFF で、`configs/full.yml` など既存の設定では Baseline と同じ動作になる。

## 狙い

SQUID A100 で Baseline の model Latency を分解すると（batch 1、10 warmup + 100 系列の中央値、commit `e0079aa`）、次の部分が大きかった。

| 部位 | 時間 | 対応するスイッチ |
| --- | --- | --- |
| `init_hidden` が forward ごとに CPU でゼロの h・c（計 121.5 MB）を作り、GPU へ転送する | 25.9 ms / forward 78.3 ms | `clstm_hidden_on_device` |
| ConvLSTM のゲートの点ごとの演算（足し算・掛け算・sigmoid・tanh が別々の kernel） | GPU kernel 13.7 ms / ConvLSTM 26.4 ms | `clstm_gates`（`compiled`） |
| ゲートごとに分かれた 8 本の畳み込みと、そのたびの NCHW→NHWC 変換・バイアス加算 | 変換 3.0 ms、バイアス加算 2.0 ms（`compiled` の後） | `clstm_gates`（`merged`） |
| ステップ 0 の h=0 に対する畳み込み | – | `clstm_skip_zero_state` |

## スイッチ

| キー | 値 | 動作 | 出力 |
| --- | --- | --- | --- |
| `clstm_hidden_on_device` | `false`（既定） / `true` | `true` なら、ゼロの h・c と peephole を重みと同じデバイス上に直接作る | 変わらない |
| `clstm_gates` | `original`（既定） | Baseline のゲートの式（常にゼロの peephole 項 `c*Wci`・`c*Wcf`・`cc*Wco` を含む） | – |
| | `no_peephole` | peephole 項を除く。`Wc*` は学習されないゼロのテンソル（パラメータではない）なので、値は変わらない | 変わらない |
| | `compiled` | `no_peephole` のゲート計算を `torch.compile` で融合する。畳み込みは eager のまま | 丸め誤差の範囲 |
| | `merged` | `compiled` に加え、4 ゲート分の x 側の畳み込みと h 側の畳み込みを、学習済みの重みを連結してそれぞれ 1 本にまとめる。x 側のバイアスは融合した kernel の中で足す | 丸め誤差の範囲（畳み込みのアルゴリズムが変わる） |
| `clstm_skip_zero_state` | `false`（既定） / `true` | ステップ 0（h=c=0）では x 側の畳み込みと、入力・セル候補・出力ゲートだけを計算する。`clstm_gates: original` とは組み合わせられない | 変わらない（省く項は厳密に 0） |

- state_dict の形は変えない。既存の checkpoint を `strict=True` のまま読める。`merged` の連結した重みはパラメータでもバッファでもない。
- `merged` の連結した重みは、推論（`torch.no_grad`）ではキャッシュし、元の重みが置き換わる・移動する・その場で更新される（`load_state_dict` など）と作り直す。勾配を計算するときは毎回作り直すので、勾配は元の重みに届く。
- `compiled` と `merged` は最初の forward でコンパイルする（batch 1 と batch 2 以上で 1 回ずつ）。`tools/benchmark.py` の 10 回の warmup に入るので、Latency には含まれない。
- VAE など乱数を使う部分は eager のままで、乱数列は Baseline と同じ。

## 設定

| ファイル | `clstm_hidden_on_device` | `clstm_gates` | `clstm_skip_zero_state` |
| --- | --- | --- | --- |
| `configs/exp/yokoyama_clstm_ondevice_full.yml` | `true` | `original` | – |
| `configs/exp/yokoyama_clstm_nopeephole_full.yml` | `true` | `no_peephole` | – |
| `configs/exp/yokoyama_clstm_compiled_full.yml` | `true` | `compiled` | – |
| `configs/exp/yokoyama_clstm_merged_full.yml` | `true` | `merged` | `false` |
| `configs/exp/yokoyama_clstm_merged_step0_full.yml` | `true` | `merged` | `true` |

それ以外の値は `configs/full.yml` と同じ（`log_name` だけ違う）。

## 実行

再学習は要らない。D1 の checkpoint で評価し、同じジョブで Baseline と比べる。

```bash
# Latency（設定ごとに 3 回）
.venv/bin/python tools/benchmark.py --config configs/full.yml --output runs/bench_base_r1.csv
.venv/bin/python tools/benchmark.py --config configs/exp/yokoyama_clstm_merged_step0_full.yml --output runs/bench_merged_step0_r1.csv

# 精度（系列ごとの出力を Baseline と比べる。ondevice と nopeephole は一致するはず）
.venv/bin/python tools/evaluate.py --config configs/exp/yokoyama_clstm_merged_step0_full.yml --checkpoint checkpoints/D1-baseline-best.pkl --reference results/reference_d1.csv --samples-output runs/samples_merged_step0.csv --output runs/eval_merged_step0.csv
```

## 結果（SQUID A100、job 1829024、commit `be9a6db`）

| 設定 | model Latency 中央値（3 回） | Baseline 比 | D1 ADE / FDE | 系列ごとに Baseline と一致 |
| --- | --- | --- | --- | --- |
| Baseline（`configs/full.yml`） | 78.04 ms | 1.00 | 12.135198 / 23.877273 | – |
| ondevice | 48.91 ms | 1.60 | 12.135198 / 23.877273 | 616/616 |
| nopeephole | 44.65 ms | 1.75 | 12.135198 / 23.877273 | 616/616 |
| compiled | 38.64 ms | 2.02 | 12.135197 / 23.877272 | 189/616（ADE の差は最大 2.6e-4 px） |

`merged` と `merged_step0` はまだ GPU で測っていない。

## 確認済み

- CPU（torch 2.9.1、ConvLSTM 単体、乱数の重み、入力 batch 1・2 × 16 フレーム × 3×64×48）で、出力 `outputs[-1]`・`h`・`c` を Baseline と比べた。
  - ビット単位で一致: `ondevice`、`no_peephole`、`no_peephole`＋`clstm_skip_zero_state`、`compiled`、`compiled`＋`clstm_skip_zero_state`
  - 丸め誤差（相対 4〜6e-7）: `merged`、`merged`＋`clstm_skip_zero_state`。この 2 つは互いにビット単位で一致した
- `merged` で forward の後に別の重みを `load_state_dict` すると、新しい重みの Baseline と丸め誤差の範囲で一致した（キャッシュが作り直される）。
- `merged`、`merged`＋`clstm_skip_zero_state`、`no_peephole`＋`clstm_skip_zero_state` で、学習モードの backward の勾配が cell0 の 8 本の畳み込みの重みとバイアスに届いた。
