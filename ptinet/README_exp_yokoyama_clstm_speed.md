# exp/yokoyama-clstm-speed：画像 ConvLSTM の推論高速化（再学習なし）

`baseline-v1` から作ったブランチ。画像 ConvLSTM（`model/clstm.py`）の推論を、出力を変えずに（または丸め誤差の範囲で）速くする。スイッチは既定 OFF で、`configs/full.yml` など既存の設定では Baseline と同じ動作になる。

## 狙い

SQUID A100 で Baseline の model Latency を分解すると（batch 1、10 warmup + 100 系列の中央値、commit `e0079aa`）、次の 2 か所が大きかった。

| 部位 | 時間 | 対応するスイッチ |
| --- | --- | --- |
| `init_hidden` が forward ごとに CPU でゼロの h・c（計 121.5 MB）を作り、GPU へ転送する | 25.9 ms / forward 78.3 ms | `clstm_hidden_on_device` |
| ConvLSTM のゲートの点ごとの演算（足し算・掛け算・sigmoid・tanh が別々の kernel） | GPU kernel 13.7 ms / ConvLSTM 26.4 ms | `clstm_gates` |

## スイッチ

| キー | 値 | 動作 | 出力 |
| --- | --- | --- | --- |
| `clstm_hidden_on_device` | `false`（既定） / `true` | `true` なら、ゼロの h・c と peephole を重みと同じデバイス上に直接作る | 変わらない |
| `clstm_gates` | `original`（既定） | Baseline のゲートの式（常にゼロの peephole 項 `c*Wci`・`c*Wcf`・`cc*Wco` を含む） | – |
| | `no_peephole` | peephole 項を除く。`Wc*` は学習されないゼロのテンソル（パラメータではない）なので、値は変わらない | 変わらない |
| | `compiled` | `no_peephole` のゲート計算を `torch.compile` で融合する。畳み込みは eager のまま | 丸め誤差の範囲（見込み） |

- state_dict の形は変えない。既存の checkpoint を `strict=True` のまま読める。
- `compiled` は最初の forward でコンパイルする（batch 1 と batch 2 以上で 1 回ずつ）。`tools/benchmark.py` の 10 回の warmup に入るので、Latency には含まれない。
- VAE など乱数を使う部分は eager のままで、乱数列は Baseline と同じ。

## 設定

| ファイル | `clstm_hidden_on_device` | `clstm_gates` |
| --- | --- | --- |
| `configs/exp/yokoyama_clstm_ondevice_full.yml` | `true` | `original` |
| `configs/exp/yokoyama_clstm_nopeephole_full.yml` | `true` | `no_peephole` |
| `configs/exp/yokoyama_clstm_compiled_full.yml` | `true` | `compiled` |

それ以外の値は `configs/full.yml` と同じ（`log_name` だけ違う）。

## 実行

再学習は要らない。D1 の checkpoint で評価し、同じジョブで Baseline と比べる。

```bash
# Latency（設定ごとに 3 回）
.venv/bin/python tools/benchmark.py --config configs/full.yml --output runs/bench_base_r1.csv
.venv/bin/python tools/benchmark.py --config configs/exp/yokoyama_clstm_compiled_full.yml --output runs/bench_compiled_r1.csv

# 精度（系列ごとの出力を Baseline と比べる。ondevice と nopeephole は一致するはず）
.venv/bin/python tools/evaluate.py --config configs/exp/yokoyama_clstm_compiled_full.yml --checkpoint checkpoints/D1-baseline-best.pkl --reference results/reference_d1.csv --samples-output runs/samples_compiled.csv --output runs/eval_compiled.csv
```

## 確認済み

- CPU（torch 2.9.1、ConvLSTM 単体、乱数の重み、入力 batch 1・2 × 16 フレーム × 3×64×48）で、4 つの組み合わせ（`clstm_hidden_on_device` と `clstm_gates` が `true`・`original`、`false`・`no_peephole`、`true`・`no_peephole`、`true`・`compiled`）の出力 `outputs[-1]`・`h`・`c` が Baseline とビット単位で一致した。
- GPU での速さ、GPU での `compiled` の丸め誤差、D1 の ADE・FDE はまだ測っていない。
