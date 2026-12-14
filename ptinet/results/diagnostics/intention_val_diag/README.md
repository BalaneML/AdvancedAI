# PTINet の横断意図予測の診断（validation）

2026-11-22 に、元のチェックポイントを validation で評価しました。学習、test の使用、モデルコードやチェックポイントの変更は行っていません。

## 実行方法

```bash
HSA_ENABLE_DXG_DETECTION=1 PYTHONDONTWRITEBYTECODE=1 python LOCAL_EXPERIMENT/PTINet/tools/diag_intention_val.py --batch-size 2 --workers 8
```

各 run を独立したプロセスで実行しました。上限は 1,800 秒で、超えた場合は途中結果を残して停止する構成です。

## 評価条件

- 設定の input/output/stride/skip と機能スイッチを使って元の JAAD データセットを生成し、`dtype=val`、`save=False` としました。画像とフローも validation のものを使っています。
- 設定で指定したチェックポイントを厳密に読み込み、`net.eval()` と `torch.no_grad()` で評価しました。batch 2、workers 8、shuffle=False、drop_last=False、pin_memory は各設定の値です。VAE のサンプリングは元のまま、torch の seed は 0 に固定しました。
- softmax 後の各未来ステップの横断確率の最大値を系列のスコア、`cross_label` をラベルとし、`max_t future_cross[:,:,1]` と照合しました。
- 元の argmax で同点がクラス 0 になるため、閾値判定には厳密な `score > threshold` を使いました。閾値候補は異なるスコアの分割をすべて調べ、scikit-learn の `>=` は `nextafter` で調整しました。F1 が同じなら高い閾値を選んでいます。
- PR-AUC は average precision を用い、ROC-AUC は一方のクラスしかないステップでは欠損として扱いました。分位数は正解ラベルで分けています。

## 結果

| Run | val N | 陽性率 | ROC-AUC | AP | F1@0.5 | best F1 | best threshold | 所要時間（秒） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|jaad_full_lcf_out15|616|0.116883|0.505387|0.141139|0.000000|0.214905|0.067717149853706346|214.3|
|jaad_full_nolcf_out15|616|0.116883|0.537658|0.148071|0.000000|0.226691|0.1126214489340782|209.5|
|jaad_full_lcf_out30|571|0.234676|0.666809|0.374952|0.000000|0.443836|0.11298029124736785|177.5|
|jaad_full_lcf_out45|531|0.361582|0.727215|0.535797|0.000000|0.625532|0.39628863334655756|163.1|

0.5 秒の ROC-AUC は 0.5054／0.5377、最適 F1 は 0.2149／0.2267 で、全件を陽性とした F1 0.2093 に近い値です。1.0／1.5 秒では ROC-AUC 0.6668／0.7272、AP 0.3750／0.5358 で、この validation では各陽性率 0.2347／0.3616 を上回りました。

全 4 run の系列スコアが 0.5 以下で、既定の閾値では全件が陰性でした。out45 ではスコアが 0.5 ちょうどの系列が 35.97% あります。最適な閾値の F1 は同じ validation で選択して求めた値であり、test や汎化性能を表すものではありません。予測時間が異なる条件は窓と陽性率も異なります。

## 最適閾値の Precision / Recall

|Run|最適時 Precision|最適時 Recall|最適閾値での陽性判定率|全件陽性の F1|
|---|---:|---:|---:|---:|
|jaad_full_lcf_out15|0.122772|0.861111|0.819805|0.209302|
|jaad_full_nolcf_out15|0.130526|0.861111|0.771104|0.209302|
|jaad_full_lcf_out30|0.350649|0.604478|0.404553|0.380142|
|jaad_full_lcf_out45|0.528777|0.765625|0.523540|0.531120|

## 正解ラベル別の系列スコア

|Run|正解ラベル|min|25%|median|75%|max|
|---|---|---:|---:|---:|---:|---:|
|jaad_full_lcf_out15|非横断|0.0672114417|0.0677758958|0.0679233894|0.0680926461|0.0799869224|
|jaad_full_lcf_out15|横断|0.0672548264|0.067792993|0.0679141879|0.0680767391|0.0796644017|
|jaad_full_nolcf_out15|非横断|0.0689251572|0.11346161|0.131543115|0.139509711|0.152909383|
|jaad_full_nolcf_out15|横断|0.0789635852|0.117844148|0.13267184|0.140868764|0.153687581|
|jaad_full_lcf_out30|非横断|0.0542436875|0.0549817346|0.0678688288|0.16020906|0.382184833|
|jaad_full_lcf_out30|横断|0.0544101372|0.0613640603|0.145108528|0.221415527|0.407255113|
|jaad_full_lcf_out45|非横断|0.0434110127|0.113167897|0.325248539|0.498336866|0.5|
|jaad_full_lcf_out45|横断|0.0623681545|0.405637905|0.5|0.5|0.5|

## 使用したチェックポイント

- `jaad_full_lcf_out15` チェックポイント `LOCAL_EXPERIMENT/runs/jaad_full_lcf_out15/model_best0.001_512.pkl`、SHA256 `9466147e52e458d232f5a99d33e0cfab2e38fbc192ef086306ce257fa3752c35`。
- `jaad_full_nolcf_out15` チェックポイント `LOCAL_EXPERIMENT/runs/jaad_full_nolcf_out15/model_best0.001_512.pkl`、SHA256 `f4bcfcb745e80e1321d4ab0fbd84d144b6b492d2451dd8264d891a6875b46fa3`。
- `jaad_full_lcf_out30` チェックポイント `LOCAL_EXPERIMENT/runs/jaad_full_lcf_out30/model_best0.001_512.pkl`、SHA256 `c53b3921d7162abf50233e700f9a5922edcb07edaa964c1bc47f15ef0d5166e5`。
- `jaad_full_lcf_out45` チェックポイント `LOCAL_EXPERIMENT/runs/jaad_full_lcf_out45/model_best0.001_512.pkl`、SHA256 `39d45ef25a03b18ea454b52245a3e2b88105690eb8e9dbe06dec5e1ebf8fd6f1`。

## 正解ラベル別のヒストグラム

### jaad_full_lcf_out15

![jaad_full_lcf_out15 score histogram](jaad_full_lcf_out15_hist.png)

[各ステップの ROC-AUC/AP](jaad_full_lcf_out15_step_metrics.csv) · [全閾値](jaad_full_lcf_out15_thresholds.csv)



### jaad_full_nolcf_out15

![jaad_full_nolcf_out15 score histogram](jaad_full_nolcf_out15_hist.png)

[各ステップの ROC-AUC/AP](jaad_full_nolcf_out15_step_metrics.csv) · [全閾値](jaad_full_nolcf_out15_thresholds.csv)



### jaad_full_lcf_out30

![jaad_full_lcf_out30 score histogram](jaad_full_lcf_out30_hist.png)

[各ステップの ROC-AUC/AP](jaad_full_lcf_out30_step_metrics.csv) · [全閾値](jaad_full_lcf_out30_thresholds.csv)



### jaad_full_lcf_out45

![jaad_full_lcf_out45 score histogram](jaad_full_lcf_out45_hist.png)

[各ステップの ROC-AUC/AP](jaad_full_lcf_out45_step_metrics.csv) · [全閾値](jaad_full_lcf_out45_thresholds.csv)

[summary.csv](summary.csv) に系列指標、分位数、各ステップの AUC/AP、チェックポイント情報があります。各条件の詳細 CSV にはステップ別のサンプル数、陽性数、ROC-AUC、AP、閾値の全候補があります。推論時の元の確率・ラベル・判定（丸め前の値）と実験時のファイル検証記録はローカルに保存しています。元の学習時の validation とこの診断の eval モードは異なるため、過去の学習ログとは数値が異なる場合があります。
