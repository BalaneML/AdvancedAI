# D1 とフローなしの epoch 別 validation 曲線

実行コマンドは `python LOCAL_EXPERIMENT/reports/flow_study/step4_jaad_noflow/epoch_curves/analyze.py` です。CPU で既存の測定記録を読み取りました。学習、重みの読み込み、推論、test の使用は行っていません。

## データと比較条件

- 両条件の丸め前の 22 epoch の記録を `data_final0.001_512.csv` から読み込み、stdout に出力された数値と照合しました。最大差は 0.00005001 以下です。[source_audit.json](source_audit.json) に出典とハッシュ、[epoch_metrics.csv](epoch_metrics.csv) に各 epoch の ADE・FDE、採用 epoch と差があります。`epoch` は 0 始まり、`epoch_number` は 1 始まりです。
- 両条件とも validation 前に `net.eval()`、`torch.no_grad()` で評価してから `net.train()` に戻しています。D1 の学習コードは Baseline のスナップショットと SHA256 で照合しました。元の D1 の学習は Git 管理前です。フローなしの学習版は起動記録に保存しています。
- D1 は `torch.manual_seed(0)`、フローなしは `args.seed=0`。両者とも JAAD 全 train・validation、batch 2、workers 8、22 epoch、input16/output15/stride16、PIL W240×H426 です。フローの有無を変更し、縮小オプションは既定のままです。従来入力での batch 変数修正の出力一致を確認済みです。
- モジュールを除くと乱数の消費順が変わります。この比較は独立して学習した 1 seed 同士で、VAE は eval 中も確率的に動作します。各 epoch の値はその時点の学習後の乱数状態での評価です。

## ADE の分布

フローなしの ADE が D1 以下だったのは **15/22 epoch** で、1 始まりの 4、5、6、7、9、11、12、13、14、15、16、17、19、20、21 です。

|モデル|採用 epoch（1 始まり）|best val ADE|最後の 5 epoch の平均 ADE|22 epoch の ADE 標本 SD|ADE の最大値|隣接 epoch 間の絶対差の最大値|
|---|---:|---:|---:|---:|---:|---:|
|D1|22|12.161542|13.225795|8.791292|42.956003|29.216788|
|noflow|19|11.583792|24.269598|11.279341|65.927177|54.343385|

標本標準偏差は ddof=1 です。最後の 5 epoch は第 18–22 epoch を指し、平均差（フローなし − D1）は +11.0438 でした。フローなしの方が最小値は小さい一方、終盤の平均、全体の SD、最大値はいずれも大きく、第 18 epoch に 65.9272 のピークがありました。各 epoch の変動の情報は [summary.csv](summary.csv) にあります。

採用済みチェックポイントを示すため、ADE が初めて厳密に最小になった epoch を ADE と FDE の両図でマークしています。この学習時の評価と、後に固定 seed でチェックポイントを評価した 12.1355／11.6186 は乱数状態が異なります。各 epoch は相互に依存しており、この 2 本の単一 seed の曲線から、偶然よいチェックポイントが選ばれた可能性を排除することはできません。

![検証 ADE](val_ade_curves.png)

![検証 FDE](val_fde_curves.png)
