# 横断出力に対する ReLU の影響（validation）

2026-11-22 に、既存の 4 チェックポイントを validation で推論し、横断ヘッドの ReLU の前後を調べました。学習、test の参照、コードやチェックポイントの変更は行っていません。

## 実行条件

```bash
HSA_ENABLE_DXG_DETECTION=1 PYTHONDONTWRITEBYTECODE=1 python LOCAL_EXPERIMENT/PTINet/tools/diag_relu_val.py
```

batch 2、workers 8、shuffle=False、drop_last=False、eval/no_grad、seed 0。各 run の上限は 30 分です。Linear の出力を hook で保存し、呼び出し順に [B,T,2] に並べて形状を確認しました。`softmax(ReLU(z))` を再計算し、モデルの確率出力と照合しています。

## 結果

|Run|z1≤0|z0≤0|両方≤0|p=0.5|p=0.5 の場合に両方≤0|元の margin AUC / AP|今回の確率 AUC / AP|前回の確率 AUC / AP|所要時間(s)|
|---|---:|---:|---:|---:|---:|---|---|---|---:|
|jaad_full_lcf_out15|100.00%|0.00%|0.00%|0.00%|該当なし（p=0.5 なし）|0.505387 / 0.141026|0.505387 / 0.141139|0.505387 / 0.141139|190.2|
|jaad_full_nolcf_out15|100.00%|0.00%|0.00%|0.00%|該当なし（p=0.5 なし）|0.538424 / 0.148623|0.537658 / 0.148071|0.537658 / 0.148071|187.8|
|jaad_full_lcf_out30|100.00%|0.00%|0.00%|0.00%|該当なし（p=0.5 なし）|0.667133 / 0.377986|0.666809 / 0.374952|0.666809 / 0.374952|177.8|
|jaad_full_lcf_out45|100.00%|5.29%|5.29%|5.29%|100.00%|0.743962 / 0.591003|0.727215 / 0.535797|0.727215 / 0.535797|167.6|

割合はサンプル数 × 予測ステップ数を分母としています。「p=0.5 の場合に両方が非正」の分母は p=0.5 のサンプルとステップのみです。系列の評価は AUC/AP ともに、元のスコアを `max_t(z1−z0)`、最終スコアを `max_t p1`、ラベルを `cross_label` としました。AP の単純基準は系列の陽性率です。[summary.csv](summary.csv)

## パラメータと z1 の分布

|Run|weight[0] L2|weight[1] L2|bias0|bias1|
|---|---:|---:|---:|---:|
|jaad_full_lcf_out15|1.10758748|0.410706733|0.077218391|-0.0255292039|
|jaad_full_nolcf_out15|0.828050484|0.306063594|0.116466589|0.0103470869|
|jaad_full_lcf_out30|1.03614299|0.713037592|0.0971256718|-0.0471325815|
|jaad_full_lcf_out45|1.20177985|0.597373963|0.134573191|-0.0527414866|

|Run|ステップの正解ラベル|min|25%|median|75%|max|
|---|---|---:|---:|---:|---:|---:|
|jaad_full_lcf_out15|非横断|-1.74834895|-0.949667633|-0.852859735|-0.800821066|-0.758355141|
|jaad_full_lcf_out15|横断|-1.57196176|-0.853585064|-0.806491852|-0.796111554|-0.759193599|
|jaad_full_nolcf_out15|非横断|-0.318053216|-0.240144178|-0.184119612|-0.166925117|-0.15824683|
|jaad_full_nolcf_out15|横断|-0.296680599|-0.185849212|-0.169942349|-0.163415886|-0.157949269|
|jaad_full_lcf_out30|非横断|-0.809352875|-0.630480111|-0.622048259|-0.594902158|-0.14325884|
|jaad_full_lcf_out30|横断|-0.72456634|-0.622450978|-0.61852628|-0.581021905|-0.319162041|
|jaad_full_lcf_out45|非横断|-1.43438661|-0.290282778|-0.269648463|-0.223620031|-0.115703821|
|jaad_full_lcf_out45|横断|-1.29775321|-0.281750157|-0.265633702|-0.226569645|-0.120741472|

## 当時のコードの抜粋

```python
88:         self.fc_crossing = nn.Sequential(nn.Linear(in_features=args.hidden_size, out_features=2), nn.ReLU())
89:         self.fc_attrib = nn.Sequential(nn.Linear(in_features=args.hidden_size, out_features=3), nn.ReLU())
90:
91:         self.hardtanh = nn.Hardtanh(min_val=-1*args.hardtanh_limit, max_val=args.hardtanh_limit)
92:         self.softmax = nn.Softmax(dim=1)
```

```python
250:         for i in range(self.args.output//self.args.skip):
251:             hdc, zdc         = self.crossing_decoder(in_cr, (hdc, zdc))
252:             crossing_output  = self.fc_crossing(hdc)
253:             in_cr            = self.pos_embedding(hdc).detach()
254:             crossing_output  = self.softmax(crossing_output)
255:             crossing_outputs = torch.cat((crossing_outputs, crossing_output.unsqueeze(1)), dim = 1)
256:
257:         outputs.append(crossing_outputs)
258:
259:         if average:
260:             crossing_labels = torch.argmax(crossing_outputs, dim=2)
261:             intention = torch.max(crossing_labels,dim=1)[0]
262:             outputs.append(intention)
```

```python
154:     bce = nn.BCELoss()
```

```python
204:             crossing_loss = 0
205:             for i in range(future_cross.shape[1]):
206:                 crossing_loss += bce(crossing_preds[:,i], future_cross[:,i])
207:
208:             crossing_loss /= future_cross.shape[1]
209:
210:             loss = speed_loss + crossing_loss + mloss
211:             loss.backward()
```

```python
404:         for b in loader:
405:             t = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in b.items()}
406:             _, speed_preds, crossing_preds, intentions = net(speed=t['speed'], pos=t['pos'], ped_attribute=t['ped_attribute'],
407:                 ped_behavior=t['ped_behavior'], scene_attribute=t['scene_attribute'], images=t['image'], optical=t['optical'], average=True)
408:             preds_p = utils.speed2pos(speed_preds, t['pos'])
409:             bs = t['pos'].shape[0]
410:             ade += float(utils.ADE(preds_p, t['future_pos'])) * bs
411:             fde += float(utils.FDE(preds_p, t['future_pos'])) * bs
412:             aiou += float(utils.AIOU(preds_p, t['future_pos'])) * bs
413:             fiou += float(utils.FIOU(preds_p, t['future_pos'])) * bs
414:             n += bs
415:             state_targets.extend(t['future_cross'][:, :, 1].reshape(-1).cpu().numpy())
416:             state_preds.extend(np.argmax(crossing_preds.reshape(-1, 2).cpu().numpy(), axis=1))
417:             intent_preds.extend(intentions.reshape(-1).cpu().numpy())
418:             intent_targets.extend(t['cross_label'].reshape(-1).cpu().numpy())
```

## 実装と解釈

- 学習時の横断損失は softmax 後の 2 クラス確率と `future_cross` の one-hot を `nn.BCELoss` に入力し、予測ステップで平均したものです。総損失は `speed_loss + crossing_loss + mloss` です。
- 評価時の `intentions` は各ステップで `argmax` を取り、ステップ方向で `max` を取ります。同点ではクラス 0 になり、横断確率が 0.5 超という判定と一致することを確認しました。`fc_attrib` も Linear と ReLU の構成です。
- この 4 チェックポイントでは全サンプル・全未来ステップで z1≤0 のため、ReLU が横断側の値を 0 にしました。もう一方は ReLU 後に非負なので横断確率は最大 0.5 となり、すべて陰性になります。
- out45 で p=0.5 となったステップは 5.2856%（1263/23895）で、そのすべてで両 logit が非正でした。過去に報告した 35.97% は系列レベルの最大確率が 0.5 となる割合です。ほかの 3 条件にはステップ単位の p=0.5 はありませんでした。
- out45 の AUC/AP は ReLU 前 0.743962/0.591003、最終出力 0.727215/0.535797。ステップごとの z1>z0 は ReLU 前 2.7495%、後 0% です。ReLU で順位情報の一部が失われました。
- out15 の AUC は元の margin でも約 0.505/0.538 です。ReLU の影響を観察した結果であり、ReLU を外して再学習した場合の性能はこの診断では評価していません。予測時間によって窓や陽性率が異なるため AP の値は時間をまたいで単純比較できません。

関連箇所は `model/network_image.py:88–92`、`model/network_image.py:250–262`、`train.py:154`、`train.py:204–211`、`train.py:404–418` です。ローカルにはステップごとの z0/z1、確率とラベル、系列の margin、チェックポイントと保護対象ファイルの検証記録を保存しました。eval 時も VAE の元のランダムサンプリングを使い、評価 seed と窓順を固定しています。

### jaad_full_lcf_out15
checkpoint：`LOCAL_EXPERIMENT/runs/jaad_full_lcf_out15/model_best0.001_512.pkl`；SHA256：`9466147e52e458d232f5a99d33e0cfab2e38fbc192ef086306ce257fa3752c35`。
![z1 histogram](jaad_full_lcf_out15_z1_hist.png)



### jaad_full_nolcf_out15
checkpoint：`LOCAL_EXPERIMENT/runs/jaad_full_nolcf_out15/model_best0.001_512.pkl`；SHA256：`f4bcfcb745e80e1321d4ab0fbd84d144b6b492d2451dd8264d891a6875b46fa3`。
![z1 histogram](jaad_full_nolcf_out15_z1_hist.png)



### jaad_full_lcf_out30
checkpoint：`LOCAL_EXPERIMENT/runs/jaad_full_lcf_out30/model_best0.001_512.pkl`；SHA256：`c53b3921d7162abf50233e700f9a5922edcb07edaa964c1bc47f15ef0d5166e5`。
![z1 histogram](jaad_full_lcf_out30_z1_hist.png)



### jaad_full_lcf_out45
checkpoint：`LOCAL_EXPERIMENT/runs/jaad_full_lcf_out45/model_best0.001_512.pkl`；SHA256：`39d45ef25a03b18ea454b52245a3e2b88105690eb8e9dbe06dec5e1ebf8fd6f1`。
![z1 histogram](jaad_full_lcf_out45_z1_hist.png)
