"""Validation-only intention diagnosis; no training and no test data access."""
import sys
sys.dont_write_bytecode=True
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT
OUT=ROOT/'reports/intention_val_diag'
RUNS=['jaad_full_lcf_out15','jaad_full_nolcf_out15','jaad_full_lcf_out30','jaad_full_lcf_out45']
COMMAND=sys.executable+' '+str(Path(__file__).resolve())+' --batch-size 2 --workers 8'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def now():return dt.datetime.now().astimezone().isoformat()

def atomic_json(path,data):
    tmp=path.with_name('.'+path.name+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(path)

def protected_snapshot():
    paths=[PROJECT/'train.py']
    for folder in ('datasets','model'):
        paths.extend(p for p in (PROJECT/folder).rglob('*') if p.is_file())
    return {str(p.relative_to(PROJECT)):{'sha256':sha(p),'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in sorted(paths)}

def block_test_reads():
    def audit(event,args):
        if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=os.fsdecode(args[0]).replace('\\','/')
        filename=path.rsplit('/',1)[-1]
        if '/PN_ego/test/' in path or '/PN_ego_subset/test/' in path or filename.startswith(('jaad_test_','test_results')):
            raise PermissionError('Validation-only diagnostic blocked test access: '+path)
    sys.addaudithook(audit)

def class_metrics(y,pred):
    from sklearn.metrics import f1_score,precision_score,recall_score
    import numpy as np
    return {'f1':float(f1_score(y,pred,zero_division=0)),
            'precision':float(precision_score(y,pred,zero_division=0)),
            'recall':float(recall_score(y,pred,zero_division=0)),
            'predicted_positive_ratio':float(np.mean(pred))}

def ranking(y,score):
    import numpy as np
    import warnings
    from sklearn.metrics import roc_auc_score,average_precision_score
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        ap=float(average_precision_score(y,score))
    auc=float(roc_auc_score(y,score)) if np.unique(y).size==2 else None
    return auc,ap

def threshold_scan(y,score):
    import numpy as np
    import warnings
    from sklearn.metrics import precision_recall_curve
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        precision,recall,thresholds=precision_recall_curve(y,score)
    f1=np.divide(2*precision[:-1]*recall[:-1],precision[:-1]+recall[:-1],out=np.zeros_like(precision[:-1]),where=(precision[:-1]+recall[:-1])>0)
    # sklearn uses >=; a one-ULP lower float64 cut gives exactly the same
    # partitions under our strict > comparator, including ties at 0.5.
    strict_thresholds=np.nextafter(thresholds,-np.inf)
    rows=[]
    for threshold,p,r,f in zip(strict_thresholds,precision[:-1],recall[:-1],f1):
        rows.append({'threshold':float(threshold),'f1':float(f),'precision':float(p),'recall':float(r)})
    rows.append({'threshold':float(np.max(score)),**{k:v for k,v in class_metrics(y,score>np.max(score)).items() if k!='predicted_positive_ratio'}})
    best=max(rows,key=lambda r:(r['f1'],r['threshold']))
    checked=class_metrics(y,score>best['threshold'])
    assert np.isclose(best['f1'],checked['f1'],rtol=0,atol=1e-12)
    return {'threshold':best['threshold'],**checked},rows

def quantiles(y,s):
    import numpy as np
    result={}
    for label,prefix in [(0,'negative'),(1,'positive')]:
        a=s[y==label]
        values=np.quantile(a,[0,.25,.5,.75,1]) if len(a) else [None]*5
        for key,value in zip(['min','q25','median','q75','max'],values):
            result[prefix+'_score_'+key]=None if value is None else float(value)
    return result

def original_ids(data_dir):
    import pandas as pd
    index={}
    files=sorted((Path(data_dir)/'val').glob('*.csv'))
    for path in files:
        df=pd.read_csv(path,usecols=['frame','ID','x','y','w','h'],dtype={'ID':str})
        for row in df.itertuples(index=False):
            key=(path.stem,int(row.frame),float(row.x+row.w/2),float(row.y+row.h/2),float(row.w),float(row.h))
            index.setdefault(key,set()).add(str(row.ID))
    return index,{p.stem for p in files},[str(p) for p in files]

def select_checkpoint(cfg):
    folder=Path(cfg['out_dir'])/cfg['log_name']
    available=sorted(folder.glob('model_best*.pkl'))
    suffix='_scheduler' if cfg.get('lr_scheduler') else ''
    preferred=folder/f"model_best{cfg['lr']}_{cfg['hidden_size']}{suffix}.pkl"
    assert preferred.exists(),f'Training-config checkpoint not found: {preferred}; available={available}'
    return preferred,[p.name for p in available]

def diagnostic_config(name):
    import runtime
    path=PROJECT/'configs/runs'/f'{name}.yml'
    if path.is_file():
        cfg=runtime.config(path)
    else:
        base='configs/d2.yml' if '_nolcf_' in name else 'configs/full.yml'
        cfg=runtime.config(base)
        cfg.update(log_name=name,output=int(name.rsplit('out',1)[1]))
    return cfg

def plot_hist(name,s,y):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lo,hi=float(np.min(s)),float(np.max(s))
    pad=max((hi-lo)*.08,1e-5)
    if lo==hi:pad=.01
    bins=np.linspace(max(0,lo-pad),min(1,hi+pad),33)
    if bins[0]==bins[-1]:bins=np.linspace(lo-.01,hi+.01,33)
    fig,ax=plt.subplots(figsize=(8,4.8))
    for label,text,color in [(0,'Not crossing','#2878a5'),(1,'Crossing','#d77524')]:
        values=s[y==label]
        ax.hist(values,bins=bins,histtype='stepfilled',alpha=.35,color=color,label=f'{text} (n={len(values)})')
        ax.hist(values,bins=bins,histtype='step',linewidth=1.6,color=color)
    if bins[0]<=.5<=bins[-1]:ax.axvline(.5,color='#444444',linestyle='--',label='0.5 threshold (strict >)')
    ax.set_xlabel('Sequence score: max future crossing probability')
    ax.set_ylabel('Validation sequences');ax.set_title(name+' — validation only')
    ax.ticklabel_format(axis='x',style='plain',useOffset=False)
    ax.legend(fontsize=9);ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(OUT/f'{name}_hist.png',dpi=160);plt.close(fig)

def run_one(name,batch_size,workers):
    started=time.monotonic()
    import runpy
    import numpy as np
    import pandas as pd
    import torch
    import yaml
    from types import SimpleNamespace
    runpy.run_path(str(ROOT/'scripts/gpu_guard.py'))
    assert torch.cuda.is_available(),'GPU unavailable; refuse CPU fallback'
    os.environ['TORCH_HOME']=str(ROOT/'downloads/torch_hub')
    os.environ['MPLCONFIGDIR']=str(OUT/'.matplotlib_cache')
    before=protected_snapshot()
    atomic_json(OUT/f'{name}_protected_before.json',before)
    cfg=diagnostic_config(name)
    config_path=OUT/f'{name}_config.json'
    atomic_json(config_path,cfg)
    assert cfg['log_name']==name and cfg['dataset']=='jaad'
    checkpoint,available=select_checkpoint(cfg)
    checkpoint_hash=sha(checkpoint)
    args=SimpleNamespace(**{**cfg,'device':'cuda','batch_size':batch_size,'loader_workers':workers})
    torch.manual_seed(0);torch.set_num_threads(1)
    sys.path.insert(0,str(PROJECT))
    from datasets.jaad import JAAD
    from model.network_image import PTINet
    ids,allowed_videos,val_csv_files=original_ids(cfg['data_dir'])
    dataset=JAAD(data_dir=cfg['data_dir'],out_dir=str(Path(cfg['out_dir'])/name),dtype='val',
        input=cfg['input'],output=cfg['output'],stride=cfg['stride'],skip=cfg['skip'],
        from_file=cfg['from_file'],save=False,use_images=cfg['use_image'],use_attribute=cfg['use_attribute'],use_opticalflow=cfg['use_opticalflow'])
    for paths in dataset.data.imagefolderpath:
        assert all(Path(p).parent.name in allowed_videos for p in paths),'Sequence refers outside validation videos'
    loader=torch.utils.data.DataLoader(dataset,batch_size=batch_size,num_workers=workers,shuffle=False,drop_last=False,pin_memory=cfg['pin_memory'])
    net=PTINet(args).to('cuda')
    net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    net.eval();torch.cuda.reset_peak_memory_stats()
    all_prob=[];all_label=[];all_y=[];all_int=[]
    with torch.no_grad():
        for batch_index,b in enumerate(loader):
            t={key:b[key].to('cuda') for key in ['speed','pos','ped_attribute','ped_behavior','scene_attribute','image','optical']}
            outputs=net(speed=t['speed'],pos=t['pos'],ped_attribute=t['ped_attribute'],ped_behavior=t['ped_behavior'],scene_attribute=t['scene_attribute'],images=t['image'],optical=t['optical'],average=True)
            probs=outputs[2].detach().cpu().numpy()
            assert probs.ndim==3 and probs.shape[1:]==(cfg['output']//cfg['skip'],2)
            assert np.isfinite(probs).all() and (probs>=0).all() and (probs<=1).all()
            assert np.allclose(probs.sum(axis=2),1,atol=1e-6)
            step_labels=b['future_cross'][:,:,1].cpu().numpy()
            labels=b['cross_label'].cpu().numpy().reshape(-1)
            assert np.isin(step_labels,[0,1]).all() and np.isin(labels,[0,1]).all()
            assert np.array_equal(step_labels.max(axis=1),labels),'Label definition differs; stop rather than silently redefine'
            all_prob.append(probs[:,:,1].astype(np.float64));all_label.append(step_labels.astype(int))
            all_y.append(labels.astype(int));all_int.append(outputs[3].cpu().numpy().reshape(-1).astype(int))
            if (batch_index+1)%50==0:
                print(f'{name}: batches={batch_index+1}/{len(loader)}, elapsed={time.monotonic()-started:.1f}s',flush=True)
            del outputs,t,b
    p=np.concatenate(all_prob);step_y=np.concatenate(all_label);y=np.concatenate(all_y);model_int=np.concatenate(all_int)
    assert len(y)==len(dataset)
    score=p.max(axis=1);pred=score>.5
    mismatches=int(np.sum(pred!=model_int))
    assert mismatches==0,'Strict threshold does not match model intention; report discrepancy before proceeding'
    auc,ap=ranking(y,score);fixed=class_metrics(y,pred);best,scan=threshold_scan(y,score)
    pd.DataFrame(scan).to_csv(OUT/f'{name}_thresholds.csv',index=False,float_format='%.17g')
    steps=[]
    for j in range(p.shape[1]):
        sa,sp=ranking(step_y[:,j],p[:,j])
        steps.append({'prediction_step':j+1,'future_frame_offset':(j+1)*cfg['skip'],'n_samples':len(y),
            'positive_count':int(step_y[:,j].sum()),'positive_ratio':float(step_y[:,j].mean()),
            'roc_auc':sa,'pr_auc_average_precision':sp,'unique_probabilities':int(np.unique(p[:,j]).size),
            'roc_auc_status':'defined' if sa is not None else 'undefined_single_class'})
    pd.DataFrame(steps).to_csv(OUT/f'{name}_step_metrics.csv',index=False,float_format='%.17g')
    records=[]
    for i in range(len(y)):
        meta=dataset.data.iloc[i];path=Path(meta.imagefolderpath[0]);bbox=meta.bounding_box[0]
        key=(path.parent.name,int(path.stem),*[float(v) for v in bbox])
        candidates=sorted(ids.get(key,set()))
        rec={'series_index':i,'series_number':i+1,'series_score':float(score[i]),'label':int(y[i]),
             'video_id':path.parent.name,'pedestrian_id':candidates[0] if len(candidates)==1 else '',
             'pedestrian_id_candidates':json.dumps(candidates),'dataset_remapped_id':meta.ID,
             'observed_start_frame':int(path.stem),'first_observed_image':str(path),
             'prediction_at_0p5':int(pred[i]),'model_intention':int(model_int[i]),'best_threshold_prediction':int(score[i]>best['threshold']),
             'max_score_step':int(np.argmax(p[i]))+1}
        for j in range(p.shape[1]):
            rec[f'crossing_probability_step_{j+1:02d}']=float(p[i,j]);rec[f'crossing_label_step_{j+1:02d}']=int(step_y[i,j])
        records.append(rec)
    pd.DataFrame(records).to_csv(OUT/f'{name}_scores.csv',index=False,float_format='%.17g')
    plot_hist(name,score,y)
    assert sha(checkpoint)==checkpoint_hash,'Checkpoint changed'
    after=protected_snapshot();assert before==after,'Protected source/cache files changed'
    atomic_json(OUT/f'{name}_protected_after.json',after)
    prevalence=float(y.mean())
    row={'run':name,'checkpoint':checkpoint.name,'checkpoint_path':str(checkpoint),'checkpoint_sha256':checkpoint_hash,
        'available_best_checkpoints':json.dumps(available),'config_path':str(config_path),'config_sha256':sha(config_path),
        'val_samples':len(y),'positive_count':int(y.sum()),'positive_ratio':prevalence,'roc_auc':auc,'pr_auc_average_precision':ap,
        'pr_auc_no_skill_baseline':prevalence,'all_positive_baseline_f1':2*prevalence/(1+prevalence),
        'threshold_comparator':'>','f1_at_0p5':fixed['f1'],'precision_at_0p5':fixed['precision'],'recall_at_0p5':fixed['recall'],
        'predicted_positive_ratio_at_0p5':fixed['predicted_positive_ratio'],'best_threshold':best['threshold'],
        'best_f1':best['f1'],'best_precision':best['precision'],'best_recall':best['recall'],'best_predicted_positive_ratio':best['predicted_positive_ratio'],
        **quantiles(y,score),'unique_series_scores':int(np.unique(score).size),'fraction_series_scores_exactly_half':float(np.mean(score==.5)),
        'all_step_probabilities_le_half':bool((p<=.5).all()),'intention_definition_mismatches':mismatches,
        'per_step_roc_auc_json':json.dumps([r['roc_auc'] for r in steps]),'per_step_pr_auc_json':json.dumps([r['pr_auc_average_precision'] for r in steps]),
        'original_pedestrian_id_unique_matches':sum(bool(r['pedestrian_id']) for r in records),
        'batch_size':batch_size,'loader_workers':workers,'shuffle':False,'drop_last':False,'seed':0,'net_eval':True,'no_grad':True,
        'torch_version':torch.__version__,'hip_version':torch.version.hip,'device':torch.cuda.get_device_name(0),
        'elapsed_seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'status':'complete',
        'val_csv_files':val_csv_files,'source_files_unchanged':True,'checkpoint_unchanged':True,'read_test':False,'completed_at':now()}
    atomic_json(OUT/f'{name}_result.json',row)
    print('RUN_COMPLETE',json.dumps({k:row[k] for k in ['run','val_samples','roc_auc','pr_auc_average_precision','f1_at_0p5','best_threshold','best_f1','unique_series_scores','elapsed_seconds']}),flush=True)

def write_summary():
    results=[]
    for name in RUNS:
        p=OUT/f'{name}_result.json'
        if p.exists():results.append(json.loads(p.read_text()))
    if results:
        keys=[k for k in results[0] if k!='val_csv_files']
        tmp=OUT/'.summary.csv.tmp'
        with tmp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
            for row in results:w.writerow({k:row[k] for k in keys})
        tmp.replace(OUT/'summary.csv')
    lines=['# PTINet Intention：validation-only 诊断','',f'更新时间：{now()}。本任务不读取、不评价 test，不训练，不修改已有源代码或 checkpoint。','',
        '## 运行命令','',f'```bash\nHSA_ENABLE_DXG_DETECTION=1 PYTHONDONTWRITEBYTECODE=1 {COMMAND}\n```','',
        '主进程逐个启动独立 run；每个子进程最多 1800 秒，超时停止整个诊断并保留结果。GPU 推理在 tmux 会话 ptinet-intention-val 中运行；日志为 driver.log 和各 run 的 .log。','',
        '## 定义与明确的实现选择','',
        '- dtype 固定 val，按每个 yml 的 input/output/stride/skip 和功能开关构造原 JAAD 类；from_file 保持配置值，save=False 防止改写原序列缓存。只访问 PN_ego/val 及其图像/光流。审计钩子拒绝打开 test 分区或 test_results/jaad_test 文件。',
        '- 使用配置指定的最佳 checkpoint，严格加载 state_dict；net.eval()、torch.no_grad()，没有优化器。',
        '- crossing 已经过 softmax。系列得分=max_t P(crossing=1)，标签=cross_label；逐序列验证它等于 max_t future_cross[:,:,1]。',
        '- 原代码使用 argmax，0.5 平局归为第 0 类，因此采用严格 score > threshold，0.5 阈值逐样本与模型返回 intention 核对。阈值扫描遍历所有不同分数形成的分类划分，使用 nextafter 将 sklearn 的 >= 转为等价的严格 >；F1 并列取较高阈值。阈值 CSV 保存全部候选。',
        '- batch=2（沿用已经验证的设置；指令允许但未要求 batch=8），workers=8、shuffle=False、pin_memory 沿用配置。drop_last=False，包含全部 val；这与 evaluate() 一致，与训练时 val loader 的 drop_last=True 有区别，避免丢弃末尾不足一个 batch 的系列。',
        '- 固定 torch seed=0；原 VAE 在 eval 中仍使用重参数化随机采样，保留其行为，不修改模型。',
        '- positive/negative 分位数按真实 cross_label 分组。PR-AUC 使用 average_precision_score，不是梯形积分。单类时间步的 ROC-AUC 留空并标记，不人为填成 0.5。',
        '- best threshold/F1 是在同一个 val 上选出并评估，具有选择乐观偏差；没有在 test 上验证，不能作为 test 性能。AP 应与正例比例基线比较；平坦分数即使通过全判正类提高 F1，也不代表获得了排序能力。','',
        '## 已完成结果','', '| Run | val N | 正例比例 | ROC-AUC | AP | F1@0.5 | best F1 | best threshold | 时间(s) |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    checkpoint_notes=[]
    for r in results:
        auc='' if r['roc_auc'] is None else f"{r['roc_auc']:.6f}"
        lines.append(f"|{r['run']}|{r['val_samples']}|{r['positive_ratio']:.6f}|{auc}|{r['pr_auc_average_precision']:.6f}|{r['f1_at_0p5']:.6f}|{r['best_f1']:.6f}|{r['best_threshold']:.17g}|{r['elapsed_seconds']:.1f}|")
        checkpoint_notes.extend(['',f"- `{r['run']}` checkpoint：`{r['checkpoint_path']}`；SHA256 `{r['checkpoint_sha256']}`。"])
        if r['unique_series_scores']==1:
            checkpoint_notes.append('  本轮 validation 的系列得分完全相同；按规定的 max 概率得分没有排序区分度，阈值变化只能改变全正/全负决策。')
    lines+=checkpoint_notes
    by_name={r['run']:r for r in results}
    if len(results)==4:
        a,b,c,d=[by_name[n] for n in RUNS]
        lines+=['','## 结论：只针对本轮 validation','',
            f"- 0.5 秒两组的 ROC-AUC 为 {a['roc_auc']:.4f}/{b['roc_auc']:.4f}，排序较弱；最佳 F1 为 {a['best_f1']:.4f}/{b['best_f1']:.4f}，与全判正类基线 {a['all_positive_baseline_f1']:.4f} 的差距较小。不能把阈值扫描提高 F1 本身当作有良好区分度的证明。",
            f"- 1.0/1.5 秒两组的 ROC-AUC 为 {c['roc_auc']:.4f}/{d['roc_auc']:.4f}，AP 为 {c['pr_auc_average_precision']:.4f}/{d['pr_auc_average_precision']:.4f}，高于各自正例比例基线 {c['positive_ratio']:.4f}/{d['positive_ratio']:.4f}。这些结果支持在本轮 val 上存在一定排序信号，不能把默认 F1=0 等同于所有配置都完全没有区分度。",
            '- 四个 run 的所有系列得分均不超过 0.5；默认严格 >0.5 因而全部判为负类。',
            f"- out45 有 {100*d['fraction_series_scores_exactly_half']:.2f}% 的系列得分恰好等于 0.5，原 argmax 平局也归负类。没有把这些平局改成正类来美化 0.5 阈值指标。",
            '- 最优阈值在同一 val 上选择，报告的是 val 内拟合结果，没有验证 test 或泛化改善。不同预测长度的 val 系列与正例比例不同，不能把跨时域的 AP/F1 差解释成同一固定样本上的性能提升。']
    if results:
        lines+=['','## 最佳阈值的 Precision / Recall 与简单基线','','|Run|最佳 Precision|最佳 Recall|最佳阈值判正比例|全判正类 F1|','|---|---:|---:|---:|---:|']
        for r in results:
            lines.append(f"|{r['run']}|{r['best_precision']:.6f}|{r['best_recall']:.6f}|{r['best_predicted_positive_ratio']:.6f}|{r['all_positive_baseline_f1']:.6f}|")
        lines+=['','## 真实类别分组的系列得分分位数','','|Run|真实类别|min|25%|median|75%|max|','|---|---|---:|---:|---:|---:|---:|']
        for r in results:
            for prefix,label in [('negative','不横穿'),('positive','横穿')]:
                cells=[r[f'{prefix}_score_{k}'] for k in ['min','q25','median','q75','max']]
                lines.append('|'+r['run']+'|'+label+'|'+'|'.join('' if v is None else f'{v:.9g}' for v in cells)+'|')
        lines+=['','## 按真实类别的直方图','']
        for r in results:
            lines.extend([f"### {r['run']}",'',f"![{r['run']} score histogram]({r['run']}_hist.png)",'',f"[逐步 ROC-AUC/AP]({r['run']}_step_metrics.csv) · [原始得分/逐步概率与标签]({r['run']}_scores.csv) · [全部阈值]({r['run']}_thresholds.csv)",''])
    lines+=['','## 文件与身份说明','',
        '- summary.csv：全部系列级指标、分位数、每步 AUC/AP JSON 数组、checkpoint 和运行信息。',
        '- <run>_scores.csv：每条 val 系列的原始 score/label、0.5 决策、模型 intention、最佳阈值决策及每一步概率/标签；保留 float64 文本精度，不剪裁或更改概率。精确复算可使用 pandas.read_csv(..., float_precision="round_trip")，或 JSON 中的完整阈值；不要先四舍五入阈值再声称得到完全相同的分类结果。',
        '- <run>_step_metrics.csv：每一步的样本/正例数、ROC-AUC、AP；<run>_thresholds.csv：完整阈值扫描。',
        '- <run>_hist.png：真实正/负类叠加直方图，二者共享 bins，坐标使用原始概率值。',
        '- pedestrian_id：从同一 val 视频 CSV，按首帧号和 bbox 中心/宽高匹配原始 ID；仅唯一匹配时填写。多个候选原样保存在 pedestrian_id_candidates，dataset_remapped_id 始终另存。',
        '- <run>_result.json：机器可读结果和访问过的 val CSV 清单；protected_before/after.json：train.py、datasets/、model/ 全部现有文件的哈希/mtime/大小。',
        '- 原训练在 val 循环中没有切换 eval；本次按指令执行 net.eval()，不承诺与历史训练 val 指标完全相同。没有读取旧 test 结果作对照。']
    failures=list(OUT.glob('*_failure.json'))
    if failures:
        lines+=['','## 停止或错误记录','']+[p.name+': '+p.read_text() for p in failures]
    tmp=OUT/'.README.md.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(OUT/'README.md')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',choices=RUNS);parser.add_argument('--batch-size',type=int,default=2);parser.add_argument('--workers',type=int,default=8)
    cli=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True);block_test_reads()
    if cli.run:
        try:run_one(cli.run,cli.batch_size,cli.workers)
        except BaseException as exc:
            atomic_json(OUT/f'{cli.run}_failure.json',{'time':now(),'error':repr(exc),'traceback':traceback.format_exc()})
            raise
        return
    import runtime
    with (OUT/'diagnostic.lock').open('w') as lock:
        runtime.lock_exclusive(lock)
        write_summary()
        for name in RUNS:
            result_path=OUT/f'{name}_result.json'
            if result_path.exists():
                prior=json.loads(result_path.read_text())
                assert prior['status']=='complete' and sha(prior['checkpoint_path'])==prior['checkpoint_sha256'] and sha(prior['config_path'])==prior['config_sha256']
                assert prior['batch_size']==cli.batch_size and prior['loader_workers']==cli.workers
                assert protected_snapshot()==json.loads((OUT/f'{name}_protected_before.json').read_text()),'Source changed since the completed diagnostic'
                print('SKIP_COMPLETED',name,flush=True);continue
            existing=list(OUT.glob(name+'*'))
            if existing:
                archive=OUT/('_interrupted_'+name+'_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S'))
                archive.mkdir()
                for p in existing:p.rename(archive/p.name)
            atomic_json(OUT/'status.json',{'status':'running','run':name,'started_at':now(),'timeout_seconds':1800})
            write_summary()
            command=[sys.executable,str(Path(__file__).resolve()),'--run',name,'--batch-size',str(cli.batch_size),'--workers',str(cli.workers)]
            env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',HSA_ENABLE_DXG_DETECTION='1')
            with (OUT/(name+'.log')).open('w',buffering=1) as log:
                process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                try:rc=process.wait(timeout=1800)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:process.wait(timeout=15)
                    except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                    atomic_json(OUT/f'{name}_failure.json',{'time':now(),'error':'Single run exceeded 30 minutes; stopped process group and queue.'})
                    atomic_json(OUT/'status.json',{'status':'failed','run':name,'reason':'30-minute timeout','time':now()})
                    write_summary();raise SystemExit('STOP: '+name+' exceeded 30 minutes')
            write_summary()
            if rc!=0 or not result_path.exists():
                atomic_json(OUT/'status.json',{'status':'failed','run':name,'exit_code':rc,'time':now()})
                write_summary()
                raise SystemExit(f'STOP: {name} exit={rc}; see its log')
            print('COMPLETED',name,flush=True)
        atomic_json(OUT/'status.json',{'status':'complete','runs':RUNS,'completed_at':now()});write_summary()
        print('ALL_VALIDATION_DIAGNOSTICS_COMPLETE',flush=True)

if __name__=='__main__':main()
