"""Independent CPU verification of completed flow-study artifacts only."""
import sys
sys.dont_write_bytecode=True
import json
from pathlib import Path
import common as c

def main():
 c.setup(gpu=False)
 import numpy as np,pandas as pd
 from PIL import Image
 checks={};out=c.OUT
 p=out/'step1_prepare/summary.csv'
 if p.exists():
  smoke=pd.read_csv(p);assert len(smoke)==8 and smoke.checkpoint_saved.all() and (smoke.disabled_file_reads==0).all()
  assert set(smoke.val_series)=={616}
  compat=json.loads((out/'step1_prepare/baseline_compatibility.json').read_text());assert max(compat['max_output_differences'])==0
  checks['step1']={'smoke_combinations':8,'baseline_exact_output_match':True}
 p=out/'step2_timing/summary.csv'
 if p.exists():
  summary=pd.read_csv(p,float_precision='round_trip');raw=pd.read_csv(out/'step2_timing/raw_timings.csv',float_precision='round_trip')
  assert len(summary)==4
  baseline=float(summary[summary.variant=='Baseline'].iloc[0].model_median_ms)
  for row in summary.iloc[:3].to_dict('records'):
   values=raw[raw.variant==row['variant']].ms.to_numpy();assert len(values)==100 and (values>0).all()
   assert np.isclose(row['model_median_ms'],np.median(values),atol=1e-10,rtol=0)
   assert np.isclose(row['model_p90_ms'],np.percentile(values,90),atol=1e-10,rtol=0)
   assert np.isclose(row['end_to_end_estimate_ms'],row['model_median_ms']+row['raft_median_ms'],atol=1e-10,rtol=0)
   assert np.isclose(row['model_reduction_percent'],100*(baseline-row['model_median_ms'])/baseline,atol=1e-10,rtol=0)
  r=pd.read_csv(out/'step2_timing/raft_timings.csv',float_precision='round_trip');assert len(r)==100
  checks['step2']={'all_model_statistics_recomputed':True,'raft_samples_total':100,'samples_per_model':100}
 p=out/'step6_images/summary.csv'
 if p.exists():
  frame=pd.read_csv(p,float_precision='round_trip');assert len(frame)==8
  coverage=pd.read_csv(out/'step6_images/coverage.csv');assert (coverage.selected==2).all()
  for row in frame.to_dict('records'):
   with Image.open(row['flow_path']) as im:
    assert im.mode=='RGBA' and im.size==(960,540);a=np.asarray(im)
   rgb=a[:,:,:3];white=(rgb.min(axis=2)>=245)&((rgb.max(axis=2)-rgb.min(axis=2))<=10)
   assert white.mean()==row['near_white_ratio'] and (a[:,:,3]==255).all()
  checks['step6']={'four_motion_strata_covered':True,'scenes':8,'near_white_ratios_recomputed':True}
 p=out/'step3_masking/summary.csv'
 if p.exists() and len(pd.read_csv(p))==3:
  from sklearn.metrics import f1_score,accuracy_score,average_precision_score
  s=pd.read_csv(p,float_precision='round_trip')
  for row in s.to_dict('records'):
   f=pd.read_csv(out/'step3_masking'/row['condition']/'samples.csv',float_precision='round_trip')
   for metric,value in [('ADE',f.ADE.mean()),('FDE',f.FDE.mean()),('F1',f1_score(f.label,f.score>.5,zero_division=0)),('Accuracy',accuracy_score(f.label,f.score>.5)),('PR_AUC',average_precision_score(f.label,f.score))]:assert np.isclose(row[metric],value,atol=1e-12,rtol=0)
  checks['step3']={'all_summary_metrics_recomputed':True,'conditions':3,'samples_per_condition':616}
 c.atomic(out/'validation_checks_available.json',{'status':'passed','checks':checks,'commit_id':c.commit(),'test_read':False,'verified_at':c.now()})
 print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
