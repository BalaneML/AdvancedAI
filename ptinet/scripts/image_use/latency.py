"""Measure matched FP32 model forward with Step 2 sample order and batch 1."""
import json
import sys
import time

from design import ROOT,OUT,c,name,control_name
import numpy as np
import torch

def main(group):
    version=c.setup()
    run=ROOT/'runs'/(name(group,0) if group else control_name(0))
    launch=json.loads((run/'launch.json').read_text())
    options=launch['config']
    checkpoint=run/'model_best0.001_512.pkl'
    data=c.data(options)
    assert len(data)==616
    model=c.model(options,checkpoint).eval()
    rows,warm=[],[]
    with torch.no_grad():
        for step in range(25+100):
            index=step%10 if step<25 else step-15
            item=data[index]
            batch={k:val[None] for k,val in item.items() if torch.is_tensor(val)}
            inputs=c.inputs(batch)
            torch.cuda.synchronize()
            start=time.perf_counter()
            result=c.forward(model,inputs)
            torch.cuda.synchronize()
            elapsed=(time.perf_counter()-start)*1000
            assert all(torch.isfinite(t).all() for t in result)
            if step<25:
                warm.append(elapsed)
            else:
                rows.append(dict(series_index=index,model_ms=elapsed))
    assert [r['series_index'] for r in rows]==list(range(10,110))
    x=[r['model_ms'] for r in rows]
    c.atomic(OUT/f'latency_group{group}.json',dict(group=group,gpu=torch.cuda.get_device_name(),
          evaluation_commit=version,checkpoint_sha256=c.sha(checkpoint),warmup_ms=warm,
          median_ms=float(np.median(x)),P90_ms=float(np.quantile(x,.9)),rows=rows))

if __name__=='__main__':
    main(int(sys.argv[1]))
