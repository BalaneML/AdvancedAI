"""Repeat Step 2's three-model rotation before proceeding."""
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/flow_study'))
import common as c

OUT = ROOT / 'reports/proposal2_step1_timing'

def main():
    version = c.setup()
    import time
    import torch
    import pandas as pd
    import numpy as np
    cfg = c.cfg()
    data = c.data(cfg)
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(data, range(110)),
                                        batch_size=1, num_workers=8, shuffle=False)
    nets = {}
    for key, image, flow in [('full', True, True), ('noflow', True, False), ('noimage', False, True)]:
        torch.manual_seed(0)
        nets[key] = c.model(c.cfg(use_image=image, use_opticalflow=flow)).eval()
    rows = []
    with torch.no_grad():
        for index, batch in enumerate(loader):
            inputs = c.inputs(batch)
            order = list(nets)
            order = order[index % 3:] + order[:index % 3]
            for key in order:
                torch.cuda.synchronize()
                started = time.perf_counter()
                outputs = c.forward(nets[key], inputs)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - started)*1000
                if index >= 10:
                    rows.append(dict(series_index=index, variant=key, ms=ms))
                del outputs
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/'baseline_gate_samples.csv', index=False)
    ms = frame[frame.variant=='noflow'].ms
    ref = float(pd.read_csv(c.OUT/'step2_timing/summary.csv').iloc[1].model_median_ms)
    median = float(ms.median())
    difference = (median - ref) / ref
    result = dict(commit_id=version, historical_ms=ref, reproduced_ms=median, p90_ms=float(np.percentile(ms, 90)),
                  relative_difference=difference, tolerance=.20, passed=abs(difference)<=.20,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    c.atomic(OUT/'baseline_gate.json', result)
    print(json.dumps(result), flush=True)
    if not result['passed']:
        raise SystemExit('Baseline outside ±20%; stop before the candidate benchmarks.')

if __name__ == '__main__':
    main()
