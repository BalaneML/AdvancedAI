"""Batch-1 PTINet GPU forward benchmark on the same validation windows."""
import json
from pathlib import Path
import random
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/flow_study'))
import common as c

def main(variant):
    version = c.setup()
    import torch
    report = c.OUT / 'step11_searaft'
    names = {'raft960': 'jaad_small_trajectory_flow_out15_s0',
             'trajectory': 'jaad_small_trajectory_out15_s0'}
    run_dir = ROOT / 'runs' / names.get(variant, f'jaad_small_{variant}_out15_s0_step11')
    launch = json.loads((run_dir / 'launch.json').read_text())
    cfg = launch['config']
    checkpoint = run_dir / 'model_best0.001_512.pkl'
    torch.manual_seed(0)
    data = c.data(cfg)
    assert len(data) == 616
    indices = random.Random(0).sample(range(len(data)), 55)
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(data, indices), batch_size=1,
                                         num_workers=cfg['loader_workers'], shuffle=False)
    model = c.model(cfg, checkpoint).eval()
    rows = []
    with torch.inference_mode():
        for position, batch in enumerate(loader):
            inputs = c.inputs(batch)
            torch.cuda.synchronize()
            started = time.perf_counter()
            output = c.forward(model, inputs)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - started) * 1000
            assert all(torch.isfinite(item).all() for item in output if torch.is_tensor(item))
            if position >= 5:
                rows.append({'series_index': indices[position], 'gpu_ms': ms})
    c.atomic(report / f'{variant}_ptinet_latency.json',
             {'variant': variant, 'rows': rows, 'batch_size': 1, 'warmups': 5,
              'eval_commit_id': version, 'checkpoint_training_commit': launch['commit_id'],
              'checkpoint_sha256': c.sha(checkpoint), 'gpu': torch.cuda.get_device_name()})

if __name__ == '__main__':
    main(sys.argv[1])
