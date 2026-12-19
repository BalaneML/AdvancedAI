"""Train and evaluate one JAAD condition, with epoch resume and fixed eval seed."""
import ast
import builtins
import csv
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/flow_study'))
import common as c

REPORT = c.OUT / 'step10_rawflow'
REFERENCE = ROOT / 'runs/jaad_small_trajectory_flow_out15_s0'

def run(condition, seed, *, report=REPORT, study_step="step10", extra_config=None, validate_windows=None, expected_val=616, evaluate_after_training=True, run_name=None):
    version = c.setup()
    import numpy as np
    import pandas as pd
    import train

    cfg = json.loads((REFERENCE / 'launch.json').read_text())['config']
    name = f'jaad_small_{condition}_out15_s{seed}_{study_step}'
    if extra_config and 'output' in extra_config:
        name = f"jaad_small_{condition}_out{extra_config['output']}_s{seed}_{study_step}"
    if run_name is not None:
        name = run_name
    cfg.update(log_name=name, seed=seed, use_opticalflow=condition != 'trajectory',
               raw_flow=condition == 'rawflow', skip_test=True, resume_epochs=True,
               out_dir=str(ROOT / 'runs'), study_report=str(report))
    if extra_config:
        cfg.update(extra_config)
    if cfg['raw_flow']:
        qc = json.loads((report / 'flow_qc.json').read_text())
        cfg.update(raw_flow_root=str(ROOT / 'data/JAAD/rawflow_step10'),
                   raw_flow_scale=qc['train_global_std'])
    run_dir = ROOT / 'runs' / name
    run_dir.mkdir(exist_ok=True)
    launch_path = run_dir / 'launch.json'
    launch = {'commit_id': version, 'config': cfg, 'started_at': c.now()}
    if launch_path.exists():
        launch = json.loads(launch_path.read_text())
        assert launch['commit_id'] == version and launch['config'] == cfg
    else:
        c.atomic(launch_path, launch)
    completion = run_dir / 'complete.json'
    best = run_dir / 'model_best0.001_512.pkl'
    if not completion.exists():
        started = time.monotonic()
        sets = []
        for split in ('train', 'val'):
            dataset = c.data(cfg, split)
            if validate_windows is not None:
                validate_windows(split, dataset)
            else:
                with (REFERENCE / f'jaad_{split}_16_15_16.csv').open() as stream:
                    reference = [ast.literal_eval(row['imagefolderpath']) for row in csv.DictReader(stream)]
                assert reference == dataset.data.imagefolderpath.tolist(), f'{split} observation windows changed'
            sets.append(dataset)
        os.chdir(run_dir)
        original_print = builtins.print
        last = time.monotonic()

        def track(*items, **kwargs):
            nonlocal last
            original_print(*items, **kwargs)
            if items and items[0] == 'Resuming at epoch':
                last = time.monotonic()
            if items and items[0] == 'e:':
                now = time.monotonic()
                epoch = int(items[1]) + 1
                update = {'run': name, 'epoch': epoch, 'total': cfg['n_epochs'],
                          'seconds': now - last, 'updated_at': c.now(),
                          'val_ADE_logged': items[2], 'val_FDE_logged': items[3]}
                last = now
                c.atomic(report / 'training_status.json', update)
                original_print('EPOCH', json.dumps(update), flush=True)

        builtins.print = track
        try:
            train.train(SimpleNamespace(**cfg), *sets)
        finally:
            builtins.print = original_print
            os.chdir(ROOT)
        history = pd.read_csv(run_dir / 'data_final0.001_512.csv')
        assert list(history.epoch) == list(range(22))
        assert np.isfinite(history.select_dtypes('number').to_numpy()).all() and best.is_file()
        from datetime import datetime
        finished = c.now()
        elapsed = (datetime.fromisoformat(finished) - datetime.fromisoformat(launch['started_at'])).total_seconds()
        c.atomic(completion, {'commit_id': version, 'started_at': launch['started_at'], 'finished_at': finished,
                              'elapsed_seconds': elapsed, 'last_training_segment_seconds': time.monotonic() - started,
                              'epochs': len(history), 'config': cfg, 'test_read': False})
    training = json.loads(completion.read_text())
    assert training['commit_id'] == version and training['config'] == cfg
    if not evaluate_after_training:
        return
    dest = report / name
    _, row = c.evaluate({**cfg, 'seed': 0}, best, dest)
    assert row['val_samples'] == expected_val and all(np.isfinite(row[k]) and row[k] >= 0 for k in ('ADE', 'FDE'))
    row.update(condition=condition, run=name, seed=seed, evaluation_seed=0,
               started_at=training['started_at'], ended_at=training['finished_at'],
               training_seconds=training['elapsed_seconds'],
               evaluation_finished_at=c.now(), reused=False)
    pd.DataFrame([row]).to_csv(dest / 'summary.csv', index=False)
    c.atomic(dest / 'run_complete.json', row)

if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]))
