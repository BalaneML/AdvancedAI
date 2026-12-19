"""Train a JAAD model using train and validation data only."""
import sys
sys.dont_write_bytecode=True
import argparse,json,os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import runtime as r

@contextmanager
def run_lock(target):
    """Release the exclusive run lock automatically when the process exits."""
    target.parent.mkdir(parents=True, exist_ok=True)
    lockfile = target.with_name(f'.{target.name}.lock')
    with lockfile.open('a+b') as lock:
        try:
            r.lock_exclusive(lock)
        except OSError as error:
            raise ValueError(f'Run is already active: {target}') from error
        yield

def prepare_run(cfg):
    target = Path(cfg['out_dir']) / cfg['log_name']
    launch = target / 'launch.json'
    metadata = {'config': cfg, 'commit_id': r.version()}
    try:
        target.mkdir(parents=True)
    except FileExistsError:
        if not cfg.get('resume_epochs', False):
            raise ValueError('Preserve existing run; choose another log_name or enable epoch resume')
        if not launch.is_file() or json.loads(launch.read_text(encoding='utf-8')) != metadata:
            raise ValueError('Cannot resume: launch configuration or commit differs')
        if not (target / 'resume_epoch.pt').is_file():
            raise ValueError('Cannot resume: no completed epoch checkpoint')
    else:
        launch.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    return target

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/full.yml')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--resume', action='store_true', help='Enable epoch checkpoints and resume a matching run')
    args = parser.parse_args()
    r.clean()
    cfg = r.config(args.config)
    r.setup(cfg)
    import train as training

    cfg = {**vars(training.parse_args([])), **cfg}
    if args.epochs is not None:
        cfg['n_epochs'] = args.epochs
    if cfg['n_epochs'] < 1:
        parser.error('Number of epochs must be positive')
    if args.resume:
        cfg['resume_epochs'] = True
    with run_lock(Path(cfg['out_dir']) / cfg['log_name']):
        target = prepare_run(cfg)
        options = dict(save=cfg['save'], from_file=cfg['from_file'], out_dir=str(target))
        train_data = r.dataset(cfg, 'train', **options)
        validation_data = r.dataset(cfg, 'val', **options)
        print(f'samples  train: {len(train_data)} | val: {len(validation_data)}')
        previous = Path.cwd()
        try:
            os.chdir(target)
            training.train(SimpleNamespace(**cfg), train_data, validation_data)
        finally:
            os.chdir(previous)
    print('SKIP_TEST: test dataset was not constructed or evaluated')

if __name__=='__main__':main()
