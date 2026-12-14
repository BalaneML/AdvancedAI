"""Verify the prior protocol, freeze observation windows, and count cache gaps."""
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/flow_study'))
import common as c
from PIL import Image

OUT = c.OUT / 'step12_horizons'
BASELINE = '54b5fe3be3fd178931d678df6baa9ea7718ae33b'
CONDITIONS = ('trajectory', 'raft960', 'raft426')
CACHES = {'raft960': ROOT / 'data/JAAD/opticalflow',
          'raft426': ROOT / 'data/JAAD/searaft_step11/raft426'}
FRAMES = ROOT / 'data/JAAD/images'

def window_digest(windows):
    paths = [[Path(frame).relative_to(FRAMES).as_posix() for frame in window] for window in windows]
    return hashlib.sha256(json.dumps(paths, separators=(',', ':')).encode()).hexdigest()

def main():
    assert c.setup(gpu=False) == BASELINE, 'Step 11 baseline commit mismatch'
    prior = c.OUT / 'step11_searaft'
    old = json.loads((prior / 'run_settings.json').read_text())
    cfg = json.loads((ROOT / 'runs/jaad_small_trajectory_flow_out15_s0/launch.json').read_text())['config']
    expected = dict(dataset='jaad', input=16, output=15, stride=16, skip=1, n_epochs=22,
                    batch_size=2, lr=.001, loader_workers=8, train_video_fraction=.25,
                    image_resize_width=120, image_resize_height=213, use_image=False,
                    use_attribute=False, skip_test=True, from_file=False)
    assert all(cfg[key] == value for key, value in expected.items())
    keys_to_skip = {'data_dir', 'out_dir', 'log_name', 'seed', 'study_report', 'use_opticalflow'}
    active = {k: v for k, v in cfg.items() if k not in keys_to_skip}
    for cell in CONDITIONS:
        matches = [row for row in old if row['variant'] == cell]
        assert {row['seed'] for row in matches} == {0, 1, 2} and len(matches) == 3
        for row in matches:
            settings = row['config']
            assert all(settings[k] == v for k, v in active.items()), (cell, row['seed'])
            assert settings['use_opticalflow'] == (cell != 'trajectory')
            assert not settings.get('raw_flow')
            if cell == 'raft426':
                assert ROOT / settings['flow_png_root'] == CACHES[cell]
    assert (ROOT / old[0]['config']['data_dir']).resolve() == Path(cfg['data_dir']).resolve()
    pinned = json.loads((c.OUT / 'step1_prepare/small_train_videos.json').read_text())
    windows = {}
    frames = set()
    for output in (30, 45):
        counts = {}
        for split in ('train', 'val'):
            data = c.data({**cfg, 'output': output}, split)
            if split == 'train':
                assert [Path(name).stem for name in data.source_files] == pinned and len(pinned) == 61
            ordered = data.data.imagefolderpath.tolist()
            frames.update(Path(p).relative_to(FRAMES).as_posix() for row in ordered for p in row)
            counts[split] = {'windows': len(data), 'windows_sha256': window_digest(ordered)}
        windows[str(output)] = counts
        print(output, counts, flush=True)
    missing = {}
    for cell, directory in CACHES.items():
        missing[cell] = []
        for rel in sorted(frames):
            path = directory / rel
            if not path.exists():
                missing[cell].append(rel)
                continue
            with Image.open(path) as picture:
                assert picture.size == (960, 540) and picture.mode == 'RGBA', path
                picture.verify()
    seconds = len(missing['raft960']) * .25 + len(missing['raft426']) * .13
    result = dict(step11_base_commit=BASELINE, windows=windows, train_videos=pinned,
                  required_unique_frames=len(frames), missing=missing, conservative_refill_seconds=seconds)
    c.atomic(OUT / 'preflight.json', result)
    print('Unique required frames', len(frames), 'missing', {k: len(v) for k,v in missing.items()},
          'estimated refill seconds', seconds, flush=True)
    if seconds > 3600:
        raise SystemExit('Estimated cache refill exceeds one hour. Training not started.')

if __name__ == '__main__':
    main()
