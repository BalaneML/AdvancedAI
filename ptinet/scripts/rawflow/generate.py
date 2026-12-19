"""Generate only study observation frames with the existing RAFT protocol."""
import ast
import csv
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import json
from pathlib import Path
import random
import runpy
import sys
import time
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import compute_flow as raft
import cv2
import numpy as np
from PIL import Image
import torch

REPORT = ROOT / 'reports/flow_study/step10_rawflow'
OUT = raft.DATA / 'rawflow_step10'
REFERENCE = ROOT / 'runs/jaad_small_trajectory_flow_out15_s0'

def frames(split):
    with (REFERENCE / f'jaad_{split}_16_15_16.csv').open() as stream:
        return sorted({Path(path) for row in csv.DictReader(stream)
                       for path in ast.literal_eval(row['imagefolderpath'])})

def resize(flow, width, height):
    h, w, _ = flow.shape
    return np.stack([
        np.asarray(Image.fromarray(flow[:, :, axis].astype(np.float32)).resize(
            (width, height), Image.Resampling.BICUBIC)) * ratio
        for axis, ratio in enumerate((width / w, height / h))
    ], axis=-1)

def pair(path, counts):
    video = path.parent.name
    if video not in counts:
        counts[video] = int(ET.parse(raft.DATA / 'annotations' / (video + '.xml')).findtext('./meta/task/size'))
    i = int(path.stem)
    if i + 1 == counts[video]:
        return path.with_name(f'{i-1:05d}.png'), path
    return path, path.with_name(f'{i+1:05d}.png')

def target(path):
    return OUT / path.parent.name / (path.stem + '.npy')

def read(path):
    flow = np.load(target(path), allow_pickle=False)
    if flow.shape != (426, 240, 2) or flow.dtype != np.float16 or not np.isfinite(flow).all():
        raise ValueError(f'Invalid cached flow: {target(path)}')
    return flow

def save(path, flow):
    dest = target(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix('.partial')
    value = resize(flow, 240, 426).astype(np.float16)
    assert np.isfinite(value).all(), dest
    with temp.open('wb') as stream:
        np.save(stream, value, allow_pickle=False)
    temp.replace(dest)

def main():
    runpy.run_path(str(ROOT / 'scripts/gpu_guard.py'))
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    started = time.monotonic()
    train, val = frames('train'), frames('val')
    all_frames = sorted(set(train) | set(val))
    assert (len(train), len(val), len(all_frames)) == (3803, 6023, 9826)
    scope = {'settings': raft.SETTINGS, 'weights_sha256': __import__('hashlib').file_digest(
        (ROOT / 'third_party/RAFT/models/raft-things.pth').open('rb'), 'sha256').hexdigest(),
        'train': [str(p.relative_to(raft.DATA)) for p in train],
        'val': [str(p.relative_to(raft.DATA)) for p in val],
        'stored_wh': [240, 426], 'resize': 'Pillow bicubic, x/y scaling', 'dtype': 'float16'}
    manifest = REPORT / 'flow_manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == scope, 'Existing manifest differs'
    else:
        assert not OUT.exists(), 'Unverified existing flow directory'
        raft.atomic_json(manifest, scope)
    counts = {}
    pending = []
    for path in all_frames:
        if target(path).exists():
            read(path)
        else:
            pending.append((path, pair(path, counts)))
    infer, viz = raft.load_model()
    with ThreadPoolExecutor(4) as readers, ThreadPoolExecutor(4) as writers:
        jobs = iter(pending)
        reads, writes = deque(), deque()
        def enqueue():
            job = next(jobs, None)
            if job:
                path, inputs = job
                reads.append((path, readers.submit(raft.load_pair, inputs)))
        for _ in range(8):
            enqueue()
        completed = len(all_frames) - len(pending)
        while reads:
            path, future = reads.popleft()
            inputs = future.result()
            enqueue()
            writes.append(writers.submit(save, path, infer(inputs)))
            if len(writes) >= 8:
                writes.popleft().result()
            completed += 1
            if completed % 250 == 0:
                print(f'RAFT {completed}/{len(all_frames)}', flush=True)
                raft.atomic_json(REPORT / 'flow_progress.json', {'processed': completed, 'total': len(all_frames)})
        for future in writes:
            future.result()
    checks = []
    rng = random.Random(0)
    random_paths = rng.sample(all_frames, 8)
    moving = []
    for path in val:
        xml = raft.DATA / 'annotations_vehicle' / (path.parent.name + '_vehicle.xml')
        if path.parent.name not in moving_actions:
            moving_actions[path.parent.name] = {int(f.attrib['id']) for f in ET.parse(xml).iter('frame')
                                               if f.attrib['action'] in ('moving_fast', 'moving_slow', 'accelerating')} if xml.exists() else set()
        if int(path.stem) in moving_actions[path.parent.name]:
            moving.append(path)
    for path in random_paths + rng.sample(moving, min(len(moving), 8)):
        original = infer(raft.load_pair(pair(path, counts)))
        stored = read(path)
        expect = resize(original, 240, 426)
        np.testing.assert_allclose(stored, expect, rtol=0.002, atol=0.005)
        color = viz.flow_to_image(original)
        with Image.open(raft.DATA / 'opticalflow' / path.parent.name / path.name) as image:
            diff = np.abs(color.astype(np.int16) - np.asarray(image.convert('RGB')).astype(np.int16))
        assert diff.mean() < 0.15, (path, diff.mean())
        checks.append({'video': path.parent.name, 'frame': path.stem,
                       'vehicle_moving': path in moving,
                       'stored_min_uv': stored.min((0, 1)).tolist(), 'stored_max_uv': stored.max((0, 1)).tolist(),
                       'left_u_median': float(np.median(stored[:, :60, 0])),
                       'right_u_median': float(np.median(stored[:, -60:, 0])),
                       'png_rgb_mean_absolute_difference': float(diff.mean()), 'png_rgb_max_difference': int(diff.max())})
    n, total, sumsq = 0, 0., 0.
    for path in train:
        flow = resize(read(path), 120, 213).astype(np.float64)
        n += flow.size
        total += flow.sum()
        sumsq += np.square(flow).sum()
    scale = float(np.sqrt(sumsq / n - (total / n) ** 2))
    assert np.isfinite(scale) and scale > 0
    raft.atomic_json(REPORT / 'flow_qc.json', {'frames': len(all_frames), 'train_global_std': scale,
                     'elapsed_seconds': time.monotonic() - started, 'checks': checks})
    print('FLOW_QC_PASSED', len(all_frames), scale, flush=True)

moving_actions = {}
if __name__ == '__main__':
    main()
