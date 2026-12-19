"""Compare two flow estimators at two input resolutions using identical JAAD frame pairs."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import runpy
import subprocess
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/rawflow'))
import generate as raw
import cv2
import numpy as np
from PIL import Image
import torch

OUT = ROOT / 'reports/flow_study/step11_searaft'
DATA = ROOT / 'data/JAAD/searaft_step11'
SEA = ROOT / 'SEA-RAFT'
DEPS = ROOT / 'downloads/searaft/deps'
WEIGHT_ID = 'MemorySlices/Tartan-C-T-TSKH432x960-M@85a47dc9096cca6e907ef9100dc1847a19b26a2a'
SIZES = {'raft960': (960, 540), 'raft426': (426, 240),
         'sea960': (960, 540), 'sea426': (426, 240)}

def colorizer():
    import importlib.util
    spec = importlib.util.spec_from_file_location('original_flow_viz', ROOT / 'third_party/RAFT/core/utils/flow_viz.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.flow_to_image

def load_model(variant, size):
    is_sea = variant.startswith('sea')
    project = SEA if is_sea else ROOT / 'third_party/RAFT'
    sys.path.insert(0, str(project / 'core'))
    if is_sea:
        sys.path.insert(0, str(DEPS))
    from raft import RAFT
    from utils.utils import InputPadder

    if is_sea:
        from safetensors.torch import load_file
        config_path = SEA / 'config/eval/sintel-M.json'
        args = SimpleNamespace(**json.loads(config_path.read_text()))
        checkpoint = ROOT / 'downloads/searaft/medium.safetensors'
        weights = load_file(str(checkpoint))
        # Full strict load overwrites all weights. Skip upstream ImageNet warm initialization
        # to avoid a second download before applying the actual optical-flow checkpoint.
        import extractor
        original = extractor.ResNetFPN._init_weights
        def without_imagenet(module, options):
            flag = module.init_weight
            module.init_weight = False
            try:
                return original(module, options)
            finally:
                module.init_weight = flag
        extractor.ResNetFPN._init_weights = without_imagenet
        try:
            model = RAFT(args)
        finally:
            extractor.ResNetFPN._init_weights = original
        iters = 4
    else:
        model = RAFT(argparse.Namespace(small=False, mixed_precision=False, alternate_corr=False, dropout=0))
        checkpoint = project / 'models/raft-things.pth'
        weights = {k.removeprefix('module.'): v for k, v in torch.load(
            checkpoint, map_location='cpu', weights_only=True).items()}
        iters = 20
    if is_sea:
        # Safetensors saves shared BatchNorm tensors under one name.
        # Restore omitted aliases only when the model confirms the same tensor object.
        tensors = list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers(remove_duplicate=False))
        names_by_tensor = {}
        for name, tensor in tensors:
            names_by_tensor.setdefault(id(tensor), []).append(name)
        for names in names_by_tensor.values():
            present = [name for name in names if name in weights]
            if present:
                for name in names:
                    weights.setdefault(name, weights[present[0]])
    model.load_state_dict(weights, strict=True)
    model.cuda().eval()
    with checkpoint.open('rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    provenance = {'repo_commit': subprocess.check_output(['git', '-C', str(project), 'rev-parse', 'HEAD'], text=True).strip(),
                  'weight_sha256': sha, 'weight_id': WEIGHT_ID if is_sea else checkpoint.name, 'iterations': iters,
                  'input_wh': list(size), 'extra_image_scaling': 1, 'precision': 'FP32'}

    @torch.inference_mode()
    def infer(pair, measure=False):
        first, second = [torch.from_numpy(x).permute(2, 0, 1)[None].cuda().float() for x in pair]
        if measure:
            torch.cuda.synchronize()
            start = time.perf_counter()
        if is_sea:
            flow = model(first, second, iters=iters, test_mode=True)['flow'][-1]
        else:
            padder = InputPadder(first.shape)
            first, second = padder.pad(first, second)
            _, flow = model(first, second, iters=iters, test_mode=True)
            flow = padder.unpad(flow)
        if measure:
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
        else:
            elapsed = None
        flow = flow[0].permute(1, 2, 0).cpu().numpy()
        assert flow.shape == (size[1], size[0], 2) and np.isfinite(flow).all(), flow.shape
        return flow, elapsed

    return infer, provenance

def output_image(flow, color):
    height, width = flow.shape[:2]
    if (width, height) != (960, 540):
        flow = cv2.resize(flow, (960, 540), interpolation=cv2.INTER_LINEAR)
        flow *= np.array([960 / width, 540 / height], dtype=np.float32)
    rgb = color(flow)
    alpha = np.full((540, 960, 1), 255, dtype=np.uint8)
    return Image.fromarray(np.concatenate((rgb, alpha), axis=-1))

def pair_loader(size):
    @lru_cache(maxsize=48)
    def frame(path):
        im = cv2.imread(str(path))
        if im is None:
            raise FileNotFoundError(path)
        return cv2.cvtColor(cv2.resize(im, size, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    return lambda pair: tuple(frame(path) for path in pair)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('variant', choices=SIZES)
    parser.add_argument('mode', choices=['bench', 'generate'])
    args = parser.parse_args()
    runpy.run_path(str(ROOT / 'scripts/gpu_guard.py'))
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    size = SIZES[args.variant]
    infer, provenance = load_model(args.variant, size)
    load_pair = pair_loader(size)
    color = colorizer()
    train, val = raw.frames('train'), raw.frames('val')
    assert (len(train), len(val), len(set(train).intersection(val))) == (3803, 6023, 0)
    counts = {}
    if args.mode == 'bench':
        paths = random.Random(0).sample(val, 55)
        rows = []
        comparisons = []
        for index, path in enumerate(paths):
            start = time.perf_counter()
            flow, gpu_ms = infer(load_pair(raw.pair(path, counts)), measure=True)
            image = output_image(flow, color)
            import io
            stream = io.BytesIO()
            image.save(stream, format='PNG', compress_level=3)
            if args.variant == 'raft960' and index < 5:
                with Image.open(raw.raft.DATA / 'opticalflow' / path.parent.name / path.name) as prior:
                    diff = np.abs(np.asarray(prior).astype('int16') - np.asarray(image).astype('int16'))
                    assert diff.max() == 0, (path, diff.max())
                    comparisons.append({'video': path.parent.name, 'frame': path.stem, 'max_pixel_difference': int(diff.max())})
            if index >= 5:
                rows.append({'video': path.parent.name, 'frame': path.stem, 'gpu_ms': gpu_ms,
                             'sequential_png_memory_ms': (time.perf_counter() - start) * 1000})
        raw.raft.atomic_json(OUT / f'{args.variant}_benchmark.json', {
            **provenance, 'variant': args.variant, 'device': torch.cuda.get_device_name(),
            'torch': torch.__version__, 'warmups': 5, 'existing_png_checks': comparisons, 'rows': rows})
        print(args.variant, 'GPU median ms', np.median([x['gpu_ms'] for x in rows]), flush=True)
        return

    assert args.variant != 'raft960'
    root = DATA / args.variant
    root.mkdir(parents=True, exist_ok=True)
    scope_path = root / 'scope.json'
    all_paths = sorted(train + val)
    scope = {**provenance, 'frame_count': len(all_paths), 'frame_list_sha256': hashlib.sha256(
        '\n'.join(str(p.relative_to(raw.raft.DATA)) for p in all_paths).encode()).hexdigest(),
        'png_protocol': 'RGBA960x540, RAFT flow_viz, alpha 255, libpng 3; low-res uv coordinate conversion'}
    if scope_path.exists():
        assert json.loads(scope_path.read_text()) == scope
    else:
        assert not any(root.glob('*/*.png')), root
        raw.raft.atomic_json(scope_path, scope)

    def save(path, flow):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.partial.png')
        output_image(flow, color).save(temp, format='PNG', compress_level=3)
        temp.replace(path)

    pending = []
    for source in all_paths:
        dest = root / source.parent.name / source.name
        if dest.is_file():
            with Image.open(dest) as image:
                assert image.size == (960, 540) and image.mode == 'RGBA', dest
                image.verify()
        else:
            pending.append((raw.pair(source, counts), dest))
    start = time.monotonic()
    with ThreadPoolExecutor(4) as readers, ThreadPoolExecutor(4) as writers:
        todo = iter(pending)
        reading, writing = deque(), deque()

        def enqueue():
            next_item = next(todo, None)
            if next_item:
                pair, dest = next_item
                reading.append((readers.submit(load_pair, pair), dest))

        for _ in range(8):
            enqueue()
        for processed in range(len(all_paths) - len(pending) + 1, len(all_paths) + 1):
            future, dest = reading.popleft()
            pair = future.result()
            enqueue()
            result, _ = infer(pair)
            writing.append(writers.submit(save, dest, result))
            if len(writing) >= 8:
                writing.popleft().result()
            if processed % 250 == 0:
                print(args.variant, processed, '/', len(all_paths), flush=True)
        for write in writing:
            write.result()
    for path in random.Random(0).sample(val, 8):
        predict, _ = infer(load_pair(raw.pair(path, counts)))
        with Image.open(root / path.parent.name / path.name) as saved:
            assert np.array_equal(np.asarray(saved), np.asarray(output_image(predict, color)))
    raw.raft.atomic_json(OUT / f'{args.variant}_generation.json', {
        **scope, 'elapsed_seconds': time.monotonic() - start, 'frames_written': len(pending),
        'existing_validated': len(all_paths) - len(pending), 'regenerated_validation_samples_checked': 8,
        'total_png_bytes': sum(p.stat().st_size for p in root.glob('*/*.png'))})

if __name__ == '__main__':
    main()
