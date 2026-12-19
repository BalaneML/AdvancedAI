"""Measure image variants, baseline regions and camera-to-output latency."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path
import statistics
import sys
import time
import traceback

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/flow_study'))
import common as c

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
import torchvision.transforms.functional as TF

OUT = ROOT / 'reports/proposal2_step1_timing'

@dataclass(frozen=True)
class Variant:
    key: str
    group: str
    name: str
    width: int = 240
    height: int = 426
    frames: int = 5
    latest: bool = False
    crop: float = 0
    architecture: str = 'original'
    fp16: bool = False
    cached: bool = False
    output: int = 15

VARIANTS = [
    Variant('baseline', 'base', 'ConvLSTM original'),
    Variant('out30', 'horizon', 'Output 1.0 s', output=30),
    Variant('out45', 'horizon', 'Output 1.5 s', output=45),
    Variant('fp16', '1 FP16', 'Original FP16', fp16=True),
    Variant('latest5', '2 frames', 'Latest 5', latest=True),
    Variant('latest3', '2 frames', 'Latest 3', frames=3, latest=True),
    Variant('latest1', '2 frames', 'Latest 1', frames=1, latest=True),
    Variant('resize50', '3 resize', 'W120×H213', width=120, height=213),
    Variant('resize25', '3 resize', 'W60×H106', width=60, height=106),
    Variant('crop96', '4 crop', '2× box · W96×H160', width=96, height=160, crop=2.0),
    Variant('crop64', '4 crop', '1.5× box · W64×H112', width=64, height=112, crop=1.5),
    Variant('paper', '5 ConvLSTM', '3×32 · K5 S2', architecture='paper'),
    Variant('paper16', '5 ConvLSTM', '3×32 · K5 S2 FP16', architecture='paper', fp16=True),
    Variant('first32', '5 ConvLSTM', 'First layer 32', architecture='first32'),
    Variant('first3216', '5 ConvLSTM', 'First layer 32 FP16', architecture='first32', fp16=True),
    Variant('first64', '5 ConvLSTM', 'First layer 64', architecture='first64'),
    Variant('first6416', '5 ConvLSTM', 'First layer 64 FP16', architecture='first64', fp16=True),
    Variant('mobile', '6 Mobile+GRU', 'MobileNetV3 + GRU · 5 frames', architecture='mobile'),
    Variant('mobilecached', '6 Mobile+GRU', 'MobileNetV3 + GRU · 1 new', architecture='mobile', cached=True),
    Variant('mobile16', '6 Mobile+GRU', 'MobileNetV3 + GRU · 5 frames FP16', architecture='mobile', fp16=True),
    Variant('mobilecached16', '6 Mobile+GRU', 'MobileNetV3 + GRU · 1 new FP16', architecture='mobile', cached=True, fp16=True),
]

def ms():
    return time.perf_counter_ns() / 1_000_000

def images_from_bytes(content):
    with Image.open(io.BytesIO(content)) as image:
        return image.convert('RGB')

def resize(image, variant, box):
    if variant.crop:
        cx, cy, width, height = box
        half_w, half_h = width*variant.crop/2, height*variant.crop/2
        x1, x2 = max(0, int(cx-half_w)), min(image.width, int(np.ceil(cx+half_w)))
        y1, y2 = max(0, int(cy-half_h)), min(image.height, int(np.ceil(cy+half_h)))
        if x1 >= x2 or y1 >= y2:
            raise ValueError(f'Empty crop: {box}')
        image = image.crop((x1, y1, x2, y2))
    return image.resize((variant.width, variant.height), Image.Resampling.BICUBIC)

def prep_key(v):
    return (v.width, v.height, v.crop, v.latest, v.frames)

def frame_indices(v):
    return range(16-v.frames, 16) if v.latest else range(v.frames)

def prepare(data, variants):
    """Build small CPU uint8 inputs, sharing decode work across variants."""
    specs = {prep_key(v): v for v in variants}
    result = {key: [] for key in specs}
    metadata = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index in range(110):
            seq = data.data.iloc[index]
            paths = seq.imagefolderpath
            boxes = seq.bounding_box
            indices = sorted({i for v in specs.values() for i in frame_indices(v)})
            decoded = dict(zip(indices, pool.map(lambda i: images_from_bytes(Path(paths[i]).read_bytes()), indices)))
            # CPU preprocess and memory allocation are outside all forward timings.
            for key, variant in specs.items():
                vals = [np.array(resize(decoded[i], variant, boxes[i])) for i in frame_indices(variant)]
                result[key].append(np.stack(vals))
            row = data[index]
            metadata.append({k: row[k][None] for k in
                             ('speed', 'pos', 'ped_attribute', 'ped_behavior', 'scene_attribute', 'optical')})
    return result, metadata

def model_for(cfg, variant):
    torch.manual_seed(0)
    cfg = {**cfg, 'output': variant.output}
    if variant.key not in ('baseline', 'out30', 'out45'):
        cfg.update(image_latency_variant=variant.architecture, image_latency_latest=variant.latest,
                   image_latency_frames=variant.frames, image_latency_fp16=variant.fp16)
    network = c.model(cfg).eval()
    return network.half() if variant.fp16 else network

def inputs_for(cpu, frames, variant):
    dtype = torch.float16 if variant.fp16 else torch.float32
    # Already selected frames, but latest slicing remains enabled for direct full-window callers.
    image = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous().to('cuda', dtype=dtype).div_(255)[None]
    return {**{k: v.to('cuda', dtype=dtype) for k,v in cpu.items()}, 'image': image}

def check_output(output, variant):
    shapes = [(), (1, variant.output, 4), (1, variant.output, 2), (1,)]
    assert len(output) == len(shapes)
    for value, shape in zip(output, shapes):
        assert tuple(value.shape) == shape and torch.isfinite(value).all(), (variant.key, value.shape, shape)
    expected = torch.float16 if variant.fp16 else torch.float32
    assert output[1].dtype == output[2].dtype == expected, (output[1].dtype, output[2].dtype)

def forward_ms(model, inputs):
    torch.cuda.synchronize()
    start = ms()
    output = c.forward(model, inputs)
    torch.cuda.synchronize()
    return ms() - start, output

class Regions:
    NAMES = ('trajectory_speed_encoding', 'LCF', 'image_branch', 'other_pre_decoder',
             'trajectory_decoder', 'crossing_decoder', 'other_post_decoder', 'end')

    def __init__(self, model):
        self.events = {key: torch.cuda.Event(enable_timing=True)
                       for key in (*self.NAMES, 'image_core_start', 'image_core_end')}
        self.model = model

    def record(self, name):
        self.events[name].record()

    def measure(self, inputs):
        self.model.latency_regions = self.record
        before = self.model.clstm.register_forward_pre_hook(lambda *_: self.record('image_core_start'))
        after = self.model.clstm.register_forward_hook(lambda *_: self.record('image_core_end'))
        try:
            torch.cuda.synchronize()
            start = ms()
            output = c.forward(self.model, inputs)
            self.record('end')
            torch.cuda.synchronize()
            wall = ms() - start
        finally:
            before.remove()
            after.remove()
            self.model.latency_regions = None
        by_name = {f'{key}_ms': self.events[key].elapsed_time(self.events[next_key])
                   for key, next_key in zip(self.NAMES, self.NAMES[1:])}
        core = self.events['image_core_start'].elapsed_time(self.events['image_core_end'])
        component_sum = sum(by_name.values())
        assert core <= by_name['image_branch_ms'] + .1
        by_name.update(image_core_ms=core,
                       image_pre_post_ms=by_name['image_branch_ms']-core,
                       profiled_wall_ms=wall, profiled_device_span_ms=component_sum,
                       wall_outside_regions_ms=wall-component_sum)
        return output, by_name

def macs(model, inputs):
    """Count convolution, linear and recurrent matrix multiplies only."""
    total = 0
    def hook(layer, args, out):
        nonlocal total
        if isinstance(layer, nn.Conv2d):
            total += out.numel() * (layer.in_channels // layer.groups) * int(np.prod(layer.kernel_size))
        elif isinstance(layer, nn.Linear):
            total += out.numel() * layer.in_features
        elif isinstance(layer, (nn.LSTM, nn.GRU)):
            batch, steps = args[0].shape[:2]
            if not layer.batch_first:
                batch, steps = steps, batch
            gates = 4 if isinstance(layer, nn.LSTM) else 3
            for i in range(layer.num_layers):
                dim = layer.input_size if i == 0 else layer.hidden_size
                total += batch * steps * gates * layer.hidden_size * (dim + layer.hidden_size)
        elif isinstance(layer, nn.LSTMCell):
            total += args[0].shape[0] * 4 * layer.hidden_size * (layer.input_size + layer.hidden_size)
    handles = [module.register_forward_hook(hook) for module in model.modules()
               if isinstance(module, (nn.Conv2d, nn.Linear, nn.LSTM, nn.GRU, nn.LSTMCell))]
    try:
        c.forward(model, inputs)
        torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()
    return total

def activate_cache(model, inputs, variant):
    if variant.cached:
        # Online cache entries were each produced by a single-frame CNN call.
        images = inputs['image']
        model.clstm.cached_prefix = torch.cat([
            model.clstm.encode(images[:, i:i+1]).detach()
            for i in range(images.shape[1] - 1)
        ], dim=1)

def warm(model, rows, frames, variant):
    values = []
    for step in range(70):
        index = step % 10
        inputs = inputs_for(rows[index], frames[index], variant)
        activate_cache(model, inputs, variant)
        elapsed, output = forward_ms(model, inputs)
        check_output(output, variant)
        values.append(elapsed)
        if step >= 24 and (step + 1) % 5 == 0:
            previous, newest = statistics.median(values[-20:-10]), statistics.median(values[-10:])
            if abs(newest - previous) / max(newest, previous) < .12:
                return values, True
    return values, False

def benchmark(cfg, variant, rows, frames):
    model = model_for(cfg, variant)
    timings, warm_stable = warm(model, rows, frames, variant)
    check = inputs_for(rows[0], frames[0], variant)
    activate_cache(model, check, variant)
    operations = macs(model, check)
    cache_check = None
    if variant.cached:
        images = check['image']
        cached = model.clstm(images)[1][0]
        model.clstm.cached_prefix = None
        batched = model.clstm(images)[1][0]
        serial_features = torch.cat([
            model.clstm.encode(images[:, i:i+1])
            for i in range(images.shape[1])
        ], dim=1)
        _, hidden = model.clstm.gru(serial_features)
        serial = hidden[-1, :, :, None, None]
        torch.testing.assert_close(cached, serial, rtol=.001, atol=.0002)
        cache_check = {'serial_max_abs_error': float((cached-serial).abs().max()),
                       'batch5_max_abs_difference': float((cached-batched).abs().max())}
    timeline = Regions(model)
    results = []
    for index in range(10, 110):
        inputs = inputs_for(rows[index], frames[index], variant)
        activate_cache(model, inputs, variant)
        wall, output = forward_ms(model, inputs)
        check_output(output, variant)
        _, by_name = timeline.measure(inputs)
        results.append(dict(variant=variant.key, series_index=index, ms=wall, **by_name))
        if index % 25 == 0:
            print(variant.key, index, '/ 109', flush=True)
    pd.DataFrame(results).to_csv(OUT / (variant.key + '_samples.csv'), index=False)
    return dict(**asdict(variant), params=sum(x.numel() for x in model.parameters()),
                MACs=operations, warmup_count=len(timings), warmup_stable=warm_stable,
                warmup_ms=timings, output_shapes_checked=100, cache_check=cache_check)

def pipeline(cfg, data, rows):
    """Time baseline camera-memory preprocessing and filesystem input separately."""
    variant = VARIANTS[0]
    model = model_for(cfg, variant)
    records = []
    formats = ('all16', 'consumed5')
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index in range(110):
            paths = [Path(x) for x in data.data.iloc[index].imagefolderpath]
            start = ms()
            contents = list(pool.map(Path.read_bytes, paths))
            disk = ms() - start
            start = ms()
            raw = list(pool.map(images_from_bytes, contents))
            decode = ms() - start
            order = formats if index % 2 == 0 else formats[::-1]
            for mode in order:
                frames = raw if mode == 'all16' else raw[:5]
                torch.cuda.synchronize()
                start = ms()
                resized = list(pool.map(lambda img: img.resize((240, 426), Image.Resampling.BICUBIC), frames))
                resized_at = ms()
                image_cpu = torch.stack(list(pool.map(TF.to_tensor, resized)))[None]
                tensor_at = ms()
                inputs = {**{k: v.to('cuda') for k,v in rows[index].items()}, 'image': image_cpu.to('cuda')}
                torch.cuda.synchronize()
                copied_at = ms()
                output = c.forward(model, inputs)
                torch.cuda.synchronize()
                finished = ms()
                check_output(output, variant)
                if index >= 10:
                    records.append(dict(series_index=index, mode=mode,
                                        disk_read_16_ms=disk, png_decode_16_ms=decode,
                                        resize_ms=resized_at-start, tensor_normalize_ms=tensor_at-resized_at,
                                        h2d_ms=copied_at-tensor_at, forward_ms=finished-copied_at,
                                        camera_memory_to_output_ms=finished-start))
            if index % 25 == 0:
                print('pipeline', index, '/ 109', flush=True)
    pd.DataFrame(records).to_csv(OUT / 'pipeline_samples.csv', index=False)

def main():
    assert json.loads((OUT/'baseline_gate.json').read_text())['passed']
    commit = c.setup()
    cfg = json.loads((c.OUT/'step4_jaad_noflow/jaad_corr_noflow_out15_s0_config.json').read_text())
    assert cfg['use_image'] and cfg['use_attribute'] and not cfg['use_opticalflow'] and cfg['output']==15
    data = c.data(cfg, images=False)
    assert len(data) == 616
    selected = set(sys.argv[1:])
    variants = [v for v in VARIANTS if not selected or v.key in selected]
    assert not selected or len(selected) == len(variants)
    print('PREPARING', flush=True)
    frames, rows = prepare(data, variants)
    mob = ROOT/'downloads/torch_hub/hub/checkpoints/mobilenet_v3_small-047dcff4.pth'
    checkpoint_hash = c.sha(mob)
    assert checkpoint_hash.startswith('047dcff4')
    results = dict(commit_id=commit, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                   mobilenet_sha256=checkpoint_hash, variants=[], errors=[])
    if selected:
        saved = json.loads((OUT/'run_metadata.json').read_text())
        assert saved['commit_id'] == commit
        results['variants'] = [v for v in saved['variants'] if v['key'] not in selected]
        results['errors'] = [e for e in saved['errors'] if e['variant'] not in selected]
    with torch.no_grad():
        for variant in variants:
            print('START', variant.key, flush=True)
            try:
                result = benchmark(cfg, variant, rows, frames[prep_key(variant)])
            except Exception as exc:
                traceback.print_exc()
                results['errors'].append({'variant':variant.key, 'error':str(exc)})
                c.atomic(OUT/'run_metadata.json', results)
                if variant.key == 'baseline':
                    raise
            else:
                results['variants'].append(result)
                order = {v.key:i for i,v in enumerate(VARIANTS)}
                results['variants'].sort(key=lambda v: order[v['key']])
                c.atomic(OUT/'run_metadata.json', results)
            torch.cuda.empty_cache()
        if not selected:
            pipeline(cfg, data, rows)
    print('BENCHMARK_COMPLETE', flush=True)

if __name__ == '__main__':
    main()
