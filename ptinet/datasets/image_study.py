"""Deterministic preprocessing for opt-in full-data image controls."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def selected_indices(input_steps, skip, count, latest):
    indices = list(range(0, input_steps, skip))
    if not 0 < count <= len(indices):
        raise ValueError("Invalid number of observation frames")
    return indices[-count:] if latest else indices[:count]


def resize_image(image, size, crop=0, box=None):
    """Same center-based clipping and bicubic resize as the latency benchmark."""
    if crop:
        cx, cy, width, height = box
        half_w, half_h = width*crop/2, height*crop/2
        x1, x2 = max(0,int(cx-half_w)), min(image.width,int(np.ceil(cx+half_w)))
        y1, y2 = max(0,int(cy-half_h)), min(image.height,int(np.ceil(cy+half_h)))
        if x1 >= x2 or y1 >= y2:
            raise ValueError(f"Empty crop: {box}")
        image = image.crop((x1,y1,x2,y2))
    return image.resize(tuple(size),Image.Resampling.BICUBIC)


def view_path(cache, frame, size, crop=0, box=None):
    source = Path(frame)
    spec = f"{size[0]}x{size[1]}"
    key = source.stem
    if crop:
        fingerprint = hashlib.sha256(json.dumps([crop,*map(float,box)]).encode()).hexdigest()[:20]
        key = f"{key}_{fingerprint}"
        spec += "_crop"
    return Path(cache) / spec / source.parent.name / (key+".npy")


def preload_view(cache, frame, size, crop=0, box=None):
    path = view_path(cache,frame,size,crop,box)
    value = np.load(path,allow_pickle=False)
    if value.shape!=(size[1],size[0],3) or value.dtype!=np.uint8:
        raise ValueError(f"Invalid cached RGB view: {path}")
    return value
