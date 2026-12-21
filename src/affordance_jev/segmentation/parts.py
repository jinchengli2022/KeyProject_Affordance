import time

import numpy as np
from PIL import Image

from ..common import padded_bbox
from ..visualization import overlay
from .partition import partition


def fast_bbox(mask):
    rows = np.flatnonzero(mask.any(axis=1))
    if not len(rows):
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return [int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1]


def parts(model, rgb, foreground, config):
    start = time.perf_counter()
    if not foreground.any():
        return {
            "crop": [0, 0, rgb.width, rgb.height],
            "masks": [],
            "candidates": [],
            "raw_masks": np.zeros((0, rgb.height, rgb.width), bool),
            "raw_scores": [],
            "timing": {"model_seconds": 0.0, "seconds": time.perf_counter() - start},
        }
    crop = padded_bbox(foreground, config["foreground"]["crop_padding_fraction"])
    x0, y0, x1, y1 = crop
    image = rgb.crop(crop)
    arr = np.array(image)
    arr[~foreground[y0:y1, x0:x1]] = config["foreground"]["background_rgb"]
    input_crop = Image.fromarray(arr)
    raw, quality, _, forward = model.predict(input_crop)
    tick = time.perf_counter()
    local, sources, _ = partition(raw, quality, foreground[y0:y1, x0:x1], config["partition"])
    selected = []
    for small in local:
        mask = np.zeros(foreground.shape, bool)
        mask[y0:y1, x0:x1] = small
        selected.append(mask)
    partition_seconds = time.perf_counter() - tick
    candidates = [
        {"id": i, "raw_id": s, "area": int(m.sum()), "quality": float(quality[s]), "bbox_xyxy": fast_bbox(m)}
        for i, (m, s) in enumerate(zip(selected, sources), 1)
    ]
    numbered = overlay(image, local, label_size=max(12, min(22, rgb.width // 25)))
    return {
        "crop": crop,
        "masks": selected,
        "numbered_crop": numbered,
        "candidates": candidates,
        "timing": {
            "model_profile": model.last_profile,
            "model_seconds": forward,
            "partition_seconds": partition_seconds,
            "seconds": time.perf_counter() - start,
        },
    }
