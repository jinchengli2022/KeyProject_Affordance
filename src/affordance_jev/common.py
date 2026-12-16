import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def bbox(mask):
    ys, xs = np.where(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None


def padded_bbox(mask, fraction):
    box = bbox(mask)
    if box is None:
        raise ValueError("Object foreground is empty")
    x0, y0, x1, y1 = box
    padding = max(1, round(max(x1 - x0, y1 - y0) * fraction))
    h, w = mask.shape
    return [max(0, x0-padding), max(0, y0-padding), min(w, x1+padding), min(h, y1+padding)]
