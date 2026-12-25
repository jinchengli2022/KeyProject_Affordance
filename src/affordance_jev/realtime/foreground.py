"""Shared full-resolution instance selection for SAM 3 and YOLOE."""
import argparse
import time
from pathlib import Path

import numpy as np

from ..common import read, write
from .worker_service import serve


def left_wrist_gap(masks):
    """Check each seam where it passes above the jaws in the aligned left D405G view."""
    _, height, width = masks.shape
    # Measured on the 1280 × 720 left wrist image. Scale with the full frame.
    row = int(height * 324 / 720)
    center, radius = width * 683 / 1280, width * 70 / 1280
    checks = []
    for mask in masks:
        xs = np.flatnonzero(mask[row])
        x = float(np.median(xs)) if xs.size else None
        checks.append({"row": row, "median_x": x, "above_gripper": x is not None and abs(x - center) <= radius})
    return checks


def select_instances(scores, masks, boxes, shape, selection, source="sam3"):
    """Select original-resolution masks without partitioning overlapping instances."""
    scores = np.asarray(scores).reshape(-1)
    masks = np.asarray(masks, dtype=bool).reshape(len(scores), *shape)
    boxes = np.asarray(boxes).reshape(len(scores), 4)
    if not np.isfinite(scores).all() or not np.isfinite(boxes).all():
        raise ValueError("前景模型返回了非有限分数或边界框")
    if selection == "left_wrist_gap":
        checks = left_wrist_gap(masks)
        eligible = [i for i, check in enumerate(checks) if check["above_gripper"]]
    else:
        eligible = [i for i, mask in enumerate(masks) if mask.any()]
    if selection in ("highest_score", "left_wrist_gap"):
        selected = [max(eligible, key=lambda i: scores[i])] if eligible else []
    elif selection == "union":
        selected = eligible
    else:
        raise ValueError(f"未知前景选择方式：{selection}")
    foreground = np.zeros(shape, bool)
    for i in selected:
        foreground |= masks[i]
    regions = [{"id": i + 1, "score": float(score), "area": int(mask.sum()),
                "bbox_xyxy": boxes[i].tolist()} for i, (score, mask) in enumerate(zip(scores, masks))]
    decisions = [{"region_id": i + 1, "selected": i in selected, "score": float(score),
                  "source": source, "rule": selection} for i, score in enumerate(scores)]
    if selection == "left_wrist_gap":
        for decision, check in zip(decisions, checks):
            decision.update(check)
    return {"foreground": foreground, "regions": regions, "decisions": decisions}


def prediction(source, path, config, prompt, direct_object, start, shape, scores, masks, boxes, *,
               direct_selection="union"):
    selection = direct_selection if direct_object else config["selection"]
    selected = select_instances(scores, masks, boxes, shape, selection, source)
    if direct_object:
        instances = []
        for decision, score, mask, box in zip(selected["decisions"], scores, masks, boxes):
            if not decision["selected"]:
                continue
            y, x = np.nonzero(mask)
            instances.append((float(y.mean()), float(x.mean()), float(score), box.tolist(), mask))
        instances.sort(key=lambda entry: entry[:2])
        selected["instances"] = [
            {"id": i, "score": score, "bbox_xyxy": box, "centroid_xy": [cx, cy],
             "file": f"instance_{i:02d}.png"}
            for i, (cy, cx, score, box, _) in enumerate(instances, 1)
        ]
        selected["instance_masks"] = [entry[-1] for entry in instances]
    selected["requests"] = [{"model": source, "model_path": path, "text": prompt,
                             **config, "selection": selection}]
    selected["timing"] = {"backbone_forward_calls": 1, "seconds": time.perf_counter() - start}
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(42)
    config, models = read(args.root / "pipeline.json"), read(args.root / "models.json")
    started = time.perf_counter()
    source = config["foreground_selector"]["method"]
    path = models[f"{source}_model"]
    if source == "yoloe":
        from .yoloe import YoloeForeground
        model = YoloeForeground(path, models["clip_model"], config[source])
    else:
        from .sam3_worker import Sam3Foreground
        model = Sam3Foreground(path, config[source])
    write(args.root / "loads" / source / "ready.json", {
        "load_seconds": time.perf_counter() - started, "gpu": torch.cuda.get_device_name(),
        "model": path, "config": config[source],
    })
    on_idle = None
    if config[source].get("keep_warm"):
        on_idle = torch.empty(1, device="cuda").zero_
    serve(args.socket, "foreground", model.predict, on_idle=on_idle)


if __name__ == "__main__":
    main()
