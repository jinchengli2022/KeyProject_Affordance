"""Resident, offline SAM 3 text segmentation worker for the realtime foreground."""
import argparse
import math
from pathlib import Path
import time

import numpy as np

from .worker_service import serve
from ..common import read, write


def validate_config(config):
    for key in ("threshold", "mask_threshold"):
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"sam3.{key} 必须为 0–1")
    if config["selection"] not in ("highest_score", "union"):
        raise ValueError("sam3.selection 需为 highest_score 或 union")
    if config["dtype"] not in ("float32", "float16", "bfloat16"):
        raise ValueError("sam3.dtype 需为 float32、float16 或 bfloat16")


def select_instances(scores, masks, boxes, shape, selection):
    """Select original-resolution masks without partitioning overlapping instances."""
    scores = np.asarray(scores).reshape(-1)
    masks = np.asarray(masks, dtype=bool).reshape(len(scores), *shape)
    boxes = np.asarray(boxes).reshape(len(scores), 4)
    if not np.isfinite(scores).all() or not np.isfinite(boxes).all():
        raise ValueError("SAM3 返回了非有限分数或边界框")
    eligible = [i for i, mask in enumerate(masks) if mask.any()]
    if selection == "highest_score":
        selected = [max(eligible, key=lambda i: scores[i])] if eligible else []
    elif selection == "union":
        selected = eligible
    else:
        raise ValueError(f"未知 SAM3 前景选择方式：{selection}")
    foreground = np.zeros(shape, bool)
    for i in selected:
        foreground |= masks[i]
    regions = [{"id": i + 1, "score": float(score), "area": int(mask.sum()),
                "bbox_xyxy": boxes[i].tolist()} for i, (score, mask) in enumerate(zip(scores, masks))]
    decisions = [{"region_id": i + 1, "selected": i in selected, "score": float(score),
                  "source": "sam3", "rule": selection} for i, score in enumerate(scores)]
    return {"foreground": foreground, "regions": regions, "decisions": decisions}


class Sam3Foreground:
    def __init__(self, model_path, config):
        import torch
        from transformers import Sam3Model, Sam3Processor

        validate_config(config)
        self.config = config
        self.model_path = str(model_path)
        self.processor = Sam3Processor.from_pretrained(model_path, local_files_only=True)
        self.model = Sam3Model.from_pretrained(
            model_path, local_files_only=True, dtype=getattr(torch, config["dtype"]),
        ).to("cuda").eval()

    def segment(self, vision, prompt, shape):
        tokens = self.processor(text=prompt, return_tensors="pt").to(device="cuda")
        outputs = self.model(vision_embeds=vision, input_ids=tokens.input_ids, attention_mask=tokens.attention_mask)
        result = self.processor.post_process_instance_segmentation(
            outputs, threshold=self.config["threshold"], mask_threshold=self.config["mask_threshold"],
            target_sizes=[shape],
        )[0]
        return (result["scores"].float().cpu().numpy(), result["masks"].cpu().numpy().astype(bool, copy=False),
                result["boxes"].float().cpu().numpy())

    def predict(self, rgb, object_name, direct_object=False):
        import torch

        prompt = object_name.strip()
        if not prompt:
            raise ValueError("SAM3 物体名称不能为空")
        start = time.perf_counter()
        shape = (rgb.height, rgb.width)
        with torch.inference_mode():
            inputs = self.processor(images=rgb.convert("RGB"), return_tensors="pt")
            vision = self.model.get_vision_features(inputs.pixel_values.to(device="cuda", dtype=self.model.dtype))
            detections = self.segment(vision, prompt, shape)
            selection = "union" if direct_object else self.config["selection"]
            selected = select_instances(*detections, shape, selection)
            if direct_object:
                scores, masks, boxes = detections
                instances = []
                for score, mask, box in zip(scores, masks, boxes):
                    y, x = np.nonzero(mask)
                    if y.size:
                        instances.append((float(y.mean()), float(x.mean()), float(score), box.tolist(), mask))
                instances.sort(key=lambda entry: entry[:2])
                selected["instances"] = [
                    {"id": i, "score": score, "bbox_xyxy": box, "centroid_xy": [cx, cy],
                     "file": f"instance_{i:02d}.png"}
                    for i, (cy, cx, score, box, _) in enumerate(instances, 1)
                ]
                selected["instance_masks"] = [entry[-1] for entry in instances]
        selected["requests"] = [{"model": "sam3", "model_path": self.model_path, "text": prompt,
                                 **self.config, "selection": selection}]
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
    model = Sam3Foreground(models["sam3_model"], config["sam3"])
    write(args.root / "loads/sam3/ready.json", {
        "load_seconds": time.perf_counter() - started, "gpu": torch.cuda.get_device_name(),
        "model": models["sam3_model"], "config": config["sam3"],
    })
    serve(args.socket, "foreground", model.predict)


if __name__ == "__main__":
    main()
