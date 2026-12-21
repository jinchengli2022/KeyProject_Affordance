"""Offline YOLOE-11 segmentation with one changeable MobileCLIP text prompt."""
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from tokenizers import Tokenizer
from torchvision.ops import box_convert, clip_boxes_to_image, nms

from ..cuda_graph import CudaGraph
from .foreground import prediction


class YoloeForeground:
    def __init__(self, model_path, clip_model, config):
        self.config = config
        self.model_path = str(model_path)
        self.model = torch.jit.load(str(model_path), map_location="cuda").eval().half()
        encoder = Path(model_path).with_name("mobileclip_blt.ts")
        self.encoder = torch.jit.load(str(encoder), map_location="cuda").eval()
        self.tokenizer = Tokenizer.from_file(str(Path(clip_model) / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=77)
        self.tokenizer.enable_padding(length=77, pad_id=0)
        self.graph = None
        self.text = lru_cache(maxsize=16)(self._text)
        cv2.setNumThreads(1)

    def _text(self, prompt):
        tokens = torch.tensor([self.tokenizer.encode(prompt).ids], device="cuda")
        return self.encoder(tokens).half().unsqueeze(0)

    def _segment(self, rgb, prompt):
        embedding = self.text(prompt)
        w, h = rgb.size
        scale = 640 / max(w, h)
        rw, rh = round(w * scale), round(h * scale)
        x0, y0 = (640 - rw) // 2, (640 - rh) // 2
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[y0:y0 + rh, x0:x0 + rw] = cv2.resize(np.asarray(rgb), (rw, rh))
        pixels = torch.from_numpy(canvas).cuda().permute(2, 0, 1)[None].contiguous().half().div_(255)
        if self.graph is None:
            self.graph = CudaGraph(self.model, pixels, embedding)
        raw, proto = self.graph(pixels, embedding)
        rows = raw[0].T.float()
        rows = rows[rows[:, 4] >= self.config["threshold"]]
        boxes = box_convert(rows[:, :4], "cxcywh", "xyxy")
        keep = nms(boxes, rows[:, 4], self.config["nms_iou"])
        rows = rows[keep]
        boxes = clip_boxes_to_image((boxes[keep] - boxes.new_tensor([x0, y0, x0, y0])) / scale, (h, w))
        # Remove letterboxing before mapping mask logits back to the original RGB.
        if len(rows):
            masks = (rows[:, 5:] @ proto[0].float().flatten(1)).view(-1, 160, 160)
            left, top = round(x0 / 4), round(y0 / 4)
            masks = masks[:, top:160 - round((640 - rh - y0) / 4), left:160 - round((640 - rw - x0) / 4)]
            masks = torch.nn.functional.interpolate(masks[None], (h, w), mode="bilinear", align_corners=False)[0]
            x = torch.arange(w, device="cuda")[None, None, :]
            y = torch.arange(h, device="cuda")[None, :, None]
            x1, y1, x2, y2 = boxes[:, :, None, None].unbind(1)
            masks = ((masks > 0) & (x >= x1) & (x < x2) & (y >= y1) & (y < y2)).cpu().numpy()
        else:
            masks = np.empty((0, h, w), dtype=bool)
        return rows[:, 4].cpu().numpy(), masks, boxes.cpu().numpy()

    def _parts(self, rgb, spec):
        # Detect every parent first. No fixed camera coordinates or assumed door count.
        _, _, boxes = self._segment(rgb, spec["parent"])
        detections, crops = [], []
        for box in boxes:
            a, b, c, d = map(round, box)
            dx, dy = round((c - a) * spec["padding"]), round((d - b) * spec["padding"])
            crop = (max(0, a - dx), max(0, b - dy), min(rgb.width, c + dx), min(rgb.height, d + dy))
            x, y, right, bottom = crop
            scores, masks, local_boxes = self._segment(rgb.crop(crop), spec["part"])
            full = np.zeros((len(scores), rgb.height, rgb.width), dtype=bool)
            full[:, y:bottom, x:right] = masks
            detections.append((scores, full, local_boxes + [x, y, x, y]))
            crops.append(crop)
        if not detections:
            return (np.empty(0), np.empty((0, rgb.height, rgb.width), bool), np.empty((0, 4))), crops
        return tuple(np.concatenate(items) for items in zip(*detections)), crops

    @torch.inference_mode()
    def predict(self, rgb, object_name, direct_object=False):
        start = time.perf_counter()
        prompt = object_name.strip()
        spec = self.config.get("direct_crops", {}).get(prompt.lower()) if direct_object else None
        if spec:
            detections, crops = self._parts(rgb, spec)
        else:
            detections = self._segment(rgb, prompt)
        result = prediction("yoloe", self.model_path, self.config, prompt, direct_object, start,
                            (rgb.height, rgb.width), *detections)
        if spec:
            result["requests"][0]["applied_crop"] = {**spec, "boxes": crops}
            result["timing"]["backbone_forward_calls"] = 1 + len(crops)
        return result
