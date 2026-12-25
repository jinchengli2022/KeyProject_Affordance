"""Resident, offline SAM 3 text segmentation worker for the realtime foreground."""
import math
import time

import numpy as np

from .foreground import prediction


def bottle_body(bottles, decisions, caps, scores):
    """Assign a cap only to the bottle containing a unique majority of its pixels."""
    body = np.zeros(bottles.shape[1:], dtype=bool)
    selected = {i for i, decision in enumerate(decisions) if decision["selected"]}
    matches = []
    removed = np.zeros_like(body)
    for cap, score in zip(caps, scores):
        if not selected or not cap.any():
            continue
        overlap = np.count_nonzero(bottles[:, cap], axis=1)
        i = int(overlap.argmax())
        if i not in selected or 2 * overlap[i] <= cap.sum() or np.count_nonzero(overlap == overlap[i]) != 1:
            continue
        body |= bottles[i]
        removed |= cap
        matches.append({"region_id": decisions[i]["region_id"], "score": float(score),
                        "overlap_pixels": int(overlap[i])})
    body &= ~removed
    if not selected:
        status = "no_bottle"
    elif not matches:
        status = "no_matching_cap"
    else:
        status = "ok" if body.any() else "empty_body"
    return body, {"status": status, "cap_count": len(caps), "matches": matches}


def validate_config(config):
    for key in ("threshold", "mask_threshold"):
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"sam3.{key} 必须为 0–1")
    if config["selection"] not in ("highest_score", "union"):
        raise ValueError("sam3.selection 需为 highest_score 或 union")
    if config["dtype"] not in ("float32", "float16", "bfloat16"):
        raise ValueError("sam3.dtype 需为 float32、float16 或 bfloat16")


def _single_level_features(features, positions):
    import torch

    # SAM 3 passes one FPN level to DETR. The decoder uses the grid dimensions
    # in torch.arange, so keep them on the host during CUDA graph capture.
    feature, = features
    position, = positions
    return (feature.flatten(2).transpose(1, 2), position.flatten(2).transpose(1, 2),
            torch.tensor([feature.shape[-2:]], device="cpu"))


class Sam3Foreground:
    def __init__(self, model_path, config):
        import torch
        from transformers import Sam3Config, Sam3Model, Sam3Processor

        validate_config(config)
        self.config = config
        self.model_path = str(model_path)
        self.processor = Sam3Processor.from_pretrained(model_path, local_files_only=True)
        model_config = Sam3Config.from_pretrained(model_path, local_files_only=True)
        if size := config.get("image_size"):
            # Set the global attention RoPE grid before creating the vision backbone.
            model_config.vision_config.backbone_config.image_size = size
            self.processor.image_processor.size = {"height": size, "width": size}
        self.model = Sam3Model.from_pretrained(
            model_path, config=model_config, local_files_only=True, dtype=getattr(torch, config["dtype"]),
        ).to("cuda").eval()
        self.graph = None
        self.prompt = None
        self.bottle_text = None
        self.bottle_graph = None
        if config.get("cuda_graph"):
            self.model.detr_encoder._prepare_multilevel_features = _single_level_features

    def _forward(self, pixels, text, mask):
        return self.model(pixel_values=pixels, text_embeds=text, attention_mask=mask)

    def _encode_text(self, prompt):
        tokens = self.processor(text=prompt, return_tensors="pt").to(device="cuda")
        text = self.model.get_text_features(
            input_ids=tokens.input_ids, attention_mask=tokens.attention_mask,
        ).pooler_output
        return text, tokens.attention_mask

    def _detections(self, outputs, shape, threshold=None):
        result = self.processor.post_process_instance_segmentation(
            outputs, threshold=self.config["threshold"] if threshold is None else threshold,
            mask_threshold=self.config["mask_threshold"],
            target_sizes=[shape],
        )[0]
        scores = result["scores"].float().cpu().numpy()
        # With zero detections the processor leaves the empty batch at decoder resolution.
        masks = result["masks"].cpu().numpy().astype(bool, copy=False).reshape(len(scores), *shape)
        return scores, masks, result["boxes"].float().cpu().numpy()

    def segment(self, pixels, prompt, shape, threshold=None):
        if prompt != self.prompt:
            self.text, self.attention_mask = self._encode_text(prompt)
            self.prompt = prompt
        if self.config.get("cuda_graph") and self.graph is None:
            from ..cuda_graph import CudaGraph
            self.graph = CudaGraph(self._forward, pixels, self.text, self.attention_mask)
        outputs = (self.graph or self._forward)(pixels, self.text, self.attention_mask)
        return self._detections(outputs, shape, threshold)

    def _bottle_forward(self, pixels):
        vision = self.model.get_vision_features(pixel_values=pixels)
        return tuple(self.model(vision_embeds=vision, text_embeds=text, attention_mask=mask)
                     for text, mask in self.bottle_text)

    def _bottle_grasp(self, pixels, shape, start):
        if self.bottle_text is None:
            self.bottle_text = (self._encode_text("bottle"), self._encode_text("bottle cap"))
        if self.config.get("cuda_graph") and self.bottle_graph is None:
            from ..cuda_graph import CudaGraph
            self.bottle_graph = CudaGraph(self._bottle_forward, pixels)
        whole, caps = (self.bottle_graph or self._bottle_forward)(pixels)
        scores, masks, boxes = self._detections(whole, shape)
        cap_scores, cap_masks, _ = self._detections(caps, shape)
        result = prediction("sam3", self.model_path, self.config, "bottle", False, start,
                            shape, scores, masks, boxes)
        result["body_mask"], result["bottle_body"] = bottle_body(masks, result["decisions"], cap_masks, cap_scores)
        result["requests"].append({**result["requests"][0], "text": "bottle cap", "selection": "match_bottle"})
        result["timing"]["seconds"] = time.perf_counter() - start
        return result

    def predict(self, rgb, object_name, direct_object=False, bottle_grasp=False, fridge_gap=False):
        import torch

        prompt = object_name.strip()
        if not prompt:
            raise ValueError("SAM3 物体名称不能为空")
        start = time.perf_counter()
        shape = (rgb.height, rgb.width)
        with torch.inference_mode():
            inputs = self.processor(images=rgb.convert("RGB"), return_tensors="pt")
            pixels = inputs.pixel_values.to(device="cuda", dtype=self.model.dtype)
            if bottle_grasp:
                return self._bottle_grasp(pixels, shape, start)
            config = {**self.config, "threshold": 0.45} if fridge_gap else self.config
            detections = self.segment(pixels, prompt, shape, config["threshold"])
        return prediction("sam3", self.model_path, config, prompt, direct_object, start, shape, *detections,
                          direct_selection="left_wrist_gap" if fridge_gap else "union")
