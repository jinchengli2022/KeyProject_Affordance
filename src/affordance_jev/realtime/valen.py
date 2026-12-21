import hashlib
import importlib
import time
from copy import deepcopy

import numpy as np
from PIL import ImageDraw


def memory_compiler(model):
    """Keep official tokenization/readouts; resolve image names to lossless PIL images."""
    base = model.make_compiler(execution="shared_state")

    class MemoryCompiler(type(base)):
        def _messages(self, state):
            messages = (
                [{"role": "user", "content": state}]
                if isinstance(state, str)
                else deepcopy(state["messages"])
            )
            media = []
            for message in messages:
                if message["role"] not in {"user", "assistant", "system"}:
                    raise ValueError("Unsupported state role")
                if isinstance(message["content"], str):
                    message["content"] = [{"type": "text", "text": message["content"]}]
                for item in message["content"]:
                    if item["type"] == "text":
                        if any(t in item["text"] for t in self.tokenizer.all_special_tokens):
                            raise ValueError("Reserved tokenizer control token")
                        continue
                    if item["type"] != "image_url":
                        raise ValueError("Memory adapter supports RGB images only")
                    name = item["image_url"]["url"]
                    image = self.images[name]
                    media.append(
                        {
                            "name": name,
                            "path": "memory/" + name,
                            "sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                            "type": "image_url",
                            "size_wh": list(image.size),
                        }
                    )
                    item.clear()
                    item.update(type="image", image=image)
            return messages, media

    result = MemoryCompiler(base.processor, ".", base.max_length, base.media_kwargs, execution="shared_state")
    result.images = {}
    return result


class Valen:
    def __init__(self, model_path, config):
        import torch
        from transformers import AutoModel

        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        self.torch = torch
        self.model = (
            AutoModel.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation=config["attn_implementation"],
            )
            .to("cuda")
            .eval()
        )
        if any(p.dtype != torch.float32 for p in self.model.head.parameters()):
            raise RuntimeError("Valen decision head must use FP32")
        self.compiler = memory_compiler(self.model)
        self.templates = None
        if pixels := config.get("image_pixels"):
            from .valen_language import LanguageGraph
            from .valen_vision import ValenVision

            self.compiler.media_kwargs["images_kwargs"]["size"] = {
                "shortest_edge": pixels, "longest_edge": pixels,
            }
            self.templates = {}
            self.vision = ValenVision(self.model.backbone.visual)
            self.model.backbone.get_image_features = self.vision
            decoder = self.model.backbone.language_model
            decoder.forward = LanguageGraph(decoder.forward)
        module = self.model.__class__.__module__.rsplit(".", 1)[0]
        self.answer = importlib.import_module(module + ".responses").answer

    def _compile(self, index, job):
        compiler = self.compiler
        compiler.images = job["images"]
        request = job["request"]
        if self.templates is None:
            return compiler.compile({"request": request})

        # The worker serializes calls. Each candidate has its own template.
        # Refresh all three images even when the prompt and patch grid match.
        cached = self.templates.get(index)
        if cached and cached[0] == request:
            state = cached[1]
            messages, media = compiler._messages(request["state"])
            images = [item["image"] for message in messages for item in message["content"]
                      if item["type"] == "image"]
            inputs = compiler.processor.image_processor(
                images=images, return_tensors="pt", **compiler.media_kwargs["images_kwargs"],
            )
            if self.torch.equal(inputs["image_grid_thw"], state.inputs["image_grid_thw"]):
                state.inputs["pixel_values"] = inputs["pixel_values"]
                state.media[:len(media)] = media
                return state

        state = compiler.compile({"request": request})
        self.templates[index] = request, state
        return state

    def run(self, jobs, batch_size=1):
        dynamic = batch_size == "all"
        if not dynamic and (type(batch_size) is not int or batch_size < 1):
            raise ValueError("batch_size must be a positive integer or 'all'")
        start = time.perf_counter()
        states, compile_seconds, forward_seconds = [], 0.0, 0.0
        for index, job in enumerate(jobs):
            tick = time.perf_counter()
            states.append(self._compile(index, job))
            compile_seconds += time.perf_counter() - tick
        effective_batch_size = max(1, len(states)) if dynamic else batch_size
        responses = []
        backbone_calls = []
        padded_tokens = []
        hook = self.model.backbone.register_forward_pre_hook(lambda module, args: backbone_calls.append(1))
        try:
            with self.torch.inference_mode():
                for offset in range(0, len(states), effective_batch_size):
                    group = states[offset : offset + effective_batch_size]
                    if self.templates is not None:
                        self.vision.media = [entry for state in group for entry in state.media
                                             if entry.get("type") == "image_url"]
                    tokens = max(state.inputs["input_ids"].shape[1] for state in group) * len(group)
                    padded_tokens.append(tokens)
                    self.torch.cuda.synchronize()
                    tick = time.perf_counter()
                    if effective_batch_size == 1:
                        logits = [self.model.forward_state(group[0])]
                    else:
                        # 'all' is explicitly one forward, without hidden microbatch splitting.
                        # If the whole group cannot fit in memory, report the error; do not
                        # silently turn this experiment into several model forwards.
                        limit = max(32768, tokens) if dynamic else 32768
                        logits = self.model.forward_state_batch(group, max_tokens=limit)
                    self.torch.cuda.synchronize()
                    forward_seconds += time.perf_counter() - tick
                    assert len(logits) == len(group)
                    for state, zs in zip(group, logits):
                        responses.append(
                            {
                                "answers": {
                                    q.qid: self.answer(q, z, 1.0) for q, z in zip(state.questions, zs)
                                },
                                "usage": {"input_tokens": state.logical_tokens, "output_tokens": 0},
                            }
                        )
        finally:
            hook.remove()
        if dynamic and len(backbone_calls) != int(bool(states)):
            raise RuntimeError(f"Dynamic batch required one forward, got {len(backbone_calls)}")
        return responses, {
            "compile_seconds": compile_seconds,
            "forward_seconds": forward_seconds,
            "seconds": time.perf_counter() - start,
            "requests": len(states),
            "requested_batch_size": batch_size,
            "effective_batch_size": effective_batch_size,
            "logical_tokens": [s.logical_tokens for s in states],
            "padded_tokens_per_batch": padded_tokens,
            "backbone_forward_calls": len(backbone_calls),
            "forward_batches": (len(states) + effective_batch_size - 1) // effective_batch_size,
        }


DOT_RADIUS = 3


def centroid(mask, crop):
    """Arithmetic mass centroid, without projecting it into the mask."""
    y, x = np.nonzero(mask)
    if not len(x):
        raise ValueError("Cannot compute the centroid of an empty mask")
    cx, cy = float(x.mean()), float(y.mean())
    px, py = int(np.floor(cx + 0.5)), int(np.floor(cy + 0.5))
    x0, y0, x1, y1 = crop
    if not (x0 <= px < x1 and y0 <= py < y1):
        raise ValueError("Candidate centroid is outside the predicted object crop")
    return {
        "xy_original": [cx, cy],
        "xy_crop": [cx - x0, cy - y0],
        "drawn_xy_original": [px, py],
        "drawn_xy_crop": [px - x0, py - y0],
        "inside_own_mask": bool(mask[py, px]),
        "pixels": len(x),
        "definition": "mean of all mask pixel x/y indices; nearest-pixel drawing; no projection",
    }


def point_image(rgb_crop, geometry):
    """One red point with a white rim; no region fill, outline, or numeric annotation."""
    image = rgb_crop.copy()
    x, y = geometry["drawn_xy_crop"]
    ImageDraw.Draw(image).ellipse(
        (x - DOT_RADIUS, y - DOT_RADIUS, x + DOT_RADIUS, y + DOT_RADIUS),
        fill=(255, 0, 0),
        outline=(255, 255, 255),
        width=1,
    )
    return image
