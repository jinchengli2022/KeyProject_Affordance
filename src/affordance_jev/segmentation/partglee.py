"""PartGLEE hierarchical part queries on the SAM 3 object crop."""

import importlib.util
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..common import write


class PartGLEE:
    def __init__(self, root, checkpoint, vocabulary, out, clip_model):
        root = Path(root).resolve(strict=True)
        checkpoint, out = Path(checkpoint).resolve(), Path(out).resolve()
        clip_model = Path(clip_model).resolve(strict=True)
        # Always import this checkout's source, not another installed Detectron2 fork.
        sys.path.insert(0, str(root))
        sys.path.insert(0, str(root / "projects/PartGLEE/partglee/models/pixel_decoder/ops"))
        import detectron2

        if not Path(detectron2.__file__).resolve().is_relative_to(root):
            raise RuntimeError("Another Detectron2 was imported before the bundled PartGLEE source")
        import detectron2.projects
        from detectron2.config import get_cfg
        from detectron2.data.transforms import ResizeShortestEdge
        from detectron2.modeling import build_model

        project = root / "projects/PartGLEE/partglee"
        name = "detectron2.projects.partglee"
        spec = importlib.util.spec_from_file_location(
            name, project / "__init__.py", submodule_search_locations=[str(project)]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        cfg = get_cfg()
        module.add_partglee_config(cfg)
        cfg.merge_from_file(str(root / "projects/PartGLEE/configs/Inference/Swin-L/paco.yaml"))
        cfg.MODEL.DEVICE = "cuda"
        cfg.MODEL.TEXT.LOCAL_MODEL_PATH = str(clip_model)
        self.model = build_model(cfg).eval()
        state = torch.load(checkpoint, map_location="cpu")
        state = state.get("model", state)
        loaded = self.model.load_state_dict(state, strict=False)
        missing = sorted(set(loaded.missing_keys) & set(dict(self.model.named_parameters())))
        import MultiScaleDeformableAttention

        write(
            out / "checkpoint_loading.json",
            {
                "checkpoint": str(checkpoint),
                "source_root": str(root),
                "deformable_attention_extension": MultiScaleDeformableAttention.__file__,
                "detectron2_source": detectron2.__file__,
                "clip_model": str(clip_model),
                "missing_parameters": missing,
                "missing_keys": loaded.missing_keys,
                "unexpected_keys": loaded.unexpected_keys,
            },
        )
        if missing:
            raise RuntimeError(f"PartGLEE checkpoint has missing parameters: {missing[:10]}")
        core = self.model.partglee
        core.test_topk_per_image = {**core.test_topk_per_image, "custom": 100}
        core.test_object_inst_num = {**core.test_object_inst_num, "custom": 50}
        core.test_part_inst_num = {**core.test_part_inst_num, "custom": 50}
        self.graphs = {}
        self.text_cache = None
        self.vocabulary = vocabulary
        self.labels = vocabulary["objects"] + vocabulary["parts"]
        self.resize = ResizeShortestEdge([cfg.INPUT.MIN_SIZE_TEST] * 2, cfg.INPUT.MAX_SIZE_TEST)

    def text_features(self):
        cache_enabled = self.options.get("cache_text", True)
        if self.text_cache is None or not cache_enabled:
            core = self.model.partglee
            assert core.text_encode_type == "clip_frozen" and not core.training
            tokens = core.tokenizer.batch_encode_plus(
                self.labels,
                max_length=core.cfg.MODEL.LANGUAGE_BACKBONE.MAX_QUERY_LEN,
                padding="max_length" if core.cfg.MODEL.LANGUAGE_BACKBONE.PAD_MAX else "longest",
                return_special_tokens_mask=True,
                return_tensors="pt",
                truncation=True,
            ).to("cuda")
            features = core.text_encoder(tokens["input_ids"], tokens["attention_mask"])["last_hidden_state"]
            features = features @ core.lang_projection
            aggregate = importlib.import_module(core.__class__.__module__).agg_lang_feat
            classes = aggregate(features, tokens["attention_mask"], pool_type="average")
            early = None
            if core.use_early_fusion:
                hidden = features.flatten(0, 1)[tokens["attention_mask"].flatten(0, 1) > 0].unsqueeze(0)
                early = {"hidden": hidden.float(), "masks": torch.ones_like(hidden[:, :, 0]) > 0}
            if cache_enabled:
                self.text_cache = (classes, early)
        else:
            classes, early = self.text_cache
        # VLFuse replaces early['hidden'] with image-conditioned language features.
        # Each forward must get a fresh container/tensors, never the cached state.
        return classes, ({key: value.clone() for key, value in early.items()} if early is not None else None)

    def _forward(self, tensor, profile=None):
        core = self.model.partglee
        nobj = len(self.vocabulary["objects"])
        classes, early = self.text_features()
        if profile is not None:
            torch.cuda.synchronize()
            tick = time.perf_counter()
        amp = self.options.get("backbone_amp")
        context = (
            torch.autocast("cuda", dtype={"fp16": torch.float16, "bf16": torch.bfloat16}[amp])
            if amp
            else nullcontext()
        )
        with context:
            features = core.backbone(tensor)
        if amp:
            features = {name: value.float() for name, value in features.items()}
        if profile is not None:
            torch.cuda.synchronize()
            profile["backbone_seconds"] = time.perf_counter() - tick
            tick = time.perf_counter()
        mask_features, _, multi_scale, _ = core.pixel_decoder.forward_features(
            features, masks=None, early_fusion=early
        )
        if profile is not None:
            torch.cuda.synchronize()
            profile["pixel_decoder_seconds"] = time.perf_counter() - tick
            tick = time.perf_counter()
        output = core.hierarchical_inference(
            self.labels, "custom", None, multi_scale, mask_features, {"class_embeddings": classes},
            slice(0, nobj), slice(nobj, len(self.labels)),
        )
        if profile is not None:
            torch.cuda.synchronize()
            profile["query_decoder_seconds"] = time.perf_counter() - tick
        return output["pred_logits"][0, 50:100, nobj:], output["pred_masks"][:, 50:100]

    @torch.inference_mode()
    def predict(self, rgb):
        from detectron2.data.transforms import ResizeShortestEdge

        torch.cuda.synchronize()
        start = time.perf_counter()
        profile = {}
        array = np.asarray(rgb)
        h, w = array.shape[:2]
        side = self.options.get("parts_graph_size")
        resize = self.resize
        if side:
            # Three fixed canvases with similar areas. Resize proportionally,
            # then remove the right/bottom padding before mapping masks back.
            square = round(side / (2**0.5 * 32)) * 32
            if h > w * 2**0.5:
                height, width = side, side // 2
            elif w > h * 2**0.5:
                height, width = side // 2, side
            else:
                height = width = square
            resize = ResizeShortestEdge([min(height, width)] * 2, max(height, width))
        elif "parts_short_edge" in self.options or "parts_max_edge" in self.options:
            short = self.options.get("parts_short_edge") or self.resize.short_edge_length[0]
            maximum = self.options.get("parts_max_edge", self.resize.max_size)
            resize = ResizeShortestEdge([int(short)] * 2, int(maximum))
        resized = resize.get_transform(array).apply_image(array)
        tensor = torch.as_tensor(resized.astype("float32").transpose(2, 0, 1))
        images = self.model.preprocess_image([{"image": tensor, "height": h, "width": w}], "custom")
        x = images.tensor
        if side:
            from ..cuda_graph import CudaGraph
            x = F.pad(x, (0, width - x.shape[-1], 0, height - x.shape[-2]))
            key = (height, width)
            if key not in self.graphs:
                self.graphs[key] = CudaGraph(self._forward, x)
            logits, masks = self.graphs[key](x)
            torch.cuda.synchronize()
            profile["graph_seconds"] = time.perf_counter() - start
        else:
            profile["prepare_seconds"] = time.perf_counter() - start
            logits, masks = self._forward(x, profile)
        tick = time.perf_counter()
        masks = F.interpolate(masks, size=x.shape[-2:], mode="bilinear", align_corners=False)
        ih, iw = images.image_sizes[0]
        masks = F.interpolate(masks[:, :, :ih, :iw], size=(h, w), mode="bilinear", align_corners=False)[0]
        binary = masks > 0
        scores, indices = logits.sigmoid().max(-1)
        quality = scores * (
            (masks.sigmoid() * binary).flatten(1).sum(-1) / binary.flatten(1).sum(-1).clamp_min(1)
        )
        result = (
            binary.cpu().numpy(),
            quality.cpu().tolist(),
            [self.vocabulary["parts"][i] for i in indices.cpu().tolist()],
        )
        torch.cuda.synchronize()
        profile["mask_resize_seconds"] = time.perf_counter() - tick
        self.last_profile = {
            **profile,
            "input_hw": list(x.shape[-2:]),
            "kind": "parts",
            "text_cache": self.options.get("cache_text", True),
        }
        return (*result, time.perf_counter() - start)
