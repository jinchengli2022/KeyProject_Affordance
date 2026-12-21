"""Reuse the Qwen image tower's execution graph across equally shaped crops."""
from functools import lru_cache

import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling

from ..cuda_graph import CudaGraph


class ValenVision:
    def __init__(self, visual):
        self.visual = visual
        self.media = ()
        self.graph = lru_cache(maxsize=4)(self._capture)

    def _capture(self, shape):
        visual = self.visual
        grid = torch.tensor([shape])
        position = visual.fast_pos_embed_interpolate(grid)
        rotary = visual.rot_pos_emb(grid)
        embedding = torch.cat((rotary, rotary), dim=-1)
        angles = embedding.cos(), embedding.sin()
        # SDPA splits by image. Keep its split lengths on the host for capture.
        boundaries = torch.tensor([0, position.shape[0]])

        def encode(pixels):
            hidden = visual.patch_embed(pixels) + position
            for block in visual.blocks:
                hidden = block(hidden, cu_seqlens=boundaries, position_embeddings=angles)
            return visual.merger(hidden)

        patch = visual.patch_embed.proj.weight
        example = patch.new_zeros(position.shape[0], patch[0].numel())
        return CudaGraph(encode, example)

    def __call__(self, pixel_values, image_grid_thw, **kwargs):
        pixels = pixel_values.to(self.visual.dtype)
        images = []
        start = 0
        # The RGB and numbered crops repeat across independent red-point queries.
        # Only share encodings inside this batch, with the same bytes and grid.
        features = {}
        for (t, h, w), media in zip(image_grid_thw.tolist(), self.media, strict=True):
            end = start + t * h * w
            key = (media["sha256"], tuple(media["size_wh"]), t, h, w)
            if key not in features:
                features[key] = self.graph((t, h, w))(pixels[start:end]).clone()
            images.append(features[key])
            start = end
        return BaseModelOutputWithPooling(pooler_output=images)
