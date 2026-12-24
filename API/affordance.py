"""Run the project's resident inference workers without a camera or web server."""

import logging
import os
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
from PIL import Image

from src.affordance_jev.paths import realtime_paths
from src.affordance_jev.realtime.backend import Backend
from src.affordance_jev.realtime.profiles import load_pipeline
from src.affordance_jev.realtime.prompts import load_defaults, validate_settings


def _read_image(value):
    if isinstance(value, (str, os.PathLike)):
        with Image.open(value) as image:
            return image.copy()
    return value if isinstance(value, Image.Image) else Image.fromarray(value)


def _points(mask, depth, intrinsics, depth_scale):
    # WebGL/PLY project with JS numbers and round once to float32 at the end.
    k = np.asarray(intrinsics, dtype=np.float64).reshape(3, 3)
    v, u = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    z = depth[v, u].astype(np.float64) * depth_scale
    x = (u - k[0, 2]) * z / k[0, 0]
    y = (v - k[1, 2]) * z / k[1, 1]
    return np.column_stack((x, y, z)).astype(np.float32)


class Affordance:
    """Use with a context manager to load the models once for multiple frames."""

    def __init__(self, *, profile="standard", foreground="sam3", keep_warm=False):
        paths = SimpleNamespace(**realtime_paths())
        config = load_pipeline(paths.pipeline_config, profile, foreground, keep_warm)
        self.prompts = load_defaults(paths.prompt_config, profile)["prompts"]
        self.color = np.array(config["visualization"]["function_color_rgb"])
        logs = paths.output / f"api-{uuid4().hex[:12]}" / "logs"
        self.backend = Backend(paths, config, logs, Event())

    def __enter__(self):
        try:
            self.backend.load(logging.getLogger(__name__).info)
        except BaseException:
            self.backend.close()
            raise
        return self

    def __exit__(self, *exc):
        self.backend.close()

    def predict(self, rgb, object_name, action="", *, depth=None, intrinsics=None,
                depth_scale=0.001, direct_object=False):
        """Return a 2D mask, RGB overlay, timings and optional measured XYZ in metres."""
        settings = validate_settings({
            "object": object_name, "action": action, "direct_object": direct_object,
            "definition": "", "prompts": self.prompts,
        })
        image = _read_image(rgb).convert("RGB")
        if (depth is None) != (intrinsics is None):
            raise ValueError("请同时传入已对齐的深度图和相机内参")
        if depth is not None:
            depth = np.asarray(depth if isinstance(depth, np.ndarray) else _read_image(depth))
            if depth.shape != (image.height, image.width):
                raise ValueError("深度图必须与 RGB 图像的尺寸一致")

        result = self.backend.predict(image, settings)
        mask = result["mask"]
        overlay = np.array(image)
        overlay[mask] = (overlay[mask] + self.color) // 2
        return {
            "mask": mask,
            "overlay": Image.fromarray(overlay),
            "xyz": None if depth is None else _points(mask, depth, intrinsics, depth_scale),
            "seconds": result["seconds"],
            "timing": result["timing"],
            "result_mode": result["result_mode"],
            "instance_masks": result.get("instance_masks", []),
        }


def infer(rgb, object_name, action="", *, profile="standard", foreground="sam3", **options):
    """Run one prediction, then release the model workers and GPU memory."""
    with Affordance(profile=profile, foreground=foreground) as model:
        return model.predict(rgb, object_name, action, **options)
