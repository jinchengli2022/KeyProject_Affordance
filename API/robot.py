"""One-argument client for the robot's resident camera and inference service."""
import http.client
import io
import json
import os
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .affordance import _points


def get_affordance(object):
    """取调用后的首对头部 RGB-D，返回同帧掩膜、叠加图和相机系 XYZ（米）。"""
    port = int(os.environ.get("AFFORDANCE_WEB_PORT", "8804"))
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request("POST", "/api/affordance", json.dumps({"object": object}),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            message = json.load(response)["error"]
            if response.status == 400:
                raise ValueError(message)
            if response.status == 504:
                raise TimeoutError(message)
            raise RuntimeError(message)
        packet = response.read()
    except ConnectionRefusedError as exc:
        raise RuntimeError(f"机器人推理服务未监听 {port}，请先执行 "
                           "bash scripts/infer_realman_on_robot_optimized.sh start") from exc
    finally:
        conn.close()

    with ZipFile(io.BytesIO(packet)) as archive:
        def image(name):
            return Image.open(io.BytesIO(archive.read(name)))

        result = json.loads(archive.read("result.json"))
        rgb = np.array(image("rgb.jpg").convert("RGB"))
        depth = np.array(image("depth.png"), dtype=np.uint16)
        mask = np.array(image("mask.png"), dtype=bool)
        if depth.shape != rgb.shape[:2] or mask.shape != depth.shape:
            raise ValueError("RGB、深度和掩膜分辨率不一致")
        k = np.asarray(result["intrinsics"], dtype=np.float32).reshape(3, 3)
        return {
            **result, "intrinsics": k, "rgb": rgb, "depth": depth, "mask": mask,
            "overlay": image("overlay.jpg").convert("RGB"),
            "instance_masks": [np.array(image(path), dtype=bool) for path in archive.namelist()
                               if path.startswith("instances/")],
            "xyz": _points(mask, depth, k, result["depth_scale"]),
        }
