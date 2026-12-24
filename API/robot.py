"""One-argument client for the robot's resident camera and inference service."""
import base64
import http.client
import io
import json
import os
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .affordance import _points


def get_affordance(object: str) -> tuple[np.ndarray, np.ndarray]:
    """返回网页结果 RGB (H, W, 3) uint8 和区域实测点云 (N, 6) float32。

    每行依次为相机光学坐标 X、Y、Z（米）和原始 R、G、B（0–255）。
    """
    result = json.loads(_request(object, "application/json"))
    with Image.open(io.BytesIO(base64.b64decode(result["rgb"]["data"]))) as image:
        rgb = np.array(image.convert("RGB"))
    cloud = result["point_cloud"]
    points = np.frombuffer(base64.b64decode(cloud["data"]), dtype="<f4").reshape(cloud["shape"])
    return rgb, points.copy()


def get_affordance_details(object: str) -> dict:
    """保留原始 RGB-D、掩膜、计时和未去噪 XYZ 的旧版字典接口。"""
    frame = _snapshot(object)
    k = frame["intrinsics"] = frame["intrinsics"].astype(np.float32)
    frame["xyz"] = _points(frame["mask"], frame["depth"], k, frame["depth_scale"])
    return frame


def _request(object, accept):
    port = int(os.environ.get("AFFORDANCE_API_PORT", "8805"))
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request("POST", "/api/v1/affordance", json.dumps({"object": object}),
                     {"Content-Type": "application/json", "Accept": accept})
        response = conn.getresponse()
        if response.status != 200:
            message = json.load(response)["error"]
            if response.status == 400:
                raise ValueError(message)
            if response.status == 504:
                raise TimeoutError(message)
            raise RuntimeError(message)
        return response.read()
    except ConnectionRefusedError as exc:
        raise RuntimeError(f"机器人推理服务未监听 {port}，请先执行 "
                           "bash scripts/infer_realman_on_robot_optimized.sh start") from exc
    finally:
        conn.close()


def _snapshot(object):
    packet = _request(object, "application/zip")
    with ZipFile(io.BytesIO(packet)) as archive:
        def image(name):
            return Image.open(io.BytesIO(archive.read(name)))

        result = json.loads(archive.read("result.json"))
        rgb = np.array(image("rgb.jpg").convert("RGB"))
        depth = np.array(image("depth.png"), dtype=np.uint16)
        mask = np.array(image("mask.png"), dtype=bool)
        if depth.shape != rgb.shape[:2] or mask.shape != depth.shape:
            raise ValueError("RGB、深度和掩膜分辨率不一致")
        k = np.asarray(result["intrinsics"], dtype=np.float64).reshape(3, 3)
        return {
            **result, "intrinsics": k, "rgb": rgb, "depth": depth, "mask": mask,
            "overlay": image("overlay.jpg").convert("RGB"),
            "instance_masks": [np.array(image(path), dtype=bool) for path in archive.namelist()
                               if path.startswith("instances/")],
        }
