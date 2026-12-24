"""One-argument client for the robot's resident camera and inference service."""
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
    frame = _snapshot(object)
    labels = frame["mask"].astype(np.uint8)
    # Match the browser's instance numbering and overlap priority.
    for index, instance in enumerate(frame["instance_masks"], 1):
        labels[instance] = index
    k = frame["intrinsics"]
    keep = _measured_region(labels, frame["depth"], k[0, 0])
    xyz = _points(keep, frame["depth"], k, frame["depth_scale"])
    cloud = np.column_stack((xyz, frame["rgb"][keep]))
    return np.array(frame["overlay"]), cloud


def get_affordance_details(object: str) -> dict:
    """保留原始 RGB-D、掩膜、计时和未去噪 XYZ 的旧版字典接口。"""
    frame = _snapshot(object)
    k = frame["intrinsics"] = frame["intrinsics"].astype(np.float32)
    frame["xyz"] = _points(frame["mask"], frame["depth"], k, frame["depth_scale"])
    return frame


def _measured_region(labels, depth, fx):
    """Match cleanRegion in web/pointcloud.js, including its upper median for even counts."""
    valid = (labels != 0) & (depth != 0)
    if np.count_nonzero(valid) <= 1:
        return valid

    keep = np.zeros_like(valid)
    ids = np.pad(labels, 1)
    z = np.pad(depth.astype(np.int32), 1)
    for instance in np.unique(labels[valid]):
        v, u = np.nonzero(valid & (labels == instance))
        values = z[v + 1, u + 1]
        middle = values.size // 2
        median = np.partition(values, middle)[middle]
        deviation = np.abs(values - median)
        mad = np.partition(deviation, middle)[middle]
        limit = 3 * max(1.4826 * mad, median / fx)
        nearby = np.zeros(values.size, dtype=bool)
        for dy in range(3):
            for dx in range(3):
                if dy == dx == 1:
                    continue
                neighbor = z[v + dy, u + dx]
                nearby |= ((ids[v + dy, u + dx] == instance) & (neighbor != 0)
                           & (np.abs(neighbor - values) <= limit))
        keep[v, u] = (deviation <= limit) & nearby
    return keep


def _snapshot(object):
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
        k = np.asarray(result["intrinsics"], dtype=np.float64).reshape(3, 3)
        return {
            **result, "intrinsics": k, "rgb": rgb, "depth": depth, "mask": mask,
            "overlay": image("overlay.jpg").convert("RGB"),
            "instance_masks": [np.array(image(path), dtype=bool) for path in archive.namelist()
                               if path.startswith("instances/")],
        }
