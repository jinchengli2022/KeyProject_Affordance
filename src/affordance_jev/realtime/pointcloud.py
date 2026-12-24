"""Aligned RGB-D frames and measured camera-space points for the browser and robot API."""
import gzip
import io
import json
import struct

import numpy as np
from PIL import Image


INSTANCE_COLORS = [(18, 174, 249), (255, 149, 20), (80, 200, 115), (185, 100, 220)]


def aligned_info(meta):
    camera = meta["camera"]
    info, color = camera["depth_info"], camera["color_info"]
    width, height = info["width"], info["height"]
    k = info["k"]
    if (meta["depth_frame_id"] != meta["color_frame_id"] or k != color["k"]
            or (width, height) != (color["width"], color["height"])):
        raise ValueError("深度与彩色相机未对齐，无法生成彩色点云")
    return info


def project_points(mask, depth, intrinsics, depth_scale):
    # WebGL/PLY project with JS numbers and round once to float32 at the end.
    k = np.asarray(intrinsics, dtype=np.float64).reshape(3, 3)
    v, u = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    z = depth[v, u].astype(np.float64) * depth_scale
    x = (u - k[0, 2]) * z / k[0, 0]
    y = (v - k[1, 2]) * z / k[1, 1]
    return np.column_stack((x, y, z)).astype(np.float32)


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


def measured_cloud(item, camera):
    frame, prediction = item["frame"], item["prediction"]
    with Image.open(io.BytesIO(frame.depth_png)) as image:
        if image.size != item["image"].size:
            raise ValueError("RGB 与深度分辨率不一致")
        depth = np.asarray(image, dtype=np.uint16)
    labels = prediction["mask"].astype(np.uint8)
    for index, mask in enumerate(prediction.get("instance_masks", []), 1):
        labels[mask] = index
    k = camera["k"]
    keep = _measured_region(labels, depth, k[0])
    xyz = project_points(keep, depth, k, frame.metadata["depth_unit_m"])
    return np.column_stack((xyz, np.asarray(item["image"])[keep])).astype("<f4", copy=False)


def cloud_packet(frame, item=None):
    meta = frame.metadata
    info = aligned_info(meta)
    width, height, k = info["width"], info["height"], info["k"]
    with Image.open(io.BytesIO(frame.depth_png)) as image:
        if image.size != (width, height):
            raise ValueError("深度分辨率与标定不一致")
        depth = np.asarray(image, dtype="<u2").tobytes()

    labels = b""
    palette = []
    if item is not None:
        prediction = item["prediction"]
        if prediction["result_mode"].endswith("_direct"):
            ids = np.zeros((height, width), dtype=np.uint8)
            for index, mask in enumerate(prediction.get("instance_masks", []), 1):
                ids[mask] = index
            labels = ids.tobytes()
            palette = INSTANCE_COLORS
        else:
            labels = prediction["mask"].astype(np.uint8).tobytes()
            palette = [item["info"]["function_color_rgb"]]

    # One response binds calibration, depth, segmentation and RGB to the same frame.
    header = json.dumps({
        "sequence": frame.sequence, "width": width, "height": height,
        "fx": k[0], "fy": k[4], "cx": k[2], "cy": k[5],
        "scale": meta.get("depth_unit_m", 0.001), "palette": palette,
    }, separators=(",", ":")).encode()
    header += b" " * (len(header) % 2)  # Align the following Uint16Array.
    body = struct.pack("<I", len(header)) + header + depth + labels + frame.jpeg
    return gzip.compress(body, compresslevel=1)
