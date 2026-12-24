"""Compact aligned RGB-D frames for the browser's point cloud viewer."""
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
