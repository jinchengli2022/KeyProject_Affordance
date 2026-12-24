"""Object presets and a single self-contained RGB-D inference response."""
import base64
import io
import json
from zipfile import ZipFile

from .pointcloud import aligned_info, measured_cloud
from .prompts import validate_settings


def object_settings(name, prompts):
    key = name.strip().lower().replace("_", " ") if isinstance(name, str) else ""
    if key in ("冰箱", "冰箱门", "fridge", "refrigerator", "refrigerator door"):
        target, action = "refrigerator door", ""
    elif key in ("杯子", "cup"):
        target, action = "cup", "grasp"
    elif key in ("牛奶瓶", "瓶子", "milk bottle", "bottle"):
        target, action = "bottle", "grasp"
    else:
        raise ValueError("object 仅支持冰箱、杯子、牛奶瓶（fridge、cup、bottle）")
    return validate_settings({"object": target, "action": action, "direct_object": not action,
                              "definition": "", "prompts": prompts})


def snapshot_result(item, requested_ns, *, details=False):
    frame, info = item["frame"], item["info"]
    meta = frame.metadata
    camera = aligned_info(meta)
    if item["image"].size != (camera["width"], camera["height"]):
        raise ValueError("RGB 分辨率与标定不一致")
    if not details:
        points = measured_cloud(item, camera)
        return {
            "success": True, "detected": bool(info["mask_pixels"]),
            "camera": meta["camera"].get("id", "head"), "sequence": frame.sequence,
            "object": info["object"], "action": info["action"], "result_mode": info["result_mode"],
            "inference_time": info["seconds"], "requested_ns": requested_ns,
            "color_stamp_ns": meta["color_stamp_ns"], "depth_stamp_ns": meta["depth_stamp_ns"],
            "rgb": {"encoding": "jpeg", "width": camera["width"], "height": camera["height"],
                    "data": base64.b64encode(item["overlay"]).decode("ascii")},
            "point_cloud": {"encoding": "float32_le", "shape": list(points.shape),
                            "fields": ["x", "y", "z", "r", "g", "b"], "unit": "m",
                            "frame_id": meta["color_frame_id"],
                            "data": base64.b64encode(points.tobytes()).decode("ascii")},
        }
    result = {key: info[key] for key in ("sequence", "object", "action", "seconds", "timing", "result_mode")}
    result.update(camera=meta["camera"].get("id", "head"), requested_ns=requested_ns, color_stamp_ns=meta["color_stamp_ns"],
                  depth_stamp_ns=meta["depth_stamp_ns"], frame_id=meta["color_frame_id"],
                  intrinsics=camera["k"], depth_scale=meta["depth_unit_m"])
    buf = io.BytesIO()
    # The image streams are already compressed. Keep each instance, even where masks overlap.
    with ZipFile(buf, "w") as archive:
        archive.writestr("result.json", json.dumps(result))
        archive.writestr("rgb.jpg", frame.jpeg)
        archive.writestr("depth.png", frame.depth_png)
        archive.writestr("mask.png", item["mask"])
        archive.writestr("overlay.jpg", item["overlay"])
        for index, mask in enumerate(item.get("instance_files", {}).values()):
            archive.writestr(f"instances/{index}.png", mask)
    return buf.getvalue()
