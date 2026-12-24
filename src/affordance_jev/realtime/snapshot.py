"""Object presets and a single self-contained RGB-D inference response."""
import base64
import io
import json
from zipfile import ZipFile

from .pointcloud import aligned_info, measured_cloud
from .prompts import validate_settings


ROUTES = {
    "fridge": ("left_wrist", "dark vertical gap on white surface", ""),
    "bottle": ("left_wrist", "bottle", "grasp"),
    "cup": ("right_wrist", "cup", "grasp"),
}


def object_settings(name, prompts):
    key = name.strip().lower().replace("_", " ") if isinstance(name, str) else ""
    if key in ("冰箱", "冰箱门", "冰箱门缝", "refrigerator", "refrigerator door",
               "fridge gap", "vertical gap", ROUTES["fridge"][1]):
        key = "fridge"
    elif key in ("水杯", "杯子", "water cup"):
        key = "cup"
    elif key in ("牛奶瓶", "瓶子", "milk bottle"):
        key = "bottle"
    if key not in ROUTES:
        raise ValueError("object 仅支持冰箱、牛奶瓶、水杯（fridge、bottle、cup）")
    camera, target, action = ROUTES[key]
    settings = validate_settings({"object": target, "action": action, "direct_object": not action,
                                  "definition": "", "prompts": prompts})
    return camera, settings


def snapshot_result(item, requested_ns, *, details=False):
    frame, info = item["frame"], item["info"]
    meta = frame.metadata
    camera = aligned_info(meta)
    if item["image"].size != (camera["width"], camera["height"]):
        raise ValueError("RGB 分辨率与标定不一致")
    request = {"requested_object": info.get("requested_object"), "history_key": item.get("history_key"),
               "camera": meta["camera"].get("id"), "sequence": frame.sequence, "requested_ns": requested_ns,
               "color_stamp_ns": meta["color_stamp_ns"], "depth_stamp_ns": meta["depth_stamp_ns"]}
    if not details:
        points = measured_cloud(item, camera)
        return {
            "success": True, "detected": bool(info["mask_pixels"]),
            **request,
            "object": info["object"], "action": info["action"], "result_mode": info["result_mode"],
            "inference_time": info["seconds"],
            "rgb": {"encoding": "jpeg", "width": camera["width"], "height": camera["height"],
                    "data": base64.b64encode(item["overlay"]).decode("ascii")},
            "point_cloud": {"encoding": "float32_le", "shape": list(points.shape),
                            "fields": ["x", "y", "z", "r", "g", "b"], "unit": "m",
                            "frame_id": meta["color_frame_id"],
                            "data": base64.b64encode(points.tobytes()).decode("ascii")},
        }
    result = {key: info[key] for key in ("sequence", "object", "action", "seconds", "timing", "result_mode")}
    result.update(request, frame_id=meta["color_frame_id"],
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
