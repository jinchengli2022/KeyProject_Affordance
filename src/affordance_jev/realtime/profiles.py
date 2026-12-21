"""Hardware-specific settings shared by the realtime service and the Python API."""
import json


def load_pipeline(path, profile, foreground="sam3", keep_warm=False):
    config = json.loads(path.read_text(encoding="utf-8"))
    if profile == "orin":
        config["sam3"].update(dtype="bfloat16", image_size=672, cuda_graph=True)
        config["acceleration"].update(parts_graph_size=768, parts_tf32=True)
        # Reduce fragmentation of overlapping proposals without reducing the
        # region limit. Score all remaining candidates in one Valen batch.
        config["partition"]["specificity_exponent"] = 0.25
        config["function_batch_size"] = "all"
        config["valen"].update(image_pixels=128**2)
    elif profile != "standard":
        raise ValueError(f"未知推理配置：{profile}")
    if foreground not in ("sam3", "yoloe"):
        raise ValueError(f"未知前景模型：{foreground}")
    config["foreground_selector"]["method"] = foreground
    if foreground == "yoloe":
        config["protocol"] = "realtime_rgb_yoloe_foreground_direct_role"
    if keep_warm:
        config[foreground]["keep_warm"] = True
    return config
