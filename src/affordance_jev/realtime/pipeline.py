"""Text-guided foreground, PartGLEE parts, Valen direct-role mask."""

import time

import numpy as np


def predict(backend, rgb, settings):
    started = time.perf_counter()
    timing = dict.fromkeys(("objects", "foreground", "parts", "functions"), 0.0)

    def call(stage, worker, **payload):
        tick = time.perf_counter()
        result = worker.call(cmd=stage, rgb=rgb, **payload)
        timing[stage] = time.perf_counter() - tick
        return result

    direct = settings.get("direct_object", False)
    source = backend.config["foreground_selector"]["method"]
    fg = call("foreground", getattr(backend, source), object_name=settings["object"], direct_object=direct)
    foreground = fg["foreground"]
    full_frame = [0, 0, rgb.width, rgb.height]
    common = {
        "foreground": foreground, "settings": settings, "error": None, "timing": timing,
        "regions": fg["regions"], "foreground_decisions": fg["decisions"],
    }
    if direct:
        return {
            **common, "result_mode": f"{source}_direct", "mask": foreground, "crop": full_frame,
            "instances": fg["instances"], "instance_masks": fg["instance_masks"],
            "requests": {"foreground": fg["requests"]}, "candidates": [], "function_decisions": [],
            "forward_calls": {"foreground": fg["timing"]["backbone_forward_calls"], "parts": 0, "functions": 0},
            "seconds": time.perf_counter() - started,
        }
    part = {"crop": full_frame, "candidates": []}
    result = {
        "mask": np.zeros_like(foreground),
        "decisions": [],
        "requests": [],
        "timing": {"backbone_forward_calls": 0},
        "evidence": 0.0,
    }
    if foreground.any():
        part = call("parts", backend.partglee, foreground=foreground)
        if part["candidates"]:
            result = call("functions", backend.valen, part=part, settings=settings)
    if (result["mask"] & ~foreground).any():
        raise RuntimeError("功能 mask 超出了物体前景")
    # Keep the recorded result format used by the realtime viewer and recordings.
    detail = {
        "foreground_ids": [d["region_id"] for d in fg["decisions"] if d["selected"]],
        "evidence": result["evidence"],
        "crop": part["crop"],
        "candidates": part["candidates"],
        "function_decisions": result["decisions"],
        "function_timing": result["timing"],
        "parts_seconds": timing["parts"],
        "functions_seconds": timing["functions"],
    }
    return {
        **common, "result_mode": "functional",
        "mask": result["mask"],
        "seconds": time.perf_counter() - started,
        "crop": part["crop"],
        "candidates": part["candidates"],
        "function_decisions": result["decisions"],
        "branch_selection": {
            "selected_branch": source,
            "expanded": False,
            "gate": None,
            "rule": f"{source.upper()} direct foreground; no functional reranking",
            "branches": {source: detail},
        },
        "requests": {
            "foreground": fg["requests"],
            "functions": result["requests"],
            "branches": {source: result["requests"]},
        },
        "forward_calls": {
            "foreground": fg["timing"]["backbone_forward_calls"],
            "parts": int(bool(foreground.any())),
            "functions": result["timing"]["backbone_forward_calls"],
        },
    }
