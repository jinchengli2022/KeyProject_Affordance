"""Valen direct-role judgment on the RGB crop, numbered parts and centroid."""

import argparse
from pathlib import Path

import numpy as np

from ..common import read
from .valen import Valen, centroid, point_image
from .worker_service import serve


def function_request(settings, region_id):
    fields = {"object": settings["object"], "action": settings["action"], "region_id": region_id}
    prompts = settings["prompts"]
    content = [
        {"type": "text", "text": prompts["function_context"].format(**fields)},
        {"type": "image_url", "image_url": {"url": "rgb_crop.png"}},
        {"type": "image_url", "image_url": {"url": "numbered_crop.png"}},
        {"type": "text", "text": prompts["function_point"].format(**fields)},
        {"type": "image_url", "image_url": {"url": "centroid.png"}},
    ]
    return {
        "state": {"messages": [{"role": "user", "content": content}]},
        "questions": {
            "positive": {"type": "noul", "instructions": prompts["function_question"].format(**fields)}
        },
    }


def judge(model, config, rgb, part, settings):
    jobs = []
    crop = part["crop"]
    image = rgb.crop(crop)
    for region, mask in zip(part["candidates"], part["masks"]):
        jobs.append(
            {
                "request": function_request(settings, region["id"]),
                "images": {
                    "rgb_crop.png": image,
                    "numbered_crop.png": part["numbered_crop"],
                    "centroid.png": point_image(image, centroid(mask, crop)),
                },
            }
        )
    responses, timing = model.run(jobs, config["function_batch_size"])
    threshold = config["function_threshold"]
    prediction = np.zeros((rgb.height, rgb.width), bool)
    decisions = []
    for region, mask, response in zip(part["candidates"], part["masks"], responses):
        score = float(response["answers"]["positive"]["noul"])
        selected = score > threshold
        if selected:
            prediction |= mask
        decisions.append(
            {
                "region_id": region["id"],
                "selected": selected,
                "probability": score,
                "threshold": threshold,
                "rule": "native noul probability > threshold",
            }
        )
    return {
        "mask": prediction,
        "decisions": decisions,
        "requests": [job["request"] for job in jobs],
        "timing": timing,
        "evidence": max((d["probability"] for d in decisions), default=0.0),
    }


def main():
    import torch
    from functools import partial

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    config, models = read(args.root / "pipeline.json"), read(args.root / "models.json")
    model = Valen(models["valen_model"], config["valen"])
    serve(args.socket, "functions", partial(judge, model, config))


if __name__ == "__main__":
    main()
