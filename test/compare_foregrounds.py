"""Compare full on-device inference for camera replays and labeled turntable grasp tasks."""
import argparse
import csv
import json
from pathlib import Path
from threading import Event

import numpy as np
from PIL import Image

from affordance_jev.paths import PROJECT
from affordance_jev.realtime.__main__ import parse_args
from affordance_jev.realtime.backend import Backend


def iou(mask, reference):
    return round(float((mask & reference).sum() / (mask | reference).sum()), 5)


def labeled_frames(root):
    for path in sorted((root / "261205_gt_v2").glob("*/*/labels.json")):
        key = path.parent.parent.name
        label = json.loads(path.read_text())
        folder = root / "261205" / key
        obj = json.loads((folder / "affordances.json").read_text())["object"]
        parts = [(np.asarray(Image.open(path.parent / part["mask"]), bool), part["actions"])
                 for part in label["parts"]]
        truth = np.logical_or.reduce([m for m, _ in parts])
        grasp = np.logical_or.reduce([m for m, actions in parts if "grasp" in actions])
        yield key + "_" + path.parent.name, root / "261205" / label["image"], obj, truth, grasp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--raw-doors", action="store_true", help="Disable the two-pass YOLOE door preset")
    parser.add_argument("--data", type=Path, default=PROJECT / "data")
    opts, extra = parser.parse_known_args()
    args, runtime = parse_args(["--realman-local", "--profile", "orin", *extra])
    if opts.raw_doors and args.foreground == "yoloe":
        runtime.config["yoloe"].pop("direct_crops", None)
    output = opts.output
    backend = Backend(args, runtime.config, output / "logs", Event())
    frames = sorted((opts.data / "runs/20261217_orin_speed/frames").glob("*.jpg"))
    rows = []

    def run(key, path, obj, action, truth=None, grasp=None, warm=False):
        settings = dict(runtime.settings, object=obj, action=action, direct_object=not action)
        result = backend.predict(Image.open(path).convert("RGB"), settings)
        mask, fg = result["mask"], result["foreground"]
        prefix = output / key
        if not warm:
            Image.fromarray(mask).save(f"{prefix}.png")
            Image.fromarray(fg).save(f"{prefix}_fg.png")
        row = dict(model=args.foreground, key=key, object=obj, action=action, warmup=int(warm),
                   **{name + "_ms": round(1000 * result["timing"][name], 2)
                      for name in ("foreground", "parts", "functions")},
                   total_ms=round(1000 * result["seconds"], 2), candidates=len(result["candidates"]),
                   calls="/".join(str(n) for n in result["forward_calls"].values()),
                   instances=len(result.get("instances", [])), foreground_pixels=int(fg.sum()),
                   pixels=int(mask.sum()), fg_iou=iou(fg, truth) if truth is not None else "",
                   grasp_iou=iou(mask, grasp) if grasp is not None else "")
        row["grasp_intersection"] = int((mask & grasp).sum()) if grasp is not None else ""
        row["grasp_union"] = int((mask | grasp).sum()) if grasp is not None else ""
        rows.append(row)
        print(key, row["total_ms"], row["calls"], row["pixels"], row["grasp_iou"], flush=True)

    try:
        backend.load(print)
        run("first", frames[0], "bottle", "grasp", warm=True)
        for frame in frames:
            run(frame.stem, frame, "bottle", "grasp")
        for obj, action in [("cup", "grasp"), ("fridge", "open"), ("refrigerator door", ""),
                            ("giraffe", "grasp")]:
            for path in (frames[0], frames[-1]):
                run(f"{obj.replace(' ', '_')}_{path.stem}", path, obj, action)
        for key, path, obj, truth, grasp in labeled_frames(opts.data):
            run(key, path, obj, "grasp", truth, grasp)
        with (output / "comparison.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
