"""Run the real resident workers on saved camera frames, including their IPC costs."""
import argparse
import csv
from pathlib import Path
from statistics import mean
from threading import Event

import numpy as np
from PIL import Image

from affordance_jev.realtime.__main__ import parse_args
from affordance_jev.realtime.backend import Backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, help="Directory of baseline masks")
    opts, extra = parser.parse_known_args()
    args, runtime = parse_args(["--realman-local", *extra])
    output = opts.output
    inputs = sorted(opts.frames.glob("*.jpg")) or sorted(opts.frames.glob("*/rgb.jpg"))
    images = [(p.parent.name if p.name == "rgb.jpg" else p.stem, Image.open(p).convert("RGB"))
              for p in inputs]
    backend = Backend(args, runtime.config, output / "logs", Event())
    try:
        backend.load(print)
        warm = backend.predict(images[0][1], runtime.settings)
        print(f"Cold prediction {warm['seconds']:.3f} s")
        rows = []
        for name, image in images:
            result = backend.predict(image, runtime.settings)
            mask = result["mask"]
            Image.fromarray(mask).save(output / f"{name}.png")
            iou = ""
            if opts.reference:
                base = np.asarray(Image.open(opts.reference / f"{name}.png"), dtype=bool)
                union = (base | mask).sum()
                iou = round(float((base & mask).sum() / union), 4) if union else 1.0
            calls = result["forward_calls"]
            row = dict(frame=name, **{stage + "_ms": round(result["timing"][stage] * 1000, 2)
                                     for stage in ("foreground", "parts", "functions")},
                       total_ms=round(result["seconds"] * 1000, 2), candidates=len(result["candidates"]),
                       foreground_model=args.foreground, foreground_calls=calls["foreground"], partglee_calls=calls["parts"],
                       valen_calls=calls["functions"], pixels=int(mask.sum()), iou=iou)
            print(row, flush=True)
            rows.append(row)
        with (output / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Mean throughput {1000 / mean(r['total_ms'] for r in rows):.3f} FPS")
    finally:
        backend.close()


if __name__ == "__main__":
    main()
