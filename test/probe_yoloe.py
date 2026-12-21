"""Check YOLOE confidence and the door preset on saved frames. Run in the Valen environment."""
import argparse
import csv
from pathlib import Path

import torch
from PIL import Image

from affordance_jev.paths import PROJECT, realtime_paths
from affordance_jev.realtime.profiles import load_pipeline
from affordance_jev.realtime.sam3_worker import Sam3Foreground
from affordance_jev.realtime.yoloe import YoloeForeground
from compare_foregrounds import iou, labeled_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=PROJECT / "data")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    paths = realtime_paths()
    config = load_pipeline(paths["pipeline_config"], "orin", "yoloe")
    torch.set_num_threads(4)
    sam = Sam3Foreground(paths["sam3_model"], config["sam3"])
    yolo = YoloeForeground(paths["yoloe_model"], paths["clip_model"], config["yoloe"])
    frames = [(p.stem, Image.open(p).convert("RGB"))
              for p in sorted((args.data / "runs/20261217_orin_speed/frames").glob("*.jpg"))]
    rows = []
    for key, image in frames:
        prompt = "refrigerator door"
        ref = sam.predict(image, prompt, True)["instance_masks"]
        raw = yolo.predict(image, prompt)["regions"]
        result = yolo.predict(image, prompt, True)
        masks = result["instance_masks"]
        record = dict(key=key, sam=len(ref), raw=sum(r["area"] > 0 for r in raw), crop=len(masks),
                      calls=result["timing"]["backbone_forward_calls"], top_iou="", bottom_iou="", overlap="")
        if len(masks) == len(ref) == 2:
            record.update(top_iou=iou(masks[0], ref[0]), bottom_iou=iou(masks[1], ref[1]),
                          overlap=iou(masks[0], masks[1]))
        for source, parts in (("sam3", ref), ("yoloe", masks)):
            for i, mask in enumerate(parts):
                Image.fromarray(mask).save(args.output / f"{key}_{source}_{i}.png")
        print(record, flush=True)
        rows.append(record)
    write(args.output / "doors.csv", rows)

    # Single foreground call per query. At both operating points the highest-score
    # mask is selected. No confidence tuning of downstream functional predictions.
    yolo.config["threshold"] = 0.10
    rows = []

    def probe(key, image, obj, truth=None):
        result = yolo.predict(image, obj)
        score = max((d["score"] for d in result["decisions"] if d["selected"]), default=0)
        rows.append(dict(key=key, object=obj, score_at_least_point_one=round(score, 6),
                         at_010=int(score >= 0.10), at_025=int(score >= 0.25),
                         fg_iou_010=iou(result["foreground"], truth) if truth is not None else ""))

    for obj in ("microwave", "television", "cat", "dog", "giraffe"):
        for key, image in frames:
            probe(key, image, obj)
    for key, path, obj, truth, _ in labeled_frames(args.data):
        probe(key, Image.open(path).convert("RGB"), obj, truth)
    write(args.output / "threshold.csv", rows)


def write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
