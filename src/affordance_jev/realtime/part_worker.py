"""Serve PartGLEE part candidates in the PartGLEE CUDA environment."""

import argparse
from pathlib import Path

from ..common import read
from .worker_service import serve


def main():
    import cv2
    import torch

    from ..segmentation.partglee import PartGLEE
    from ..segmentation.parts import parts

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    config, models = read(args.root / "pipeline.json"), read(args.root / "models.json")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    if config["acceleration"].get("parts_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True
    cv2.setNumThreads(config["acceleration"]["opencv_threads"])
    model = PartGLEE(
        models["partglee_root"],
        models["partglee_weights"],
        config["vocabulary"],
        args.root / "loads/partglee",
        clip_model=models["clip_model"],
    )
    model.options = config["acceleration"]
    serve(args.socket, "parts", lambda rgb, foreground: parts(model, rgb, foreground, config))


if __name__ == "__main__":
    main()
