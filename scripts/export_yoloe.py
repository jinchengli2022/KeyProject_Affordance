"""Export a single, changeable text prompt for YOLOE-11 instance segmentation."""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLOE


class PromptedSegmenter(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.model = YOLOE(weights).model.eval()
        head = self.model.model[-1]
        head.nc = 1
        head.export = True
        head.format = "torchscript"

    def forward(self, rgb, embedding):
        # predict(tpe=...) applies the trained RepRTA projection to MobileCLIP.
        return self.model.predict(rgb, tpe=embedding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    net = PromptedSegmenter(args.weights).eval()
    image = torch.rand(1, 3, 640, 640)
    text = torch.randn(1, 1, 512)
    with torch.no_grad():
        net(image, text)  # materialize stride and anchor grids before tracing
        traced = torch.jit.trace(net, (image, text), check_trace=False)
        other = torch.randn_like(text)
        torch.testing.assert_close(traced(image, other), net(image, other))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        traced.save(str(args.output))


if __name__ == "__main__":
    main()
