import colorsys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size=18):
    path = Path(__file__).resolve().parent / "assets/DejaVuSans.ttf"
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def overlay(rgb, masks, colors=None, labels=None, fill_alpha=0.45, label_size=None):
    if not 0 <= fill_alpha <= 1:
        raise ValueError("fill_alpha must be between zero and one")
    canvas = np.array(rgb).copy()
    for i, mask in enumerate(masks):
        color = colors[i] if colors is not None else np.array(colorsys.hsv_to_rgb(((i+1)*.618) % 1, .72, .95)) * 255
        canvas[mask] = canvas[mask] * (1 - fill_alpha) + np.asarray(color) * fill_alpha
        edge = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        canvas[edge] = color
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    for i, mask in enumerate(masks):
        if not mask.any():
            continue
        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(dist.argmax(), dist.shape)
        label = labels[i] if labels is not None else str(i+1)
        draw.text((x, y), label, font=font(label_size or max(12, min(22, image.width//25))), anchor="mm",
                  fill="white", stroke_width=2, stroke_fill="black")
    return image
