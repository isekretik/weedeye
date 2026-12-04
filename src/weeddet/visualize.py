"""Визуализация: рамки и номера объектов поверх фото (здесь допустим Pillow)."""

from typing import Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .objects import Obj


def draw_targets(
    img_rgb: np.ndarray,
    targets: Sequence,
    color: Tuple[int, int, int] = (255, 0, 0),
    radius: int = 14,
) -> np.ndarray:
    """Вернуть копию снимка с метками целей: круг с крестом и номером маршрута."""
    im = Image.fromarray(img_rgb.copy())
    d = ImageDraw.Draw(im)
    for t in targets:
        x, y = t.x, t.y
        d.ellipse([x - radius, y - radius, x + radius, y + radius], outline=color, width=3)
        d.line([x - radius - 6, y, x + radius + 6, y], fill=color, width=2)
        d.line([x, y - radius - 6, x, y + radius + 6], fill=color, width=2)
        d.text((x + radius + 4, y - radius - 4), str(t.order), fill=(255, 255, 0))
    return np.asarray(im)


def draw_boxes(
    img_rgb: np.ndarray,
    objects: Sequence[Obj],
    color: Tuple[int, int, int] = (255, 0, 0),
    width: int = 3,
    numbers: bool = True,
) -> np.ndarray:
    """Вернуть копию снимка с рамками (и номерами) объектов."""
    im = Image.fromarray(img_rgb.copy())
    d = ImageDraw.Draw(im)
    for o in objects:
        d.rectangle([o.c0, o.r0, o.c1, o.r1], outline=color, width=width)
        if numbers:
            tx, ty = o.c0 + 3, max(o.r0 - 14, 0)
            d.rectangle([tx - 2, ty - 1, tx + 8 * len(str(o.label)) + 2, ty + 12], fill=color)
            d.text((tx, ty), str(o.label), fill=(255, 255, 255))
    return np.asarray(im)
