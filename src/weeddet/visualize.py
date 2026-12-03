"""Визуализация: рамки и номера объектов поверх фото (здесь допустим Pillow)."""

from typing import Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .objects import Obj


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
