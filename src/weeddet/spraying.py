"""Демонстрационное применение в ИИ-пайплайне: точечное опрыскивание.

Цепочка: камера -> детектор (ExG + Оцу + DSU, pipeline.detect) -> список
целей для форсунки -> исполнительный механизм. Здесь реализованы два шага
после детектора:
  1. spray_targets: цели в порядке движения машины вдоль кадра (сверху вниз
     по строкам, внутри строки слева направо);
  2. treated_share: какую долю кадра приходится обрабатывать при точечном
     опрыскивании (по рамкам объектов) вместо сплошного (100%).

Оценка доли по рамкам грубая сверху: рамка шире самого растения.
Сложность: spray_targets O(K log K), treated_share O(K·s + N), где K — число
объектов, s — средняя площадь рамки, N — число пикселей кадра.
"""

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from .objects import Obj


@dataclass(frozen=True)
class Target:
    order: int    # порядковый номер в маршруте (с 1)
    x: float      # центр цели: столбец, пиксели
    y: float      # центр цели: строка, пиксели
    area: int     # площадь объекта, пиксели


def spray_targets(objects: Sequence[Obj]) -> List[Target]:
    """Цели в порядке движения: по возрастанию y, при равенстве по x."""
    ordered = sorted(objects, key=lambda o: (o.cy, o.cx))
    return [Target(i, round(o.cx, 1), round(o.cy, 1), o.area) for i, o in enumerate(ordered, start=1)]


def treated_share(objects: Sequence[Obj], image_shape: Tuple[int, int]) -> float:
    """Доля кадра, покрытая рамками объектов (перекрытия рамок считаются один раз)."""
    h, w = image_shape
    canvas = np.zeros((h, w), dtype=bool)
    for o in objects:
        canvas[o.r0 : o.r1 + 1, o.c0 : o.c1 + 1] = True
    return float(canvas.sum()) / (h * w)
