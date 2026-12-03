"""Объекты (связные компоненты) и их признаки: площадь, центроид, рамка.

Признаки считаются собственным проходом по пикселям маски с накоплением в
списках (без regionprops и подобных готовых функций):
    area  — число пикселей компонента;
    centroid — среднее координат (строка, столбец);
    bbox  — минимальный охватывающий прямоугольник.

Сложность: O(F) по времени, где F — число «живых» пикселей маски
(F <= N = H*W), и O(K) дополнительной памяти, где K — число компонент.
NumPy здесь нужен только чтобы достать координаты ненулевых пикселей.
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class Obj:
    label: int      # номер компоненты в массиве меток (1..K)
    area: int       # площадь в пикселях
    cy: float       # центроид: строка
    cx: float       # центроид: столбец
    r0: int         # рамка: минимальная строка (включительно)
    c0: int         # рамка: минимальный столбец (включительно)
    r1: int         # рамка: максимальная строка (включительно)
    c1: int         # рамка: максимальный столбец (включительно)

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return (self.r0, self.c0, self.r1, self.c1)


def extract_objects(labels: np.ndarray, n: int) -> List[Obj]:
    """Признаки всех n компонент массива меток (0 = фон). Порядок по возрастанию метки."""
    h, w = labels.shape
    area = [0] * (n + 1)
    sum_r = [0] * (n + 1)
    sum_c = [0] * (n + 1)
    min_r = [h] * (n + 1)
    min_c = [w] * (n + 1)
    max_r = [-1] * (n + 1)
    max_c = [-1] * (n + 1)

    rows, cols = np.nonzero(labels)
    labs = labels[rows, cols].tolist()
    for r, c, k in zip(rows.tolist(), cols.tolist(), labs):
        area[k] += 1
        sum_r[k] += r
        sum_c[k] += c
        if r < min_r[k]:
            min_r[k] = r
        if r > max_r[k]:
            max_r[k] = r
        if c < min_c[k]:
            min_c[k] = c
        if c > max_c[k]:
            max_c[k] = c

    return [
        Obj(k, area[k], sum_r[k] / area[k], sum_c[k] / area[k], min_r[k], min_c[k], max_r[k], max_c[k])
        for k in range(1, n + 1)
        if area[k] > 0
    ]


def filter_by_area(objects: Sequence[Obj], min_area: int) -> List[Obj]:
    """Оставить объекты с площадью не меньше min_area (убирает шум)."""
    return [o for o in objects if o.area >= min_area]


def relabel(labels: np.ndarray, kept: Sequence[Obj]) -> Tuple[np.ndarray, List[Obj]]:
    """Оставить в массиве меток только объекты kept и перенумеровать их 1..K.

    Возвращает (новые метки, объекты с новыми номерами).
    """
    lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    new_objs = []
    for new, o in enumerate(kept, start=1):
        lut[o.label] = new
        new_objs.append(Obj(new, o.area, o.cy, o.cx, o.r0, o.c0, o.r1, o.c1))
    return lut[labels], new_objs


CSV_FIELDS = ["image", "id", "area", "cx", "cy", "x0", "y0", "x1", "y1"]


def objects_to_rows(objects: Sequence[Obj], image_name: str = "") -> List[Dict]:
    """Строки для CSV. Координаты в обычном виде: x — столбец, y — строка (пиксели)."""
    return [
        {
            "image": image_name,
            "id": o.label,
            "area": o.area,
            "cx": round(o.cx, 1),
            "cy": round(o.cy, 1),
            "x0": o.c0,
            "y0": o.r0,
            "x1": o.c1,
            "y1": o.r1,
        }
        for o in objects
    ]
