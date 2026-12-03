"""Конвейер: фото -> ExG -> порог Оцу -> DSU -> фильтр по площади -> объекты."""

from dataclasses import dataclass
from typing import List

import numpy as np

from .components import label_dsu
from .objects import Obj, extract_objects, filter_by_area, relabel
from .otsu import segment_vegetation

# Порог площади (пиксели) для снимков CWFID 1296x966. Выбран по минимуму ошибки
# подсчёта на обучающей части датасета (experiments/exp1_min_area.py): 800.
# Оптимум плоский (400..800 почти одинаково), см. README.
DEFAULT_MIN_AREA = 800


@dataclass
class Detection:
    mask: np.ndarray        # (H, W) bool, маска растительности после ExG + Оцу
    threshold: int          # порог Оцу (0..255) на нормированном ExG
    labels: np.ndarray      # (H, W) int32, метки только крупных объектов (1..K)
    objects: List[Obj]      # крупные объекты, номера совпадают с labels
    n_components: int       # сколько компонент было до фильтра по площади


def detect(
    img_rgb: np.ndarray,
    min_area: int = DEFAULT_MIN_AREA,
    connectivity: int = 8,
    fast_hist: bool = False,
) -> Detection:
    """Выделить и посчитать растения на RGB-снимке (H, W, 3) uint8."""
    mask, thr, _ = segment_vegetation(img_rgb, fast_hist=fast_hist)
    labels, n = label_dsu(mask, connectivity)
    objects = extract_objects(labels, n)
    kept = filter_by_area(objects, min_area)
    new_labels, new_objs = relabel(labels, kept) if n else (labels, [])
    return Detection(mask=mask, threshold=thr, labels=new_labels, objects=new_objs, n_components=n)
