"""Метрики качества. Пока пиксельные (по маске); объектные метрики появятся на этапе 4 (оценка точности).

Считаем счётчики tp/fp/fn и затем precision, recall, F1, IoU. Для оценки по
набору снимков счётчики складываются по всем снимкам (микро-усреднение), так
устойчивее, чем среднее по снимкам: на снимках без объектов (в CWFID такие
бывают) F1 одного снимка не определён.
"""

from typing import Dict, Tuple

import numpy as np


def confusion(pred: np.ndarray, gt: np.ndarray) -> Tuple[int, int, int]:
    """(tp, fp, fn) для двух булевых масок одинаковой формы."""
    if pred.shape != gt.shape:
        raise ValueError("Формы масок должны совпадать")
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    return tp, fp, fn


def prf_from_counts(tp: int, fp: int, fn: int) -> Dict[str, float]:
    """precision, recall, F1, IoU по счётчикам. Деление на ноль даёт 0."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou}


def add_counts(a: Tuple[int, int, int], b: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Сложить два набора счётчиков (для микро-усреднения)."""
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
