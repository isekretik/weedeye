"""Метрики качества по объектам: найденные объекты против размеченных растений."""

from typing import Dict, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Метрики по объектам: найденные объекты против размеченных растений.
#
# В разметке CWFID каждое растение задано полигоном (или, очень редко, одной
# точкой). Полигоны грубые: они охватывают растение с запасом, поэтому сравнение
# идёт по перекрытию, а не по IoU каждого объекта.
#   Растение считается найденным, если какой-то объект перекрывает его полигон
#     не меньше чем на min(min_overlap, 10% площади полигона) пикселей.
#   Объект считается верным, если он перекрывает какое-то размеченное растение
#     не меньше чем на min_overlap пикселей.
#   Полнота = найденные растения / все размеченные; точность = верные объекты /
#     все найденные объекты. Объект, склеенный из нескольких растений, делает
#     каждое из них «найденным», поэтому полнота не заменяет ошибку подсчёта.
# ---------------------------------------------------------------------------

POINT_RADIUS = 5  # растение, заданное одной точкой, представляем кругом такого радиуса


def plant_masks(shape: Tuple[int, int], annotations, point_radius: int = POINT_RADIUS):
    """Булевы маски размеченных растений: полигон заливается, точка становится кругом.

    annotations — список (вид, точки) из io_utils.load_cwfid_annotations,
    точки — пары (x, y) в пикселях. Для растрового заполнения полигона
    используется Pillow (это часть оценки, а не ядра алгоритма).
    """
    from PIL import Image, ImageDraw

    h, w = shape
    masks = []
    for _, pts in annotations:
        im = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(im)
        if len(pts) >= 3:
            d.polygon([(float(x), float(y)) for x, y in pts], fill=1)
        else:
            x, y = pts[0]
            d.ellipse([x - point_radius, y - point_radius, x + point_radius, y + point_radius], fill=1)
        masks.append(np.asarray(im, dtype=bool))
    return masks


def overlap_matrix(labels: np.ndarray, masks) -> np.ndarray:
    """Матрица (растений x объектов): число пикселей объекта внутри маски растения."""
    k = int(labels.max())
    out = np.zeros((len(masks), k), dtype=np.int64)
    if k == 0:
        return out
    for i, m in enumerate(masks):
        out[i] = np.bincount(labels[m], minlength=k + 1)[1:]
    return out


def object_scores(labels: np.ndarray, masks, min_overlap: int = 100) -> Dict[str, int]:
    """Счётчики для одного снимка: plants, found, objects, correct."""
    ov = overlap_matrix(labels, masks)
    n_plants, n_obj = ov.shape
    found = 0
    for i, m in enumerate(masks):
        need = min(min_overlap, 0.1 * int(m.sum()))
        if n_obj and ov[i].max() >= need:
            found += 1
    correct = int((ov.max(axis=0) >= min_overlap).sum()) if n_plants else 0
    return {"plants": n_plants, "found": found, "objects": n_obj, "correct": correct}


def object_prf(plants: int, found: int, objects: int, correct: int) -> Dict[str, float]:
    """Точность, полнота и F1 по объектам из суммарных счётчиков."""
    precision = correct / objects if objects else 0.0
    recall = found / plants if plants else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}
