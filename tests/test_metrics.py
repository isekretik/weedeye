import numpy as np
import pytest

from weeddet.metrics import add_counts, confusion, prf_from_counts


def test_confusion_known():
    pred = np.array([[1, 1, 0, 0]], dtype=bool)
    gt = np.array([[1, 0, 1, 0]], dtype=bool)
    assert confusion(pred, gt) == (1, 1, 1)


def test_perfect_and_disjoint():
    m = np.random.default_rng(0).random((10, 10)) < 0.4
    tp, fp, fn = confusion(m, m)
    r = prf_from_counts(tp, fp, fn)
    assert r == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "iou": 1.0}
    r2 = prf_from_counts(*confusion(m, ~m))
    assert r2["f1"] == 0.0 and r2["iou"] == 0.0


def test_formulas():
    r = prf_from_counts(tp=6, fp=2, fn=4)
    assert r["precision"] == pytest.approx(0.75)
    assert r["recall"] == pytest.approx(0.6)
    assert r["f1"] == pytest.approx(2 * 0.75 * 0.6 / (0.75 + 0.6))
    assert r["iou"] == pytest.approx(6 / 12)


def test_zero_division_is_zero():
    r = prf_from_counts(0, 0, 0)
    assert r == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "iou": 0.0}
    assert prf_from_counts(0, 5, 0)["precision"] == 0.0


def test_shape_mismatch():
    with pytest.raises(ValueError):
        confusion(np.zeros((2, 3), bool), np.zeros((3, 2), bool))


def test_add_counts_micro_average():
    a, b = (1, 2, 3), (10, 20, 30)
    assert add_counts(a, b) == (11, 22, 33)


# ---------------- метрики по объектам ----------------
from weeddet.metrics import object_prf, object_scores, overlap_matrix, plant_masks


def test_plant_masks_polygon_orientation_and_point():
    shape = (10, 20)
    ann = [
        ("weed", [(5, 2), (9, 2), (9, 4), (5, 4)]),   # x: 5..9, y: 2..4
        ("crop", [(15.0, 7.0)]),                       # одна точка
    ]
    m = plant_masks(shape, ann, point_radius=2)
    assert m[0][3, 7] and not m[0][7, 3]               # (x=7, y=3) внутри; (x=3, y=7) нет
    assert m[0].sum() >= 12
    assert m[1][7, 15] and m[1][7, 16] and not m[1][7, 19]


def test_overlap_matrix():
    labels = np.zeros((10, 10), dtype=np.int32)
    labels[1:4, 1:4] = 1   # 9 пикселей
    labels[6:9, 6:9] = 2   # 9 пикселей
    mask = np.zeros((10, 10), dtype=bool)
    mask[0:5, 0:5] = True  # захватывает весь объект 1
    ov = overlap_matrix(labels, [mask])
    assert ov.tolist() == [[9, 0]]


def test_object_scores_found_and_correct():
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[2:8, 2:8] = 1       # объект 1: 36 пикселей
    labels[12:18, 12:18] = 2   # объект 2: без размеченного растения
    plant_a = np.zeros((20, 20), dtype=bool); plant_a[1:9, 1:9] = True      # накрывает объект 1
    plant_b = np.zeros((20, 20), dtype=bool); plant_b[0:3, 15:20] = True    # пусто
    s = object_scores(labels, [plant_a, plant_b], min_overlap=10)
    assert s == {"plants": 2, "found": 1, "objects": 2, "correct": 1}


def test_tiny_plant_needs_only_ten_percent_of_its_area():
    labels = np.zeros((10, 10), dtype=np.int32)
    labels[2:6, 2:6] = 1
    tiny = np.zeros((10, 10), dtype=bool); tiny[3:5, 3:5] = True   # 4 пикселя, целиком в объекте
    s = object_scores(labels, [tiny], min_overlap=100)
    assert s["found"] == 1                      # нужно min(100, 0.4) = 0.4 пикселя
    assert s["correct"] == 0                    # но объект «верный» только при перекрытии >= 100


def test_merged_object_covers_two_plants():
    labels = np.zeros((10, 20), dtype=np.int32)
    labels[:, :] = 1                             # один большой объект
    a = np.zeros((10, 20), dtype=bool); a[:, :5] = True
    b = np.zeros((10, 20), dtype=bool); b[:, 15:] = True
    s = object_scores(labels, [a, b], min_overlap=10)
    assert s == {"plants": 2, "found": 2, "objects": 1, "correct": 1}


def test_no_objects_and_no_plants():
    labels = np.zeros((5, 5), dtype=np.int32)
    m = np.ones((5, 5), dtype=bool)
    assert object_scores(labels, [m]) == {"plants": 1, "found": 0, "objects": 0, "correct": 0}
    assert object_scores(labels, []) == {"plants": 0, "found": 0, "objects": 0, "correct": 0}


def test_object_prf():
    r = object_prf(plants=10, found=8, objects=5, correct=4)
    assert r["precision"] == pytest.approx(0.8) and r["recall"] == pytest.approx(0.8)
    assert r["f1"] == pytest.approx(0.8)
    assert object_prf(0, 0, 0, 0) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
