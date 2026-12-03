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
