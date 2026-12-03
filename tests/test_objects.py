import numpy as np
import pytest
from skimage.measure import regionprops

from weeddet.baselines import label_scipy
from weeddet.components import label_dsu
from weeddet.objects import (
    CSV_FIELDS,
    Obj,
    extract_objects,
    filter_by_area,
    objects_to_rows,
    relabel,
)


def test_known_small_example():
    m = np.zeros((6, 8), dtype=bool)
    m[1:3, 1:4] = True   # 2x3 = 6 пикселей, строки 1-2, столбцы 1-3
    m[4:6, 6:8] = True   # 2x2 = 4 пикселя
    lab, n = label_dsu(m, 8)
    objs = extract_objects(lab, n)
    assert n == 2 and len(objs) == 2
    a, b = objs
    assert (a.area, a.cy, a.cx, a.bbox) == (6, 1.5, 2.0, (1, 1, 2, 3))
    assert (b.area, b.cy, b.cx, b.bbox) == (4, 4.5, 6.5, (4, 6, 5, 7))


def test_empty():
    lab = np.zeros((4, 4), dtype=np.int32)
    assert extract_objects(lab, 0) == []


@pytest.mark.parametrize("seed", range(5))
def test_matches_skimage_regionprops(seed):
    m = np.random.default_rng(seed).random((60, 70)) < 0.45
    lab, n = label_dsu(m, 8)
    mine = extract_objects(lab, n)
    ref = regionprops(lab)
    assert len(mine) == len(ref) == n
    for o, p in zip(mine, ref):
        assert o.label == p.label
        assert o.area == int(p.area)
        assert o.cy == pytest.approx(p.centroid[0])
        assert o.cx == pytest.approx(p.centroid[1])
        # skimage: bbox = (min_row, min_col, max_row + 1, max_col + 1)
        assert o.bbox == (p.bbox[0], p.bbox[1], p.bbox[2] - 1, p.bbox[3] - 1)


def test_filter_by_area():
    objs = [Obj(1, 5, 0, 0, 0, 0, 0, 0), Obj(2, 50, 0, 0, 0, 0, 0, 0), Obj(3, 500, 0, 0, 0, 0, 0, 0)]
    assert [o.label for o in filter_by_area(objs, 50)] == [2, 3]  # граница включительно
    assert filter_by_area(objs, 1000) == []


def test_relabel_keeps_only_big_and_renumbers():
    m = np.zeros((6, 10), dtype=bool)
    m[0, 0] = True          # 1 пиксель, шум
    m[2:5, 2:6] = True      # 12 пикселей
    m[5, 9] = True          # 1 пиксель, шум
    lab, n = label_scipy(m, 8)
    kept = filter_by_area(extract_objects(lab, n), 5)
    new_lab, new_objs = relabel(lab, kept)
    assert len(new_objs) == 1 and new_objs[0].label == 1 and new_objs[0].area == 12
    assert new_lab.max() == 1 and (new_lab > 0).sum() == 12


def test_csv_rows_use_x_y_order():
    o = Obj(1, 6, 1.5, 2.0, 1, 1, 2, 3)
    row = objects_to_rows([o], "img.png")[0]
    assert set(row) == set(CSV_FIELDS)
    assert (row["cx"], row["cy"]) == (2.0, 1.5)         # x = столбец, y = строка
    assert (row["x0"], row["y0"], row["x1"], row["y1"]) == (1, 1, 3, 2)
    assert row["image"] == "img.png"
