import numpy as np
import pytest

from weeddet.objects import Obj
from weeddet.spraying import Target, spray_targets, treated_share
from weeddet.visualize import draw_targets


def obj(label, cy, cx, r0, c0, r1, c1, area=100):
    return Obj(label, area, cy, cx, r0, c0, r1, c1)


def test_targets_ordered_by_row_then_column():
    objs = [obj(1, 50.0, 10.0, 0, 0, 0, 0), obj(2, 10.0, 90.0, 0, 0, 0, 0), obj(3, 10.0, 20.0, 0, 0, 0, 0)]
    t = spray_targets(objs)
    assert [x.order for x in t] == [1, 2, 3]
    assert [(x.x, x.y) for x in t] == [(20.0, 10.0), (90.0, 10.0), (10.0, 50.0)]


def test_targets_empty():
    assert spray_targets([]) == []


def test_treated_share_single_box():
    # рамка 10x20 в кадре 100x100: 200 / 10000
    assert treated_share([obj(1, 0, 0, 0, 0, 9, 19)], (100, 100)) == pytest.approx(0.02)


def test_treated_share_overlap_counted_once():
    a = obj(1, 0, 0, 0, 0, 9, 9)      # 100 пикселей
    b = obj(2, 0, 0, 5, 5, 14, 14)    # 100 пикселей, пересечение 25
    assert treated_share([a, b], (50, 50)) == pytest.approx(175 / 2500)


def test_treated_share_no_objects_is_zero():
    assert treated_share([], (30, 30)) == 0.0


def test_draw_targets_marks_image_and_keeps_input():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    out = draw_targets(img, [Target(1, 50.0, 50.0, 100)])
    assert not np.array_equal(out, img) and img.sum() == 0
    assert tuple(out[50, 50 + 20]) == (255, 0, 0)   # на горизонтальной перекладине креста
