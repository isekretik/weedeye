import numpy as np
import pytest

from weeddet.pipeline import DEFAULT_MIN_AREA, detect
from weeddet.synthetic import make_scene
from weeddet.visualize import draw_boxes


@pytest.mark.parametrize("seed", range(5))
def test_detect_counts_synthetic_plants(seed):
    # радиусы от 6 пикселей => площадь >= ~110, берём порог 40, чтобы убрать шум
    s = make_scene(seed=seed, radius_range=(8, 20))
    det = detect(s.image, min_area=40)
    assert len(det.objects) == s.n_objects
    assert det.n_components >= len(det.objects)


def test_detect_labels_match_objects():
    s = make_scene(seed=1, radius_range=(8, 20))
    det = detect(s.image, min_area=40)
    assert det.labels.max() == len(det.objects)
    for o in det.objects:
        assert int((det.labels == o.label).sum()) == o.area


def test_huge_min_area_gives_no_objects():
    s = make_scene(seed=2)
    det = detect(s.image, min_area=10**9)
    assert det.objects == [] and det.labels.max() == 0 and det.n_components > 0


def test_default_min_area_is_positive_int():
    assert isinstance(DEFAULT_MIN_AREA, int) and DEFAULT_MIN_AREA > 0


def test_draw_boxes_changes_pixels_and_keeps_input():
    s = make_scene(seed=3, radius_range=(8, 20))
    det = detect(s.image, min_area=40)
    original = s.image.copy()
    out = draw_boxes(s.image, det.objects, color=(255, 0, 0))
    assert out.shape == s.image.shape and out.dtype == np.uint8
    assert np.array_equal(s.image, original)          # вход не изменён
    assert not np.array_equal(out, s.image)           # рамки нарисованы
    o = det.objects[0]
    assert tuple(out[o.r0, o.c0]) == (255, 0, 0)      # угол рамки
