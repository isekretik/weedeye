import numpy as np
from PIL import Image

from weeddet.io_utils import load_cwfid_vegetation_mask, load_mask, load_rgb, save_rgb


def test_load_mask_nonzero_is_true(tmp_path):
    arr = np.zeros((4, 6), dtype=np.uint8)
    arr[1:3, 2:5] = 255
    p = tmp_path / "m.png"
    Image.fromarray(arr).save(p)
    m = load_mask(p)
    assert m.dtype == bool and np.array_equal(m, arr > 0)


def test_cwfid_mask_is_inverted(tmp_path):
    # В CWFID True = почва, растение = False; загрузчик обязан инвертировать.
    arr = np.full((4, 6), 255, dtype=np.uint8)
    arr[1:3, 2:5] = 0  # «растение»
    p = tmp_path / "m.png"
    Image.fromarray(arr).save(p)
    veg = load_cwfid_vegetation_mask(p)
    assert veg[1:3, 2:5].all()
    assert veg.sum() == 6


def test_cwfid_annotations_polygon_and_single_point(tmp_path):
    from weeddet.io_utils import load_cwfid_annotations

    p = tmp_path / "a.yaml"
    p.write_text(
        "filename: 001_image.png\n"
        "annotation:\n"
        "- type: weed\n"
        "  points:\n"
        "    x: [1.0, 5.0, 3.0]\n"
        "    y: [1.0, 1.0, 4.0]\n"
        "- type: crop\n"
        "  points:\n"
        "    x: 10.0\n"
        "    y: 12.0\n",
        encoding="utf-8",
    )
    ann = load_cwfid_annotations(p)
    assert [k for k, _ in ann] == ["weed", "crop"]
    assert ann[0][1] == [(1.0, 1.0), (5.0, 1.0), (3.0, 4.0)]
    assert ann[1][1] == [(10.0, 12.0)]          # одна точка


def test_cwfid_split_drops_overlap_from_test(tmp_path):
    from weeddet.io_utils import load_cwfid_split

    p = tmp_path / "s.yaml"
    p.write_text("train: [1, 2, 28]\ntest: [3, 28, 4]\n", encoding="utf-8")
    train, test = load_cwfid_split(p)
    assert train == [1, 2, 28] and test == [3, 4]


def test_cwfid_label_image_colors(tmp_path):
    from weeddet.io_utils import load_cwfid_label_image

    a = np.zeros((3, 4, 3), dtype=np.uint8)
    a[0, 0] = (255, 0, 0)   # сорняк
    a[1, 1] = (0, 255, 0)   # культура
    p = tmp_path / "l.png"
    Image.fromarray(a).save(p)
    lab = load_cwfid_label_image(p)
    assert lab[0, 0] == 1 and lab[1, 1] == 2 and lab.sum() == 3


def test_rgb_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(5, 7, 3), dtype=np.uint8)
    p = tmp_path / "sub" / "a.png"
    save_rgb(p, img)
    assert np.array_equal(load_rgb(p), img)
