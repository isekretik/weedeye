"""Ввод-вывод изображений (здесь допустимы готовые библиотеки)."""

from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb(path) -> np.ndarray:
    """Загрузить изображение как массив uint8 формы (H, W, 3), порядок каналов RGB."""
    with Image.open(Path(path)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def load_mask(path) -> np.ndarray:
    """Загрузить бинарную маску как bool-массив (H, W): любой ненулевой пиксель = True."""
    with Image.open(Path(path)) as im:
        arr = np.asarray(im.convert("L"))
    return arr > 0


def load_cwfid_vegetation_mask(path) -> np.ndarray:
    """Маска растительности CWFID как bool-массив: True = растение.

    ВАЖНО: в файлах масок CWFID значения инвертированы относительно ожидаемых:
    True (белый) занимает 82-92% кадра, то есть это почва, а растения = False.
    Полярность установлена измерением на всех 60 снимках (README датасета её
    не описывает), поэтому здесь маска инвертируется.
    """
    return ~load_mask(path)


def load_cwfid_annotations(path):
    """Разметка растений CWFID из *_annotation.yaml.

    Возвращает список (вид, точки): вид — "weed" или "crop", точки — список
    пар (x, y) в пикселях. Если растение отмечено одной точкой (в данных такое
    бывает), список состоит из одной пары.
    """
    import yaml

    with open(Path(path), encoding="utf-8") as f:
        data = yaml.safe_load(f)
    result = []
    for a in data.get("annotation", []):
        xs, ys = a["points"]["x"], a["points"]["y"]
        if not isinstance(xs, (list, tuple)):
            xs, ys = [xs], [ys]
        result.append((a["type"], list(zip(xs, ys))))
    return result


def load_cwfid_split(path):
    """Разбиение CWFID на обучающую и тестовую части: (train, test) — списки номеров снимков.

    В исходном файле номер 28 указан в обеих частях. Мы оставляем его только
    в обучающей, чтобы тест не пересекался с обучением.
    """
    import yaml

    with open(Path(path), encoding="utf-8") as f:
        data = yaml.safe_load(f)
    train = list(data["train"])
    test = [i for i in data["test"] if i not in set(train)]
    return train, test


def load_cwfid_label_image(path) -> np.ndarray:
    """Попиксельная разметка CWFID из *_annotation.png: 0 = фон, 1 = сорняк, 2 = культура.

    Цвета в файле: красный (255, 0, 0) = сорняк, зелёный (0, 255, 0) = культура
    (проверено наложением полигонов из yaml).
    """
    with Image.open(Path(path)) as im:
        a = np.asarray(im.convert("RGB"))
    out = np.zeros(a.shape[:2], dtype=np.uint8)
    out[(a[..., 0] == 255) & (a[..., 1] == 0) & (a[..., 2] == 0)] = 1
    out[(a[..., 0] == 0) & (a[..., 1] == 255) & (a[..., 2] == 0)] = 2
    return out


def save_rgb(path, img: np.ndarray) -> None:
    """Сохранить массив uint8 (H, W, 3) или (H, W) в файл."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(Path(path))
