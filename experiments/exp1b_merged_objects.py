"""Эксперимент 1b: сколько найденных объектов «склеены» из сорняка и культуры.

Компоненты связности не умеют разделять растения, которые касаются друг друга.
Здесь это измеряется по попиксельной разметке CWFID (красный = сорняк,
зелёный = культура). Для каждого объекта (площадь >= DEFAULT_MIN_AREA) считаем
размеченные пиксели обоих типов внутри него и относим объект к классу:
    weed  — культуры не больше 5% размеченных пикселей объекта;
    crop  — сорняка не больше 5%;
    mixed — оба типа заметны (растения склеены);
    none  — внутри объекта нет размеченных пикселей.

Запуск из корня репозитория:
    python experiments/exp1b_merged_objects.py [путь/к/cwfid]
Результат: results/tables/exp1b_merged_objects.csv. Случайности нет.
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from weeddet.io_utils import load_cwfid_label_image, load_rgb  # noqa: E402
from weeddet.pipeline import DEFAULT_MIN_AREA, detect  # noqa: E402

PURITY = 0.05


def classify(weed_px: int, crop_px: int) -> str:
    total = weed_px + crop_px
    if total == 0:
        return "none"
    if crop_px <= PURITY * total:
        return "weed"
    if weed_px <= PURITY * total:
        return "crop"
    return "mixed"


def main(cwfid_dir: Path) -> None:
    if not (cwfid_dir / "images").exists():
        sys.exit(f"Не найден датасет в {cwfid_dir}. См. data/README.md")
    names = ["weed", "crop", "mixed", "none"]
    n_obj = {k: 0 for k in names}
    n_px = {k: 0 for k in names}
    images_with_mixed = 0
    images = sorted((cwfid_dir / "images").glob("*_image.png"))
    for p in images:
        stem = p.name.split("_")[0]
        det = detect(load_rgb(p))
        gt = load_cwfid_label_image(cwfid_dir / "annotations" / f"{stem}_annotation.png")
        has_mixed = False
        for o in det.objects:
            sl = (slice(o.r0, o.r1 + 1), slice(o.c0, o.c1 + 1))
            inside = det.labels[sl] == o.label
            kind = classify(int(((gt[sl] == 1) & inside).sum()), int(((gt[sl] == 2) & inside).sum()))
            n_obj[kind] += 1
            n_px[kind] += o.area
            has_mixed |= kind == "mixed"
        images_with_mixed += has_mixed

    total_obj, total_px = sum(n_obj.values()), sum(n_px.values())
    out = ROOT / "results" / "tables" / "exp1b_merged_objects.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "objects", "objects_share", "pixels_share"])
        for k in names:
            w.writerow([k, n_obj[k], round(n_obj[k] / total_obj, 4), round(n_px[k] / total_px, 4)])

    print(f"Снимков: {len(images)}, порог площади: {DEFAULT_MIN_AREA}, объектов всего: {total_obj}")
    for k in names:
        print(f"  {k:6s}: {n_obj[k]:4d} объектов ({100 * n_obj[k] / total_obj:.0f}%), "
              f"{100 * n_px[k] / total_px:.0f}% площади объектов")
    print(f"Снимков хотя бы с одним смешанным объектом: {images_with_mixed} из {len(images)}")
    print(f"Таблица: {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw" / "cwfid")
