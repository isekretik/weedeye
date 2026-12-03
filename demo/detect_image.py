"""Демо: найти растения на одном снимке и сохранить CSV с координатами и картинку с рамками.

Запуск из корня репозитория:
    python demo/detect_image.py data/raw/cwfid/images/001_image.png
    python demo/detect_image.py путь/к/фото.png --min-area 800 --out results/demo

Выход:
    <out>/<имя>_objects.csv   — id, площадь, центр (cx, cy), рамка (x0, y0, x1, y1)
    <out>/<имя>_boxes.jpg     — фото с рамками и номерами
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from weeddet.io_utils import load_rgb, save_rgb  # noqa: E402
from weeddet.objects import CSV_FIELDS, objects_to_rows  # noqa: E402
from weeddet.pipeline import DEFAULT_MIN_AREA, detect  # noqa: E402
from weeddet.visualize import draw_boxes  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path, help="путь к RGB-снимку")
    ap.add_argument("--min-area", type=int, default=DEFAULT_MIN_AREA, help=f"порог площади, пикселей (по умолчанию {DEFAULT_MIN_AREA})")
    ap.add_argument("--connectivity", type=int, choices=(4, 8), default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "demo")
    args = ap.parse_args()

    if not args.image.exists():
        sys.exit(f"Файл не найден: {args.image}")
    img = load_rgb(args.image)
    det = detect(img, min_area=args.min_area, connectivity=args.connectivity)

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    csv_path = args.out / f"{stem}_objects.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(objects_to_rows(det.objects, args.image.name))
    img_path = args.out / f"{stem}_boxes.jpg"
    save_rgb(img_path, draw_boxes(img, det.objects))

    print(f"Снимок: {args.image.name}, порог Оцу (на нормированном ExG): {det.threshold}")
    print(f"Компонент до фильтра: {det.n_components}; объектов с площадью >= {args.min_area}: {len(det.objects)}")
    print(f"CSV: {csv_path}\nКартинка: {img_path}")


if __name__ == "__main__":
    main()
