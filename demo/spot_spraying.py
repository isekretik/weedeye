"""Демо в ИИ-пайплайне: точечное опрыскивание по снимкам CWFID.

Сценарий: камера снимает поле, детектор (ExG + Оцу + DSU) находит растения,
из них строится маршрут точек для форсунки, и оценивается, какую часть
площади нужно обработать вместо сплошного опрыскивания.

Запуск из корня репозитория:
    python demo/spot_spraying.py                       # тестовая часть CWFID
    python demo/spot_spraying.py путь/к/a.png b.png    # свои снимки
Результат в results/demo/:
    spot_spraying_targets.csv   — цели: снимок, номер в маршруте, x, y, площадь
    spot_spraying_summary.csv   — по снимку: число целей, доля обрабатываемой площади
    <имя>_targets.jpg           — снимок с метками (для первых 3 снимков)
"""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from weeddet.io_utils import load_cwfid_split, load_rgb, save_rgb  # noqa: E402
from weeddet.pipeline import DEFAULT_MIN_AREA, detect  # noqa: E402
from weeddet.spraying import spray_targets, treated_share  # noqa: E402
from weeddet.visualize import draw_targets  # noqa: E402

N_IMAGES_WITH_PICTURE = 3


def main(paths) -> None:
    if not paths:
        cwfid = ROOT / "data" / "raw" / "cwfid"
        if not (cwfid / "images").exists():
            sys.exit(f"Не найден датасет в {cwfid}. См. data/README.md")
        _, test = load_cwfid_split(cwfid / "train_test_split.yaml")
        paths = [cwfid / "images" / f"{i:03d}_image.png" for i in test]
    paths = [Path(p) for p in paths]

    out_dir = ROOT / "results" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    target_rows, summary_rows = [], []
    for n, p in enumerate(paths, start=1):
        img = load_rgb(p)
        det = detect(img)
        targets = spray_targets(det.objects)
        share = treated_share(det.objects, img.shape[:2])
        target_rows += [{"image": p.name, "order": t.order, "x": t.x, "y": t.y, "area": t.area} for t in targets]
        summary_rows.append({"image": p.name, "targets": len(targets), "treated_share": round(share, 4)})
        if n <= N_IMAGES_WITH_PICTURE:
            save_rgb(out_dir / f"{p.stem}_targets.jpg", draw_targets(img, targets))
        print(f"\r{n}/{len(paths)} {p.name}: целей {len(targets)}, обрабатывать {100 * share:.0f}% кадра", end="", flush=True)
    print()

    with open(out_dir / "spot_spraying_targets.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "order", "x", "y", "area"])
        w.writeheader()
        w.writerows(target_rows)
    with open(out_dir / "spot_spraying_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "targets", "treated_share"])
        w.writeheader()
        w.writerows(summary_rows)

    shares = np.array([r["treated_share"] for r in summary_rows])
    print(f"Снимков: {len(paths)}, порог площади {DEFAULT_MIN_AREA}")
    print(f"Целей на снимок (среднее): {np.mean([r['targets'] for r in summary_rows]):.1f}")
    print(f"Доля обрабатываемой площади: среднее {100 * shares.mean():.0f}%, "
          f"от {100 * shares.min():.0f}% до {100 * shares.max():.0f}% (сплошное опрыскивание: 100%)")
    print(f"Результаты: {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
