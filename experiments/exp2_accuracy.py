"""Эксперимент 2: точность по размеченным фото CWFID.

Для каждого снимка запускается весь конвейер (ExG -> Оцу -> DSU -> фильтр по
площади, порог DEFAULT_MIN_AREA) и результат сравнивается с разметкой растений:
    найдено объектов и размечено растений, ошибка подсчёта;
    полнота  — доля размеченных растений, перекрытых найденным объектом;
    точность — доля найденных объектов, попавших на размеченное растение;
    F1       — гармоническое среднее точности и полноты.
Определения в src/weeddet/metrics.py. Итоги считаются по суммарным счётчикам
(микро-усреднение) отдельно для обучающей части (на ней подбирался порог площади),
тестовой части (на ней порог не подбирался) и всех снимков.

Запуск из корня репозитория:
    python experiments/exp2_accuracy.py [путь/к/cwfid]
Результат: results/tables/exp2_accuracy_per_image.csv и exp2_accuracy_summary.csv.
Случайности нет, метод детерминирован.
"""

import csv
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from weeddet.io_utils import load_cwfid_annotations, load_cwfid_split, load_rgb  # noqa: E402
from weeddet.metrics import object_prf, object_scores, plant_masks  # noqa: E402
from weeddet.pipeline import DEFAULT_MIN_AREA, detect  # noqa: E402

MIN_OVERLAP = 100  # пикселей, см. описание в metrics.py


def main(cwfid_dir: Path) -> None:
    if not (cwfid_dir / "images").exists():
        sys.exit(f"Не найден датасет в {cwfid_dir}. См. data/README.md")
    train, test = load_cwfid_split(cwfid_dir / "train_test_split.yaml")
    split_of = {**{i: "train" for i in train}, **{i: "test" for i in test}}

    rows = []
    for i in sorted(split_of):
        img = load_rgb(cwfid_dir / "images" / f"{i:03d}_image.png")
        ann = load_cwfid_annotations(cwfid_dir / "annotations" / f"{i:03d}_annotation.yaml")
        det = detect(img)
        s = object_scores(det.labels, plant_masks(img.shape[:2], ann), MIN_OVERLAP)
        rows.append({"image": f"{i:03d}", "split": split_of[i], **s, "count_error": s["objects"] - s["plants"]})
        print(f"\rобработано {len(rows)}/{len(split_of)}", end="", flush=True)
    print()

    out_dir = ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "exp2_accuracy_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for name in ("train", "test", "all"):
        part = [r for r in rows if name == "all" or r["split"] == name]
        tot = {k: sum(r[k] for r in part) for k in ("plants", "found", "objects", "correct")}
        prf = object_prf(**tot)
        errs = np.array([r["count_error"] for r in part])
        summary.append(
            {
                "split": name,
                "images": len(part),
                "plants": tot["plants"],
                "objects": tot["objects"],
                "precision": round(prf["precision"], 3),
                "recall": round(prf["recall"], 3),
                "f1": round(prf["f1"], 3),
                "count_mae": round(float(np.abs(errs).mean()), 2),
                "count_bias": round(float(errs.mean()), 2),
            }
        )
    with open(out_dir / "exp2_accuracy_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    print(f"Python {platform.python_version()}, NumPy {np.__version__}; порог площади {DEFAULT_MIN_AREA}, "
          f"min_overlap {MIN_OVERLAP}")
    print("split | снимков | растений | объектов | precision | recall |  F1  | MAE счёта | смещение")
    for s in summary:
        print(f"{s['split']:5s} | {s['images']:7d} | {s['plants']:8d} | {s['objects']:8d} | "
              f"{s['precision']:9.3f} | {s['recall']:6.3f} | {s['f1']:.3f} | {s['count_mae']:9.2f} | "
              f"{s['count_bias']:+8.2f}")
    print(f"Таблицы: {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw" / "cwfid")
