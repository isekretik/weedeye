"""Эксперимент 1: подбор порога площади для фильтра шума.

Идея: после ExG + Оцу + DSU получаются сотни компонент, почти все мелкий шум.
Порог площади min_area отсекает мелкие компоненты. Лучший порог тот, при
котором число найденных объектов ближе всего к числу размеченных растений
(сорняки + культура) на снимке. Метрика: MAE = среднее |найдено - размечено|.

Чтобы не подгонять порог под те же снимки, на которых его оцениваем:
    порог выбирается по обучающей части CWFID (train),
    качество сообщается отдельно на тестовой части (test; номер 28, который
    в исходном файле стоит в обеих частях, оставлен только в train).

Запуск из корня репозитория:
    python experiments/exp1_min_area.py [путь/к/cwfid]
Результат: results/tables/exp1_min_area.csv, results/figures/exp1_min_area.png
Случайности нет, метод детерминирован, seed не нужен.
"""

import csv
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from weeddet.components import label_dsu  # noqa: E402
from weeddet.io_utils import load_cwfid_annotations, load_cwfid_split, load_rgb  # noqa: E402
from weeddet.objects import extract_objects  # noqa: E402
from weeddet.otsu import segment_vegetation  # noqa: E402

THRESHOLDS = [10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000]


def component_areas(img) -> list:
    mask, _, _ = segment_vegetation(img)
    labels, n = label_dsu(mask, 8)
    return [o.area for o in extract_objects(labels, n)]


def main(cwfid_dir: Path) -> None:
    if not (cwfid_dir / "images").exists():
        sys.exit(f"Не найден датасет в {cwfid_dir}. См. data/README.md")
    train, test = load_cwfid_split(cwfid_dir / "train_test_split.yaml")

    areas, truth = {}, {}
    for i in sorted(set(train) | set(test)):
        img = load_rgb(cwfid_dir / "images" / f"{i:03d}_image.png")
        areas[i] = np.array(component_areas(img))
        truth[i] = len(load_cwfid_annotations(cwfid_dir / "annotations" / f"{i:03d}_annotation.yaml"))
        print(f"\rобработано {len(areas)}/{len(train) + len(test)}", end="", flush=True)
    print()

    def errors(ids, thr):
        return np.array([int((areas[i] >= thr).sum()) - truth[i] for i in ids])

    rows = []
    for thr in THRESHOLDS:
        e_tr, e_te = errors(train, thr), errors(test, thr)
        rows.append(
            {
                "min_area": thr,
                "mean_found_train": float(np.mean([(areas[i] >= thr).sum() for i in train])),
                "mae_train": float(np.abs(e_tr).mean()),
                "bias_train": float(e_tr.mean()),
                "mae_test": float(np.abs(e_te).mean()),
                "bias_test": float(e_te.mean()),
            }
        )

    best = min(rows, key=lambda r: (r["mae_train"], r["min_area"]))  # при равенстве меньший порог
    out = ROOT / "results" / "tables" / "exp1_min_area.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    mean_truth_tr = np.mean([truth[i] for i in train])
    mean_truth_te = np.mean([truth[i] for i in test])
    print(f"Python {platform.python_version()}, NumPy {np.__version__}")
    print(f"train: {len(train)} снимков (в среднем {mean_truth_tr:.1f} размеченных растений), "
          f"test: {len(test)} снимков ({mean_truth_te:.1f})")
    print("min_area | найдено(train) | MAE train | bias train | MAE test | bias test")
    for r in rows:
        mark = "  <- лучший по train" if r is best else ""
        print(f"{r['min_area']:8d} | {r['mean_found_train']:14.1f} | {r['mae_train']:9.2f} | "
              f"{r['bias_train']:+10.2f} | {r['mae_test']:8.2f} | {r['bias_test']:+9.2f}{mark}")
    print(f"\nВыбранный порог (по train): {best['min_area']} пикселей; "
          f"MAE на test при нём: {best['mae_test']:.2f}")
    print(f"Таблица: {out}")

    # --- график ---
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    x = [r["min_area"] for r in rows]
    ax.plot(x, [r["mae_train"] for r in rows], "o-", color="#1f6f8b", label="обучающая часть (подбор порога)")
    ax.plot(x, [r["mae_test"] for r in rows], "s--", color="#d9822b", label="тестовая часть (проверка)")
    ax.axvline(best["min_area"], color="gray", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("порог площади min_area, пикселей")
    ax.set_ylabel("MAE числа объектов на снимок")
    ax.set_title("Подбор порога площади: ошибка подсчёта растений")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig_path = ROOT / "results" / "figures" / "exp1_min_area.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    print(f"График: {fig_path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw" / "cwfid")
