"""Эксперимент 3: время работы и сравнение с библиотеками.

Часть A. Рост времени с размером изображения (проверка оценок сложности).
    Берётся снимок CWFID 001, масштабируется в 5 размеров (Pillow, билинейно);
    для каждого размера отдельно замеряются шаги конвейера. Если время
    линейно по числу пикселей N, наклон в логарифмических осях равен 1.
Часть B. Сравнение с библиотечными реализациями на всех снимках CWFID.
    Порог Оцу: собственный (цикл Python), собственный с np.bincount, OpenCV,
    scikit-image. Компоненты связности: собственная DSU, SciPy, OpenCV.
    Для каждой пары проверяется совпадение результата, измеряется время.

Запуск из корня репозитория:
    python experiments/exp3_scaling_and_libraries.py [путь/к/cwfid]
Результаты: results/tables/exp3_scaling.csv, exp3_libraries.csv,
results/figures/exp3_scaling.png. Случайности нет; время зависит от компьютера,
поэтому в файлах сохраняются версии и платформа.
"""

import csv
import platform
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from weeddet.baselines import label_cv2, label_scipy, otsu_cv2, otsu_skimage  # noqa: E402
from weeddet.components import label_dsu  # noqa: E402
from weeddet.exg import exg, to_uint8  # noqa: E402
from weeddet.io_utils import load_rgb  # noqa: E402
from weeddet.objects import extract_objects, filter_by_area  # noqa: E402
from weeddet.otsu import binarize, otsu_threshold  # noqa: E402
from weeddet.pipeline import DEFAULT_MIN_AREA, detect  # noqa: E402

SCALES = [0.25, 0.5, 1.0, 1.5, 2.0]
REPEATS = 3


def timeit(fn, repeats=1):
    """Лучшее из repeats времён выполнения fn(), секунды, и результат последнего вызова."""
    best, out = float("inf"), None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """Два массива меток задают одно разбиение (сами номера меток могут различаться)."""
    if not np.array_equal(a > 0, b > 0):
        return False
    fg = a > 0
    pairs = np.unique(np.stack([a[fg], b[fg]], axis=1), axis=0)
    return len(np.unique(pairs[:, 0])) == len(pairs) == len(np.unique(pairs[:, 1]))


def part_a(base_img: np.ndarray) -> list:
    rows = []
    h0, w0 = base_img.shape[:2]
    for s in SCALES:
        img = np.asarray(Image.fromarray(base_img).resize((round(w0 * s), round(h0 * s)), Image.BILINEAR))
        n = img.shape[0] * img.shape[1]
        t_exg, u8 = timeit(lambda: to_uint8(exg(img)), REPEATS)
        t_otsu, thr = timeit(lambda: otsu_threshold(u8), REPEATS)
        mask = binarize(u8, thr)
        t_dsu, (labels, k) = timeit(lambda: label_dsu(mask, 8), REPEATS)
        t_obj, _ = timeit(lambda: filter_by_area(extract_objects(labels, k), DEFAULT_MIN_AREA), REPEATS)
        t_all, _ = timeit(lambda: detect(img), REPEATS)
        rows.append(
            {
                "scale": s, "pixels": n,
                "exg_s": t_exg, "otsu_s": t_otsu, "dsu_s": t_dsu, "objects_s": t_obj, "total_s": t_all,
            }
        )
        print(f"  масштаб {s:4.2f}: {n / 1e6:5.2f} Мпикс, весь конвейер {t_all:6.2f} с")
    return rows


def slope(ns, ts):
    return float(np.polyfit(np.log(ns), np.log(ts), 1)[0])


def part_b(cwfid_dir: Path) -> list:
    images = sorted((cwfid_dir / "images").glob("*_image.png"))
    names = ["otsu_own", "otsu_own_bincount", "otsu_opencv", "otsu_skimage", "cc_own_dsu", "cc_scipy", "cc_opencv"]
    times = {k: [] for k in names}
    agree = {"otsu_vs_opencv": 0, "otsu_vs_skimage": 0, "otsu_bincount_vs_loop": 0,
             "cc_vs_scipy": 0, "cc_vs_opencv": 0}
    max_thr_diff = 0
    for idx, p in enumerate(images, start=1):
        u8 = to_uint8(exg(load_rgb(p)))
        t, thr = timeit(lambda: otsu_threshold(u8)); times["otsu_own"].append(t)
        t, thr_b = timeit(lambda: otsu_threshold(u8, fast_hist=True)); times["otsu_own_bincount"].append(t)
        t, thr_c = timeit(lambda: otsu_cv2(u8)); times["otsu_opencv"].append(t)
        t, thr_s = timeit(lambda: otsu_skimage(u8)); times["otsu_skimage"].append(t)
        agree["otsu_bincount_vs_loop"] += thr == thr_b
        agree["otsu_vs_opencv"] += abs(thr - thr_c) <= 1
        agree["otsu_vs_skimage"] += abs(thr - thr_s) <= 1
        max_thr_diff = max(max_thr_diff, abs(thr - thr_c), abs(thr - thr_s))

        mask = binarize(u8, thr)
        t, (lab, n) = timeit(lambda: label_dsu(mask, 8)); times["cc_own_dsu"].append(t)
        t, (lab_s, n_s) = timeit(lambda: label_scipy(mask, 8)); times["cc_scipy"].append(t)
        t, (lab_c, n_c) = timeit(lambda: label_cv2(mask, 8)); times["cc_opencv"].append(t)
        agree["cc_vs_scipy"] += (n == n_s) and same_partition(lab, lab_s)
        agree["cc_vs_opencv"] += (n == n_c) and same_partition(lab, lab_c)
        print(f"\r  снимок {idx}/{len(images)}", end="", flush=True)
    print()

    total = len(images)
    rows = []
    for k in names:
        rows.append({"method": k, "mean_s": float(np.mean(times[k])), "median_s": float(np.median(times[k]))})
    print(f"  совпадение результатов на {total} снимках: {agree}; макс. расхождение порога Оцу: {max_thr_diff}")
    return rows, agree, total, max_thr_diff


def main(cwfid_dir: Path) -> None:
    first = cwfid_dir / "images" / "001_image.png"
    if not first.exists():
        sys.exit(f"Не найден датасет в {cwfid_dir}. См. data/README.md")
    import cv2
    import scipy
    import skimage

    print("Часть A: время от размера изображения")
    rows_a = part_a(load_rgb(first))
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "exp3_scaling.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_a[0]))
        w.writeheader()
        w.writerows(rows_a)

    ns = [r["pixels"] for r in rows_a]
    slopes = {k: slope(ns, [r[k] for r in rows_a]) for k in ("exg_s", "otsu_s", "dsu_s", "objects_s", "total_s")}
    print("  наклон в логарифмических осях (линейный рост = 1.00):")
    for k, v in slopes.items():
        print(f"    {k:10s} {v:.2f}")

    print("Часть B: сравнение с библиотеками")
    rows_b, agree, total, max_diff = part_b(cwfid_dir)
    with open(out / "exp3_libraries.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_b[0]))
        w.writeheader()
        w.writerows(rows_b)
    base = {m["method"]: m["mean_s"] for m in rows_b}
    print("  среднее время на снимок 1296x966, с:")
    for m in rows_b:
        print(f"    {m['method']:18s} {m['mean_s']:.4f}")
    print(f"  собственная DSU медленнее SciPy в {base['cc_own_dsu'] / base['cc_scipy']:.0f} раз, "
          f"OpenCV в {base['cc_own_dsu'] / base['cc_opencv']:.0f} раз")
    print(f"  собственный Оцу (цикл) медленнее OpenCV в {base['otsu_own'] / base['otsu_opencv']:.0f} раз")

    with open(out / "exp3_environment.txt", "w", encoding="utf-8") as f:
        f.write(f"Python {platform.python_version()}, NumPy {np.__version__}, OpenCV {cv2.__version__}, "
                f"SciPy {scipy.__version__}, scikit-image {skimage.__version__}\n"
                f"Платформа: {platform.platform()}, процессор: {platform.processor() or platform.machine()}\n"
                f"Наклоны (часть A): {slopes}\nСовпадения (часть B, из {total}): {agree}\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=150)
    labels = {"exg_s": "ExG", "otsu_s": "Оцу", "dsu_s": "DSU (компоненты)", "objects_s": "признаки объектов", "total_s": "весь конвейер"}
    styles = {"exg_s": "o-", "otsu_s": "s-", "dsu_s": "^-", "objects_s": "d-", "total_s": "k*-"}
    for k, name in labels.items():
        ax.plot(ns, [r[k] for r in rows_a], styles[k], label=f"{name} (наклон {slopes[k]:.2f})")
    ref = [rows_a[0]["total_s"] * n / ns[0] for n in ns]
    ax.plot(ns, ref, "--", color="gray", lw=1, label="линейный рост (наклон 1)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("число пикселей N")
    ax.set_ylabel("время, с")
    ax.set_title("Рост времени с размером изображения")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "exp3_scaling.png")
    print(f"Таблицы: {out}; график: {fig_dir / 'exp3_scaling.png'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw" / "cwfid")
