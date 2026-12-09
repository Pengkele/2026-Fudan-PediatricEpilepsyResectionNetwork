"""只读二级分析 CSV，覆盖已有单项图和汇总图，不重新计算统计。

全量：python scripts/07_replot_second_level.py
指定目录：python scripts/07_replot_second_level.py --directories derivatives/meg_aec_comparisons/delta
"""

import os

# 在父进程及 Windows 派生进程导入数值库前限制线程。
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib
from pathlib import Path


def replot_directory(directory):
    stats = importlib.import_module("04_compare_resection_gt")
    results = stats.pd.read_csv(directory / "statistics.csv")
    points = stats.pd.read_csv(directory / "plot_data.csv")
    count = 0
    for result in results.to_dict("records"):
        analysis = result.get("analysis", points.analysis.iloc[0])
        result["analysis"] = analysis
        selected = points.loc[points.metric.eq(result["metric"]) & points.analysis.eq(analysis)]
        if analysis == "correlation":
            selected = selected.loc[selected.predictor.eq(result["predictor"])]
            stem = f"{result['predictor']}_{result['metric']}"
        else:
            stem = result["metric"]
        # 仅选择已有 PNG/PDF 图对，保持原目录和文件名。
        if not all((directory / f"{stem}.{extension}").is_file() for extension in ("png", "pdf")):
            continue
        if analysis == "correlation":
            stats.draw_correlation(result, selected, result["modality"], directory)
        else:
            stats.draw_comparison(result, selected, None, result["modality"], directory)
        count += 1
    print(f"{directory}: redrawn {count} figures", flush=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--directories", type=Path, nargs="+", help="仅覆盖指定图目录；相对路径以项目根目录为基准")
    args = parser.parse_args()
    if args.directories:
        directories = sorted({args.root / directory for directory in args.directories})
    else:
        roots = [directory for directory in (args.root / "derivatives").iterdir()
                 if directory.is_dir() and directory.name.endswith(("_comparisons", "_correlation"))]
        directories = sorted({filename.parent for directory in roots
                              for filename in directory.rglob("plot_data.csv")})
    with ProcessPoolExecutor(max_workers=4) as pool:
        count = sum(pool.map(replot_directory, directories))
    if not args.directories:
        summary = importlib.import_module("06_pet_atlas_robustness_analysis")
        summary.replot(args.root, list(summary.ATLASES))
    print(f"Redrawn {count} individual figures (PNG + PDF)", flush=True)


if __name__ == "__main__":
    main()
