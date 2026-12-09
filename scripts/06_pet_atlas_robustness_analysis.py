"""三个新图谱的 PET 二级分析与效应量汇总；不将图谱视为独立样本。

运行：python scripts/06_pet_atlas_robustness_analysis.py
重建汇总：python scripts/06_pet_atlas_robustness_analysis.py --summarize-only
仅覆盖已有图片：python scripts/06_pet_atlas_robustness_analysis.py --replot-only
"""

import os

# 在父进程和 Windows 派生进程载入数值库之前限制线程。
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

SPEC = importlib.util.spec_from_file_location(
    "resection_statistics", Path(__file__).with_name("04_compare_resection_gt.py"))
STATS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STATS)
ATLASES = {"brainnetome": ("Brainnetome", 246), "aicha": ("AICHA", 384),
           "hammers95": ("Hammers95", 84)}
METRIC_LABELS = [STATS.METRICS[m].replace(" coefficient", "").replace(" centrality", "")
                 .replace("Nodal efficiency", "Nodal\nefficiency") for m in STATS.PRIMARY]


def run_atlas(task):
    root, atlas = task
    STATS.run_analysis(root, "pet", atlas)


def draw_summary(rows, atlases, column, filename, output, limit, overwrite_only=False):
    """比较矩阵仅标星；相关气泡面积正比于 −log10(FDR p)，只显示显著结果。"""
    values = rows.pivot(index="atlas", columns="metric", values=column).loc[atlases, STATS.PRIMARY]
    qvalues = rows.pivot(index="atlas", columns="metric", values="q_fdr_across_atlases").loc[atlases, STATS.PRIMARY]
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#E8E8E6")
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "savefig.facecolor": "white", "axes.grid": False})
    fig, ax = plt.subplots(figsize=(7.2, 2.85))
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.40, top=0.96)
    if column == "rho":
        # 采用同一套跨图谱校正 p；越小的 p 显示越大的气泡，颜色为实际相关系数。
        significant = np.isfinite(values.to_numpy()) & (qvalues.to_numpy() < STATS.ALPHA)
        i, j = np.where(significant)
        image = ax.scatter(j, i, s=110 * -np.log10(qvalues.to_numpy()[i, j]),
                           c=values.to_numpy()[i, j], cmap=cmap, vmin=-1, vmax=1,
                           edgecolor="#7B858D", linewidth=0.45)
        handles = [ax.scatter([], [], s=110 * -np.log10(p), facecolor="#D2D5D8",
                              edgecolor="#7B858D", linewidth=0.45) for p in (0.05, 0.01, 0.001)]
        ax.legend(handles, ["0.05", "0.01", "0.001"], title="p (FDR corrected)",
                  ncol=3, frameon=False, fontsize=8, title_fontsize=8,
                  loc="center", bbox_to_anchor=(0.76, 0.16), bbox_transform=fig.transFigure,
                  handletextpad=0.5, columnspacing=1.3, borderaxespad=0)
    else:
        image = ax.imshow(np.ma.masked_invalid(values.to_numpy()), cmap=cmap,
                          vmin=-limit, vmax=limit, aspect="auto")
        for i in range(len(atlases)):
            for j in range(len(STATS.PRIMARY)):
                value, qvalue = values.iloc[i, j], qvalues.iloc[i, j]
                stars = "***" if qvalue < 0.001 else "**" if qvalue < 0.01 else "*" if qvalue < 0.05 else ""
                color = "white" if abs(value) > 0.7 * limit else "#303436"
                ax.text(j, i, stars, ha="center", va="center", fontsize=13, color=color)
    ax.set_yticks(range(len(atlases)), [ATLASES[atlas][0] for atlas in atlases])
    ax.set_xticks(range(len(STATS.PRIMARY)), METRIC_LABELS)
    ax.set_xlim(-0.5, len(STATS.PRIMARY) - 0.5)
    ax.set_ylim(len(atlases) - 0.5, -0.5)
    ax.grid(False)
    ax.tick_params(which="both", length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, cax=fig.add_axes([0.20, 0.16, 0.31, 0.028]), orientation="horizontal")
    colorbar.outline.set_visible(False)
    # 色标只保留显示范围内 5% 和 95% 位置的数值刻度。
    ticks = np.array([-limit, limit]) * 0.9
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels([f"{value:.2g}" for value in ticks])
    colorbar.ax.tick_params(length=2, width=0.6)
    colorbar.set_label("Standardized contrast (SD)" if column == "standardized_estimate" else "Spearman ρ (dimensionless)")
    for extension in ("png", "pdf"):
        destination = output / f"{filename}.{extension}"
        if not overwrite_only or destination.exists():
            fig.savefig(destination, dpi=600)
    plt.close(fig)


def summarize(root, atlases):
    derivatives = root / "derivatives"
    tables = []
    for atlas in atlases:
        tables.extend([pd.read_csv(derivatives / f"{atlas}_pet_kl_comparisons" / "all_statistics.csv"),
                       pd.read_csv(derivatives / f"{atlas}_pet_kl_correlation" / "statistics.csv")])
    results = pd.concat(tables, ignore_index=True)
    eligible = results.included_in_fdr
    valid = results.status.eq("ok") & results.p_value.notna()
    family_size = int(eligible.sum())
    # 失败检验仍占计划家族的一席；校正时置 p=1，导出时维持缺失值。
    results.loc[~valid, "p_value"] = np.nan
    adjusted = pd.Series(multipletests(results.loc[eligible, "p_value"].fillna(1),
                                      alpha=STATS.ALPHA, method="fdr_bh")[1],
                         index=results.index[eligible])
    results["q_fdr_across_atlases"] = adjusted.reindex(results.index).where(valid)
    results["significant_across_atlases"] = results.q_fdr_across_atlases.lt(STATS.ALPHA)
    results["fdr_family_size_across_atlases"] = family_size
    results["standardized_estimate"] = results.estimate / results.scaling_sd
    results["standardized_ci_lower"] = results.ci_lower / results.scaling_sd
    results["standardized_ci_upper"] = results.ci_upper / results.scaling_sd
    output = derivatives / "pet_kl_atlas_robustness"
    output.mkdir(exist_ok=True)
    results.to_csv(output / "all_statistics.csv", index=False, encoding="utf-8-sig")
    plot_summaries(results, atlases, output)
    print(f"Summary: {len(results)} rows; {family_size} planned tests; {output}", flush=True)


def plot_summaries(results, atlases, output, overwrite_only=False):
    # 组对比共用对称色标；三个相关图固定为 [-1, 1]。
    comparisons = results.loc[results.analysis.ne("correlation") & results.metric.isin(STATS.PRIMARY)]
    limit = max(comparisons.standardized_estimate.abs().dropna().tolist() + [0.1])
    for analysis in STATS.ANALYSES:
        draw_summary(comparisons.loc[comparisons.analysis.eq(analysis)], atlases, "standardized_estimate",
                     f"comparison_{analysis}", output, limit, overwrite_only)
    for predictor in STATS.CORRELATION_FEATURES:
        rows = results.loc[results.analysis.eq("correlation") & results.predictor.eq(predictor)]
        draw_summary(rows, atlases, "rho", f"correlation_{predictor}", output, 1, overwrite_only)


def replot(root, atlases):
    """只读已有汇总表并覆盖已有图片，不重算统计或改写 CSV。"""
    output = root / "derivatives" / "pet_kl_atlas_robustness"
    results = pd.read_csv(output / "all_statistics.csv")
    plot_summaries(results.loc[results.atlas.isin(atlases)], atlases, output, overwrite_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--atlases", nargs="+", choices=ATLASES, default=list(ATLASES))
    parser.add_argument("--summarize-only", action="store_true", help="复用二级结果，只重建汇总表和热图")
    parser.add_argument("--replot-only", action="store_true", help="只读现有汇总 CSV，直接覆盖已有 PNG/PDF")
    args = parser.parse_args()
    if args.replot_only:
        replot(args.root, args.atlases)
        return
    if not args.summarize_only:
        with ProcessPoolExecutor(max_workers=len(args.atlases)) as pool:
            list(pool.map(run_atlas, [(args.root, atlas) for atlas in args.atlases]))
    summarize(args.root, args.atlases)


if __name__ == "__main__":
    main()
