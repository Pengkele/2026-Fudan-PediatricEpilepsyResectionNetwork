"""MRI/PET KL 及 MEG 网络：切除状态、同名对侧、颞叶内外和切除负荷相关。

运行：python scripts/04_compare_resection_gt.py --modality mri
      python scripts/04_compare_resection_gt.py --modality pet
      python scripts/04_compare_resection_gt.py --modality meg_aec
      python scripts/04_compare_resection_gt.py --modality meg_pli
      python scripts/04_compare_resection_gt.py --modality meg_ciplv

年龄、性别来自项目根目录 sub_lists.xlsx / Sheet1。
组差异使用控制年龄、性别的混合模型；相关使用秩残差偏 Spearman。
相关置换以整名被试为单位，ROI 分析保留所选图谱的全部脑区及原有顺序。
每个网络方法的全部频段共同做 BH-FDR；当前 MRI/PET 各 30 项、MEG 各 180 项。
恒定 degree 仅描述；若某频段 degree 有变异，该频段的 6 项 degree 检验也纳入校正。
同名对侧仅保留一侧切除的脑区对；颞叶比较仅使用切除 ROI。
"""

import argparse
import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import seaborn as sns
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.io import loadmat
from scipy.stats import norm, rankdata, bootstrap
from scipy.linalg import qr
from patsy import dmatrix
import statsmodels.formula.api as smf
from statsmodels.regression.mixed_linear_model import MixedLMParams
from statsmodels.stats.multitest import multipletests


METRICS = {
    "degree": "Degree",
    "strength": "Strength",
    "clustering": "Clustering coefficient",
    "betweenness": "Betweenness centrality",
    "closeness": "Closeness centrality",
    "nodal_efficiency": "Nodal efficiency",
}
PRIMARY = [name for name in METRICS if name != "degree"]
NETWORKS = {"mri": "mri_kl", "pet": "pet_kl", "meg_aec": "meg_aec",
            "meg_pli": "meg_pli", "meg_ciplv": "meg_ciplv"}
NETWORK_LABELS = {"mri": "MRI KL", "pet": "PET KL", "meg_aec": "MEG AEC",
                  "meg_pli": "MEG wPLI", "meg_ciplv": "MEG ciPLV"}
ATLAS_LABELS = {"aal2": "AAL2", "brainnetome": "Brainnetome", "aicha": "AICHA", "hammers95": "Hammers95"}
ANALYSES = {
    "resection": {"folder": "", "predictor": "resected", "region": "roi_id",
                  "fixed": " + C(roi_id)", "groups": ("Unresected", "Resected"), "symbol": "R − U"},
    "homologous": {"folder": "homologous", "predictor": "resected", "region": "pair_name",
                   "fixed": " + C(pair_name) + C(hemisphere)",
                   "groups": ("Contralateral", "Resected side"), "symbol": "I − C"},
    "temporal": {"folder": "temporal", "predictor": "temporal", "region": None,
                 "fixed": " + C(hemisphere)", "groups": ("Extratemporal", "Temporal"), "symbol": "T − E"},
}
# AAL2 区域层面的颞叶集合，含内侧颞叶及梭状回；不等同于临床手术病例分组。
# 解剖分类参考：https://doi.org/10.3389/fnins.2022.1059320 的补充区域表。
TEMPORAL_REGIONS = {"Hippocampus", "ParaHippocampal", "Amygdala", "Fusiform", "Heschl",
                    "Temporal_Sup", "Temporal_Pole_Sup", "Temporal_Mid", "Temporal_Pole_Mid", "Temporal_Inf"}
# 按各图谱的解剖定义固定分类，沿用原分析中海马、杏仁核和梭状回均属于颞叶的范围。
TEMPORAL_IDS = {
    "brainnetome": set(range(69, 125)) | set(range(211, 219)),
    "aicha": set(range(161, 207)) | set(range(317, 347)),
    "hammers95": set(range(1, 17)) | {30, 31, 82, 83},
}
TEMPORAL_SOURCES = {
    "aal2": "https://doi.org/10.3389/fnins.2022.1059320",
    "brainnetome": "https://pmc.ncbi.nlm.nih.gov/articles/PMC4961028/",
    "aicha": "https://www.gin.cnrs.fr/wp-content/uploads/aicha-user-guide-gin-imn.pdf",
    "hammers95": "https://pmc.ncbi.nlm.nih.gov/articles/PMC6871794/",
}
CORRELATION_FEATURES = {
    "resection_volume_ml": "Total resection volume",
    "n_resected_rois": "Number of resected regions",
    "overlap_fraction": "ROI resection fraction",
}
COLORS = ("#0072B2", "#D55E00")
ALPHA = 0.05
FDR_SIZE = 30  # 3 类组对比 × 5 指标 + 3 类相关 × 5 指标。
OPTIMIZER = "powell"  # 统一求解器，不按频段或指标选择优化器。


def load_subjects(root, modality, atlas="aal2"):
    """只载入当前模态；协变量缺失时排除整名被试并记录原因。"""
    covariates = pd.read_excel(
        root / "sub_lists.xlsx", sheet_name="Sheet1",
        usecols=["sub_id", "age", "sex"],
    ).set_index("sub_id")
    observations, subjects = [], []
    prefix = "" if atlas == "aal2" else f"{atlas}_"
    for subject in sorted((root / "derivatives").glob("sub-*")):
        filename = subject / "gt" / f"gt_{prefix}{NETWORKS[modality]}.mat"
        info = {"sub_id": subject.name, "status": "excluded", "reason": "",
                "age": np.nan, "sex": "", "n_unresected": 0, "n_resected": 0}
        if subject.name in covariates.index:
            info.update(covariates.loc[subject.name, ["age", "sex"]].to_dict())
        if not filename.is_file():
            info["reason"] = "missing_modality"
        elif pd.isna(info["age"]) or pd.isna(info["sex"]) or info["sex"] == "":
            info["reason"] = "missing_covariates"
        else:
            data = loadmat(filename, simplify_cells=True)
            anatomy = {
                "sub_id": subject.name,
                "roi_id": np.asarray(data["roi_ids"], dtype=int),
                "roi_label": data["labels"],
                "resected": np.asarray(data["resected"], dtype=int),
                "age": float(info["age"]),
                "sex": {"男": "Male", "女": "Female"}[info["sex"]],
            }
            bands = data["bands"] if modality.startswith("meg_") else [["whole", "", "mean"]]
            for band_index, (band, frequency_range, _) in enumerate(bands):
                frame = pd.DataFrame({
                    **anatomy, "band": band, "frequency_range_hz": frequency_range,
                    **{metric: np.asarray(data[metric], dtype=float).reshape(len(anatomy["roi_id"]), -1)[:, band_index]
                       for metric in METRICS},
                })
                observations.append(frame)
            info.update(status="included", n_unresected=int((anatomy["resected"] == 0).sum()),
                        n_resected=int((anatomy["resected"] == 1).sum()))
        subjects.append(info)
    frame = pd.concat(observations, ignore_index=True)
    age_mean = frame.drop_duplicates("sub_id").age.mean()
    frame["age_centered"] = frame.age - age_mean
    return frame, pd.DataFrame(subjects), age_mean


def add_resection_features(data, root, atlas="aal2"):
    """读取真实切除体积与 ROI 交集比例；总体积不被图谱覆盖范围截断。"""
    data = data.copy()
    names = data.roi_label.str.rsplit(" ", n=1, expand=True)
    data["pair_name"], data["hemisphere"] = names[0], names[1]
    data["temporal"] = (data.pair_name.isin(TEMPORAL_REGIONS) if atlas == "aal2"
                        else data.roi_id.isin(TEMPORAL_IDS[atlas])).astype(int)
    prefix = "" if atlas == "aal2" else f"{atlas}_"
    subject_features = []
    for subject, indices in data.groupby("sub_id").groups.items():
        directory = root / "derivatives" / subject
        mapping = loadmat(directory / f"{prefix}res_roi.mat", simplify_cells=True)
        table = pd.DataFrame({"roi_id": mapping["roi_ids"], "overlap_fraction": mapping["overlap_fraction"],
                              "overlap_voxels": mapping["overlap_voxels"], "roi_voxels": mapping["roi_voxels"]}).set_index("roi_id")
        aligned = table.loc[data.loc[indices, "roi_id"]]
        atlas_voxel_ml = abs(np.linalg.det(nib.load(directory / f"{atlas}_slicer.nii").affine[:3, :3])) / 1000
        resection = nib.load(directory / "res_slicer.nii")
        # 当前队列的 NIfTI 物理单位为 mm；计数原始切除掩膜中所有正体素。
        volume = np.count_nonzero(np.asanyarray(resection.dataobj) > 0) * abs(np.linalg.det(resection.affine[:3, :3])) / 1000
        data.loc[indices, "overlap_fraction"] = aligned.overlap_fraction.to_numpy()
        data.loc[indices, "roi_resected_volume_ml"] = aligned.overlap_voxels.to_numpy() * atlas_voxel_ml
        data.loc[indices, "roi_volume_ml"] = aligned.roi_voxels.to_numpy() * atlas_voxel_ml
        data.loc[indices, "resection_volume_ml"] = volume
        local = data.loc[indices]
        n_resected = int(local.resected.sum())
        data.loc[indices, "n_resected_rois"] = n_resected
        temporal = local.temporal.eq(1)
        subject_features.append({
            "sub_id": subject, "resection_volume_ml": volume, "n_resected_rois": n_resected,
            "n_temporal_resected": int(local.loc[temporal, "resected"].sum()),
            "n_extratemporal_resected": int(local.loc[~temporal, "resected"].sum()),
            "temporal_overlap_ml": local.loc[temporal, "roi_resected_volume_ml"].sum(),
            "extratemporal_overlap_ml": local.loc[~temporal, "roi_resected_volume_ml"].sum(),
        })
    return data, pd.DataFrame(subject_features)


def homologous_pairs(data):
    """每个被试×同名区域只保留单侧切除的一对；双侧都切除不作为对照。"""
    pair_counts = data.groupby(["sub_id", "pair_name"]).resected.transform("sum")
    paired = data.loc[pair_counts == 1].copy()
    excluded = data.loc[pair_counts == 2, ["sub_id", "pair_name"]].drop_duplicates()
    excluded["reason"] = "both_hemispheres_resected"
    return paired, excluded


def compare_metric(data, metric, age_mean, analysis="resection"):
    """全模态统一缩放改善拟合数值条件，所有输出均还原为原指标单位。"""
    values = data[metric].to_numpy()
    center, scale = values.mean(), values.std(ddof=0)
    spec = ANALYSES[analysis]
    predictor, groups = spec["predictor"], spec["groups"]
    optimizer = OPTIMIZER
    formula = f"value_scaled ~ {predictor} + age_centered + C(sex)" + spec["fixed"]
    result = {
        "metric": metric, "analysis": analysis, "predictor": predictor,
        "status": "ok", "n_subjects": data.sub_id.nunique(), "n_observations": len(data),
        "n_subjects_with_both_groups": int(data.groupby("sub_id")[predictor].nunique().eq(2).sum()),
        "n_rois_per_subject": data.roi_id.nunique() if analysis == "resection" else np.nan,
        "n_unique_rois": data.roi_id.nunique(),
        "n_homologous_pairs": len(data) // 2 if analysis == "homologous" else np.nan,
        "n_resected": int(data.resected.sum()),
        "n_unresected": int((data.resected == 0).sum()),
        "group_zero": groups[0], "group_one": groups[1],
        "n_group_zero": int(data[predictor].eq(0).sum()), "n_group_one": int(data[predictor].eq(1).sum()),
        "estimate": np.nan, "standard_error": np.nan,
        "ci_lower": np.nan, "ci_upper": np.nan, "wald_z": np.nan,
        "p_value": np.nan, "q_fdr": np.nan, "significant_fdr": False,
        "direction": "", "converged": False, "fit_warning": "",
        "hessian_warning": False, "variance_boundary_warning": False,
        "information_min_eigenvalue": np.nan,
        "adjusted_mean_unresected": np.nan, "adjusted_mean_resected": np.nan,
        "mean_ci_lower_unresected": np.nan, "mean_ci_upper_unresected": np.nan,
        "mean_ci_lower_resected": np.nan, "mean_ci_upper_resected": np.nan,
        "subject_intercept_variance": np.nan, "subject_slope_variance": np.nan,
        "residual_variance": np.nan,
        "scaling_center": center, "scaling_sd": scale, "age_center": age_mean,
        "reference_male_fraction": data.drop_duplicates("sub_id").sex.eq("Male").mean(),
        "reference_roi_weights": ("population ROI random effect zero" if analysis == "temporal"
                                  else "equal weight for observed anatomical categories; random effects zero"),
        "contrast": f"{groups[1]} - {groups[0]}", "test": "two-sided Wald normal approximation",
        "fdr_method": "BH across all planned tests within modality", "fdr_family_size": FDR_SIZE,
        "ci_type": "pointwise 95% Wald; not multiplicity adjusted",
        "formula": formula, "random_effects": "independent subject intercept and group slope",
        "optimizer": optimizer, "estimation": "REML",
    }
    adjusted = values.copy()
    adjustment = "none"
    marginal = None
    if scale == 0:
        result.update(status="constant", test="not applicable: constant metric",
                      fit_warning=f"All ROI values equal {center:g}")
    else:
        model_data = data.assign(value_scaled=(values - center) / scale)
        # 一次明确的拟合；不根据 p 值改模型，也不循环更换优化器。
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                if analysis == "temporal":
                    # 颞叶类别由 ROI 决定，不能再加 ROI 固定效应；用跨被试共享的 ROI 随机截距。
                    # 无颞叶 ROI 的被试不生成全零斜率列；Z Zᵀ 不变，避免边界方差下的奇异求解。
                    temporal_subjects = model_data.loc[model_data.temporal.eq(1), "sub_id"].unique()
                    slope_formula = "0 + " + " + ".join(
                        f"I(temporal * (sub_id == {subject!r}))" for subject in temporal_subjects)
                    model = smf.mixedlm(formula, model_data, groups=np.ones(len(model_data)), re_formula="0",
                                        vc_formula={"subject": "0 + C(sub_id)", "roi": "0 + C(roi_id)",
                                                    "subject_temporal": slope_formula})
                    result["random_effects"] = "crossed subject/ROI intercepts; independent subject temporal slope"
                    # 此交叉模型的三个方差分量使用统一起点。
                    start = MixedLMParams.from_components(fe_params=np.zeros(model.k_fe),
                        cov_re=np.empty((0, 0)), vcomp=np.full(model.k_vc, 0.1))
                else:
                    components = {"resection_slope": "0 + resected"}
                    if analysis == "homologous":
                        components["subject_pair"] = "0 + C(pair_name)"
                        result["random_effects"] += "; subject-specific homologous pair intercept"
                    model = smf.mixedlm(formula, model_data, groups="sub_id", re_formula="1", vc_formula=components)
                    start = None
                fit = model.fit(start_params=start, reml=True, method=optimizer, maxiter=500, disp=False)
                # 使用最终完整信息矩阵判断推断，不因搜索途中的 singular 警告直接剔除。
                hessian, _ = model.hessian(fit.params_object)
                result["information_min_eigenvalue"] = float(np.linalg.eigvalsh(-hessian).min())
                result["converged"] = bool(fit.converged)
                result["hessian_warning"] = any("Hessian matrix" in str(w.message) for w in caught)
                result["variance_boundary_warning"] = any("boundary" in str(w.message) for w in caught)
                if not fit.converged:
                    result["status"] = "not_converged"
                elif result["information_min_eigenvalue"] <= 0:
                    result["status"] = "invalid_hessian"
                elif not np.isfinite(fit.bse_fe[predictor]):
                    result["status"] = "invalid_inference"
                else:
                    beta = fit.fe_params.to_numpy()
                    covariance = fit.cov_params().loc[fit.fe_params.index, fit.fe_params.index].to_numpy()
                    group_index = fit.fe_params.index.get_loc(predictor)
                    estimate = beta[group_index] * scale
                    se = fit.bse_fe[predictor] * scale
                    variance_components = dict(zip(model.exog_vc.names, fit.vcomp * scale**2))
                    critical = norm.ppf(0.975)
                    result.update(
                        estimate=estimate, standard_error=se,
                        ci_lower=estimate - critical * se, ci_upper=estimate + critical * se,
                        wald_z=estimate / se, p_value=2 * norm.sf(abs(estimate / se)),
                        direction=f"{groups[1]} > {groups[0]}" if estimate > 0 else f"{groups[1]} < {groups[0]}",
                        subject_intercept_variance=(fit.cov_re.iloc[0, 0] * scale**2 if fit.cov_re.size
                                                    else variance_components["subject"]),
                        subject_slope_variance=variance_components.get("resection_slope", variance_components.get("subject_temporal")),
                        variance_components=json.dumps(variance_components),
                        residual_variance=fit.scale * scale**2,
                    )
                    # 配对/颞叶子集中每人 ROI 数不同；参考年龄、性别按被试等权，解剖类别等权。
                    reference = model.exog.mean(axis=0)
                    reference[group_index] = 0
                    reference[fit.fe_params.index.get_loc("age_centered")] = 0
                    subject_covariates = data.drop_duplicates("sub_id")
                    for j, name in enumerate(fit.fe_params.index):
                        if name.startswith("C(sex)[T."):
                            reference[j] = subject_covariates.sex.eq(name[len("C(sex)[T."):-1]).mean()
                        elif name.startswith("C(hemisphere)["):
                            reference[j] = 0.5
                        elif spec["region"] and name.startswith(f"C({spec['region']})["):
                            reference[j] = 1 / data[spec["region"]].nunique()
                    # 只减固定的年龄/性别/ROI 项，保留切除效应、被试随机效应和残差。
                    nuisance = model.exog @ beta - beta[group_index] * data[predictor].to_numpy()
                    adjusted = values - (nuisance - reference @ beta) * scale
                    adjustment = "fixed_nuisance_effects_to_common_reference"
                    marginal = []
                    for group in (0, 1):
                        contrast = reference.copy()
                        contrast[group_index] = group
                        mean = center + (contrast @ beta) * scale
                        mean_se = np.sqrt(contrast @ covariance @ contrast) * scale
                        low, high = mean - critical * mean_se, mean + critical * mean_se
                        marginal.append((mean, low, high))
                        result[f"adjusted_mean_group{group}"] = mean
                        result[f"mean_ci_lower_group{group}"] = low
                        result[f"mean_ci_upper_group{group}"] = high
                        if analysis == "resection":
                            suffix = groups[group].lower()
                            result[f"adjusted_mean_{suffix}"] = mean
                            result[f"mean_ci_lower_{suffix}"] = low
                            result[f"mean_ci_upper_{suffix}"] = high
            except (np.linalg.LinAlgError, ValueError) as exc:
                result.update(status="fit_failed", fit_warning=str(exc))
        notes = list(dict.fromkeys(str(item.message) for item in caught))
        result["fit_warning"] = " | ".join(filter(None, [result["fit_warning"], *notes]))

    plot_data = data[["sub_id", predictor, "age", "sex"]].assign(
        raw_value=values, adjusted_value=adjusted,
    ).groupby(["sub_id", predictor, "age", "sex"], as_index=False).agg(
        raw_mean=("raw_value", "mean"), adjusted_mean=("adjusted_value", "mean"),
        n_rois=("raw_value", "size"),
    )
    plot_data["comparison_group"] = plot_data[predictor]
    plot_data["group"] = plot_data[predictor].map(dict(enumerate(groups)))
    plot_data["analysis"] = analysis
    plot_data["metric"] = metric
    plot_data["adjustment"] = adjustment
    return result, plot_data, marginal


def figure_axes():
    """统一窄长版式；图内仅保留轴、数据和右上角统计标注。"""
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 9, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#737373", "axes.linewidth": 0.7,
        "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.grid": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig, ax = plt.subplots(figsize=(3.25, 4.7))
    fig.subplots_adjust(left=0.31, right=0.97, bottom=0.16, top=0.97)
    ax.grid(False)
    return fig, ax


def sparse_ticks(ax, axes=("x", "y")):
    """仅在自动轴范围的 5%/95% 位置标数值，不裁掉两端数据。"""
    for name in axes:
        limits = getattr(ax, f"get_{name}lim")()
        ticks = np.asarray(limits[0]) + np.array([0.05, 0.95]) * (limits[1] - limits[0])
        getattr(ax, f"set_{name}ticks")(ticks)
        getattr(ax, f"set_{name}lim")(limits)
        precision = 4 if f"{ticks[0]:.3g}" == f"{ticks[1]:.3g}" else 3
        getattr(ax, f"{name}axis").set_major_formatter(
            FuncFormatter(lambda value, _, digits=precision: f"{value:.{digits}g}"))
        if name == "x":
            labels = ax.get_xticklabels()
            labels[0].set_ha("left")
            labels[-1].set_ha("right")


def statistic_note(ax, result, correlation=False):
    """显示原 CSV 的 FDR 校正值；不可估计项保留 NA。"""
    q = result["q_fdr"]
    ptext = f"{q:.3g}" if np.isfinite(q) else "NA"
    text = f"p = {ptext} (FDR corrected)"
    if correlation:
        rho = result["rho"]
        text += "\n" + (f"ρ = {rho:.3f}" if np.isfinite(rho) else "ρ = NA")
    ax.text(0.97, 0.98, text, transform=ax.transAxes, ha="right", va="top",
            fontsize=7.7, color="#454545", linespacing=1.5,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5})


def draw_comparison(result, points, marginal, modality, output):
    """半小提琴、细箱、被试散点和配对线；浅橙表示切除侧或颞叶组。"""
    fig, ax = figure_axes()
    metric = result["metric"]
    groups = ANALYSES[result["analysis"]]["groups"]
    paired = points.pivot(index="sub_id", columns="comparison_group", values="adjusted_mean")
    jitter = np.random.default_rng(7).uniform(-0.035, 0.035, len(paired))
    for i, (_, row) in enumerate(paired.iterrows()):
        if pd.notna(row[0]) and pd.notna(row[1]):
            ax.plot([0.15 + jitter[i], 1.15 + jitter[i]], [row[0], row[1]],
                    color="#B4B4B4", linewidth=0.6, alpha=0.55, zorder=1)
    for group, fill, edge in ((0, "#D2D3D4", "#919395"), (1, "#F3C2A9", "#C78D6D")):
        present = paired[group].notna().to_numpy()
        values = paired.loc[present, group].to_numpy()
        center = group - 0.04
        # 恒定 degree 没有可估计密度，不制造小提琴宽度或纵向噪声。
        if np.ptp(values) > 0:
            violin = ax.violinplot(values, positions=[center], widths=0.62,
                                  showmeans=False, showmedians=False, showextrema=False)
            body = violin["bodies"][0]
            vertices = body.get_paths()[0].vertices
            vertices[:, 0] = np.minimum(vertices[:, 0], center)
            body.set_facecolor(fill)
            body.set_edgecolor("none")
            body.set_alpha(0.8)
        ax.boxplot(values, positions=[group + 0.015], widths=0.075, patch_artist=True,
                   showfliers=False, manage_ticks=False,
                   boxprops={"facecolor": fill, "edgecolor": edge, "linewidth": 0.8},
                   medianprops={"color": edge, "linewidth": 1.2},
                   whiskerprops={"color": edge, "linewidth": 0.8},
                   capprops={"color": edge, "linewidth": 0.8})
        ax.scatter(group + 0.15 + jitter[present], values, s=19, color=edge,
                   edgecolor="white", linewidth=0.4, alpha=0.9, zorder=3)
    ax.set_xticks([0, 1], [name.replace(" ", "\n") for name in groups])
    ax.set_xlim(-0.43, 1.4)
    unit = "edges" if metric == "degree" else "dimensionless"
    ax.set_ylabel(f"{METRICS[metric]} ({unit})")
    ax.margins(y=0.24)
    if result["status"] == "constant":
        value = points.adjusted_mean.iloc[0]
        ax.set_ylim(value - 0.5, value + 0.5)
    sparse_ticks(ax, ("y",))
    statistic_note(ax, result)
    for extension in ("pdf", "png"):
        fig.savefig(output / f"{metric}.{extension}", dpi=600)
    plt.close(fig)


def correlation_result(data, metric, predictor, roi_level=False):
    """偏 Spearman：average-rank 后调整协变量，Freedman–Lane 被试整块置换。"""
    # 干扰变量与置换：https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/
    # 整块交换：https://fsl.fmrib.ox.ac.uk/fsl/docs/statistics/palm/exchangeability_blocks.html
    order = ["sub_id", "roi_id"] if roi_level else ["sub_id"]
    frame = data.sort_values(order).reset_index(drop=True).copy()
    n_subjects = frame.sub_id.nunique()
    n_observations = len(frame)
    permutations, seed = 9999, 20261208
    x = frame[predictor].to_numpy(dtype=float)
    y = frame[metric].to_numpy(dtype=float)
    x_rank = rankdata(x, method="average")
    y_rank = rankdata(y, method="average")
    frame["age_rank"] = rankdata(frame.age.to_numpy(), method="average")
    formula = "1 + age_rank + C(sex)" + (" + C(roi_id)" if roi_level else "")
    design = np.asarray(dmatrix(formula, frame, return_type="dataframe"))
    # 用设计矩阵的列空间定义投影；共线列不额外消耗残差自由度。
    q, r, _ = qr(design, mode="economic", pivoting=True)
    q = q[:, :np.linalg.matrix_rank(r)]
    x_res = x_rank - q @ (q.T @ x_rank)
    y_res = y_rank - q @ (q.T @ y_rank)
    result = {
        "metric": metric, "analysis": "correlation", "predictor": predictor,
        "rho": np.nan, "p_value": np.nan, "q_fdr": np.nan,
        "significant_fdr": False, "status": "ok",
        "n_subjects": n_subjects, "n_observations": n_observations,
        "n_rois_per_subject": frame.roi_id.nunique() if roi_level else 1,
        "scope": "roi" if roi_level else "subject",
        "response_definition": "ROI GT" if roi_level else "mean GT over resected ROIs",
        "roi_selection": (f"all {frame.roi_id.nunique()} atlas ROIs, including zero resection fractions"
                          if roi_level else "resected ROIs"),
        "test": "two-sided Freedman-Lane permutation partial Spearman",
        "permutations": permutations, "permutation_seed": seed,
        "permutation_unit": "whole subject; ROI order preserved" if roi_level else "subject",
        "rank_method": "average", "nuisance_formula": formula,
        "nuisance_rank": q.shape[1], "permutation_exceedances": np.nan,
        "fdr_method": "BH within modality", "fdr_family_size": FDR_SIZE,
    }
    if np.ptp(y) == 0:
        y_res = np.zeros_like(y_res)
        result.update(status="constant", test="not applicable: constant metric", permutations=0)
    elif np.ptp(x) == 0:
        x_res = np.zeros_like(x_res)
        result.update(status="constant_predictor", test="not applicable: constant predictor", permutations=0)
    elif (np.linalg.norm(x_res) <= 1e-12 * np.linalg.norm(x_rank)
          or np.linalg.norm(y_res) <= 1e-12 * np.linalg.norm(y_rank)):
        result.update(status="constant_after_adjustment",
                      test="not applicable: no residual rank variation", permutations=0)
    else:
        x_norm = np.linalg.norm(x_res)
        observed = float(np.clip(x_res @ y_res / (x_norm * np.linalg.norm(y_res)), -1, 1))
        # 数据按 subject/ROI 排好；每次交换整名被试的残差向量，不拆散 ROI。
        blocks = y_res.reshape(n_subjects, -1)
        rng = np.random.default_rng(seed)
        exceedances = 0
        for start in range(0, permutations, 256):
            batch_size = min(256, permutations - start)
            indices = np.stack([rng.permutation(n_subjects) for _ in range(batch_size)])
            permuted = blocks[indices].reshape(batch_size, n_observations).T
            # FL 的伪响应为 reduced fitted + permuted residual。
            # 再残差化时 reduced fitted 被投影消掉，所以只需投影置换残差。
            permuted = permuted - q @ (q.T @ permuted)
            correlations = (x_res @ permuted) / (x_norm * np.linalg.norm(permuted, axis=0))
            # 同值置换在浮点误差范围内也计入双侧尾部。
            exceedances += np.count_nonzero(np.abs(correlations) >= abs(observed) - 1e-12)
        result.update(rho=observed, p_value=(exceedances + 1) / (permutations + 1),
                      permutation_exceedances=int(exceedances))

    columns = ["sub_id", "age", "sex"] + (["roi_id"] if roi_level else [])
    points = frame[columns].copy()
    points["metric"] = metric
    points["analysis"] = "correlation"
    points["predictor"] = predictor
    points["raw_x"] = x
    points["raw_y"] = y
    points["x_rank_residual"] = x_res
    points["y_rank_residual"] = y_res
    return result, points


def subject_bootstrap_band(points, line_x):
    """趋势线的 95% 逐点带：整被试重采样 10000 次，保留被试内全部 ROI。"""
    x, y = points.x_rank_residual.to_numpy(), points.y_rank_residual.to_numpy()
    # OLS 充分统计量与重复拼接整名被试的全部观测完全等价，节省重绘时间。
    totals = points.assign(n=1, sx=x, sy=y, sxx=x*x, sxy=x*y).groupby(
        "sub_id", sort=False)[["n", "sx", "sy", "sxx", "sxy"]].sum().to_numpy()

    def predict(indices):
        n, sx, sy, sxx, sxy = totals[indices].sum(axis=0)
        slope = (sxy - sx*sy/n) / (sxx - sx*sx/n)
        return (sy - slope*sx) / n + slope * line_x

    interval = bootstrap((np.arange(len(totals)),), predict, vectorized=False,
                         method="percentile", confidence_level=0.95,
                         n_resamples=10000, random_state=7).confidence_interval
    return interval.low, interval.high


def draw_correlation(result, points, modality, output):
    """灰色 regplot 和整被试 bootstrap 阴影；原偏 Spearman ρ/FDR 不变。"""
    fig, ax = figure_axes()
    metric, predictor = result["metric"], result["predictor"]
    roi_level = result["scope"] == "roi"
    x, y = points.x_rank_residual.to_numpy(), points.y_rank_residual.to_numpy()
    estimable = result["status"] == "ok"
    sns.regplot(x=x, y=y, ax=ax, ci=None, fit_reg=estimable, color="#777777",
                scatter_kws={"s": 6 if roi_level else 22, "alpha": 0.24 if roi_level else 0.8,
                             "edgecolor": "none"},
                line_kws={"color": "#565656", "linewidth": 1.2})
    if estimable:
        line_x = np.linspace(x.min(), x.max(), 300)
        low, high = subject_bootstrap_band(points, line_x)
        ax.fill_between(line_x, low, high, color="#B7B7B7", alpha=0.35, linewidth=0, zorder=1)
    predictor_labels = {"resection_volume_ml": "Resection volume", "n_resected_rois": "Resected ROI count",
                        "overlap_fraction": "ROI resection fraction"}
    ax.set_xlabel(f"{predictor_labels[predictor]} (rank)")
    ax.set_ylabel(f"{METRICS[metric]} (rank)")
    ax.margins(x=0.08, y=0.24)
    if result["status"] == "constant":
        ax.set_ylim(-0.5, 0.5)
    sparse_ticks(ax)
    statistic_note(ax, result, correlation=True)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{predictor}_{metric}.{extension}", dpi=600)
    plt.close(fig)


def run_analysis(root, modality, atlas="aal2"):
    """同一统计流程按图谱运行；AAL2 默认路径保持原样。"""
    prefix = "" if atlas == "aal2" else f"{atlas}_"
    network = prefix + NETWORKS[modality]
    is_meg = modality.startswith("meg_")
    output = root / "derivatives" / f"{network}_comparisons"
    correlation_output = root / "derivatives" / f"{network}_correlation"
    output.mkdir(exist_ok=True)
    correlation_output.mkdir(exist_ok=True)
    data, subjects, age_mean = load_subjects(root, modality, atlas)
    # 解剖信息每人每 ROI 只算一次；多个频段不能重复计入切除脑区数。
    anatomy, features = add_resection_features(data.drop_duplicates(["sub_id", "roi_id"]), root, atlas)
    feature_columns = [column for column in anatomy if column not in data]
    data = data.merge(anatomy[["sub_id", "roi_id", *feature_columns]], on=["sub_id", "roi_id"], how="left")
    paired_data, _ = homologous_pairs(anatomy)
    subject_pair_counts = paired_data.groupby("sub_id").size().div(2).rename("n_homologous_pairs")
    features = features.merge(subject_pair_counts, on="sub_id", how="left")
    subjects = subjects.merge(features, on="sub_id", how="left")
    subjects["atlas"] = atlas
    subjects.to_csv(output / "subjects.csv", index=False, encoding="utf-8-sig")
    subjects.to_csv(correlation_output / "subjects.csv", index=False, encoding="utf-8-sig")
    anatomy[["roi_id", "roi_label", "pair_name", "hemisphere", "temporal"]].drop_duplicates().assign(
        atlas=atlas, temporal_definition_source=TEMPORAL_SOURCES[atlas]).to_csv(
        output / "region_definitions.csv", index=False, encoding="utf-8-sig")
    anatomy[["sub_id", "roi_id", "roi_label", "resected", "temporal", "overlap_fraction",
          "roi_resected_volume_ml", "roi_volume_ml"]].to_csv(output / "resection_regions.csv", index=False, encoding="utf-8-sig")
    data[["band", "frequency_range_hz"]].drop_duplicates().to_csv(
        output / "bands.csv", index=False, encoding="utf-8-sig")
    results, plot_tables, margins, directories = [], [], [], []
    for band, band_data in data.groupby("band", sort=False):
        print(f"{network}/{band}: computing statistics", flush=True)
        frequency_range = band_data.frequency_range_hz.iloc[0]
        comparison_dir = output / band if is_meg else output
        correlation_dir = correlation_output / band if is_meg else correlation_output
        comparison_dir.mkdir(exist_ok=True)
        correlation_dir.mkdir(exist_ok=True)
        paired_data, excluded_pairs = homologous_pairs(band_data)
        datasets = {"resection": band_data, "homologous": paired_data,
                    "temporal": band_data.loc[band_data.resected == 1]}
        first_result = len(results)
        # 基础五项指标始终属于预设家族；degree 有变异时才增加相应检验。
        primary = PRIMARY + (["degree"] if band_data.degree.nunique() > 1 else [])
        for analysis, subset in datasets.items():
            directory = comparison_dir / ANALYSES[analysis]["folder"]
            directory.mkdir(exist_ok=True)
            if analysis == "homologous":
                excluded_pairs.to_csv(directory / "excluded_pairs.csv", index=False, encoding="utf-8-sig")
                subset[["sub_id", "pair_name", "roi_id", "roi_label", "resected"]].to_csv(
                    directory / "pairs.csv", index=False, encoding="utf-8-sig")
            for metric in METRICS:
                print(f"{network}/{band}: {analysis}/{metric}", flush=True)
                result, points, marginal = compare_metric(subset, metric, age_mean, analysis)
                results.append(result)
                plot_tables.append(points)
                margins.append(marginal)
                directories.append(directory)

        subject_data = band_data.loc[band_data.resected == 1].groupby("sub_id", as_index=False).agg(
            {**{metric: "mean" for metric in METRICS}, "age": "first", "sex": "first",
             "resection_volume_ml": "first", "n_resected_rois": "first"})
        for predictor in CORRELATION_FEATURES:
            roi_level = predictor == "overlap_fraction"
            for metric in METRICS:
                print(f"{network}/{band}: correlation/{predictor}/{metric}", flush=True)
                result, points = correlation_result(band_data if roi_level else subject_data, metric, predictor, roi_level)
                results.append(result)
                plot_tables.append(points)
                margins.append(None)
                directories.append(correlation_dir)
        for result, points in zip(results[first_result:], plot_tables[first_result:]):
            result.update(modality=modality, atlas=atlas, atlas_label=ATLAS_LABELS[atlas], network=network, band=band,
                          frequency_range_hz=frequency_range, included_in_fdr=result["metric"] in primary)
            points["modality"], points["band"], points["frequency_range_hz"] = modality, band, frequency_range
            points["atlas"] = atlas

    # 每个网络的全部频段统一校正；不可估计项内部以 1 占位，导出的 p/q 留空。
    indices = [i for i, result in enumerate(results) if result["included_in_fdr"]]
    pvalues = [results[i]["p_value"] if np.isfinite(results[i]["p_value"]) else 1 for i in indices]
    _, adjusted, _, _ = multipletests(pvalues, alpha=ALPHA, method="fdr_bh")
    for i, qvalue in zip(indices, adjusted):
        if np.isfinite(results[i]["p_value"]):
            results[i]["q_fdr"] = qvalue
            results[i]["significant_fdr"] = bool(qvalue < ALPHA)
    for result in results:
        result.update(fdr_family_size=len(indices), fdr_method="BH across all bands and planned tests within network")
    # 比较与相关各自保存汇总；MEG 另按频段保存图和明细。
    comparisons = [result for result in results if result["analysis"] != "correlation"]
    pd.DataFrame(comparisons).to_csv(output / "all_statistics.csv", index=False, encoding="utf-8-sig")
    correlations = [result for result in results if result["analysis"] == "correlation"]
    pd.DataFrame(correlations).to_csv(correlation_output / "statistics.csv", index=False, encoding="utf-8-sig")
    for directory in dict.fromkeys(directories):
        selected = [i for i, value in enumerate(directories) if value == directory]
        pd.DataFrame([results[i] for i in selected]).to_csv(directory / "statistics.csv", index=False, encoding="utf-8-sig")
        pd.concat([plot_tables[i] for i in selected], ignore_index=True).to_csv(
            directory / "plot_data.csv", index=False, encoding="utf-8-sig")
    for i, (result, points, marginal, directory) in enumerate(zip(results, plot_tables, margins, directories), 1):
        if result["analysis"] == "correlation":
            draw_correlation(result, points, modality, directory)
        else:
            draw_comparison(result, points, marginal, modality, directory)
        if i % 18 == 0:
            print(f"{network}: exported {i}/{len(results)} figures (PNG + PDF)", flush=True)
    significant = [f"{r['band']}/{r['analysis']}/{r['predictor']}/{r['metric']}" for r in results if r["significant_fdr"]]
    print(f"FDR q < {ALPHA}: {', '.join(significant) or 'none'}", flush=True)
    print(f"Output: {output}", flush=True)
    print(f"Correlations: {correlation_output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modality", required=True, choices=tuple(NETWORKS))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--atlas", choices=tuple(ATLAS_LABELS), default="aal2")
    args = parser.parse_args()
    run_analysis(args.root, args.modality, args.atlas)


if __name__ == "__main__":
    main()
