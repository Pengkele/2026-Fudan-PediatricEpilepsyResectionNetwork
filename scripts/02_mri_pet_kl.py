"""个体图谱配准，以及 MRI/PET 单特征对称 KL 相似网络。

运行：python scripts/02_mri_pet_kl.py --subjects sub-0001
PET 多图谱：python scripts/02_mri_pet_kl.py --atlas brainnetome --modalities pet
仅配准：python scripts/02_mri_pet_kl.py --subjects sub-0001 --register-only
依赖：numpy scipy nibabel antspyx

这里处理 T1 灰度/PET 摄取值，不能称为原始多形态特征 MIND。
采用 KDE 估计单特征分布，默认沿用 MIND 的 1/(1+双向KL之和)；
--similarity exp 则使用传统 KLS 的 exp(-双向KL之和)。
MIND: https://doi.org/10.1038/s41593-023-01376-7
KDE/KLS: https://doi.org/10.1371/journal.pone.0141840
PET 归一化: https://pmc.ncbi.nlm.nih.gov/articles/PMC10036828/
"""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.io import loadmat, savemat
from scipy.special import logsumexp
from scipy.stats import gaussian_kde


def register_atlas(subject_dir, atlas="aal2"):
    """同一个体 MRI 刚体配准；标签用最近邻插值保留整数编号。"""
    import ants

    fixed = ants.image_read(str(subject_dir / "t1_slicer.nii"))
    moving = ants.image_read(str(subject_dir / "mri_bst.nii"))
    atlas_image = ants.image_read(str(subject_dir / f"{atlas}_bst.nii"))
    registration = ants.registration(
        fixed=fixed,
        moving=moving,
        type_of_transform="Rigid",
        outprefix=str(subject_dir / f"{atlas}_bst_to_slicer_"),
        random_seed=0,
    )
    transformed = ants.apply_transforms(
        fixed=fixed,
        moving=atlas_image,
        transformlist=registration["fwdtransforms"],
        interpolator="nearestNeighbor",
    )
    ants.image_write(transformed.clone("unsigned int"),
                     str(subject_dir / f"{atlas}_slicer.nii"))


def kl_network(samples, similarity="inverse", grid_size=512):
    """在共同强度网格积分 Jeffreys divergence，避免按脑区独立标准化。"""
    # KDE 可直接处理 T1 量化后重复的灰度值，无需人工添加随机噪声。
    estimators = [gaussian_kde(values, bw_method="scott") for values in samples]
    margin = 4 * max(np.sqrt(kde.covariance[0, 0]) for kde in estimators)
    grid = np.linspace(min(x.min() for x in samples) - margin,
                       max(x.max() for x in samples) + margin, grid_size)
    log_pdf = np.stack([kde.logpdf(grid) for kde in estimators])
    # 将共同等距网格上的密度归一化为概率质量，在 log 空间计算保留尾部。
    log_probability = log_pdf - logsumexp(log_pdf, axis=1, keepdims=True)
    probability = np.exp(log_probability)
    divergence = np.zeros((len(samples), len(samples)))
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            divergence[i, j] = np.sum(
                (probability[i] - probability[j])
                * (log_probability[i] - log_probability[j])
            )
            divergence[j, i] = divergence[i, j]
    connectivity = (1 / (1 + divergence) if similarity == "inverse"
                    else np.exp(-divergence))
    # 导出的连接矩阵不含自连接，KL 矩阵对角线保持 0。
    np.fill_diagonal(connectivity, 0)
    return connectivity, divergence, grid, probability


def calculate_subject(subject_dir, similarity="inverse", grid_size=512, modalities=None, atlas="aal2"):
    """沿用所选图谱的标签顺序，在各模态原生采样格点上提取 ROI 强度。"""
    filenames = {"mri": "t1_slicer.nii", "pet": "pet_slicer.nii"}
    if modalities is None:
        # 本队列有仅 MRI 的被试；默认只计算当前已有的模态，不填补缺失 PET。
        modalities = [name for name, filename in filenames.items()
                      if (subject_dir / filename).is_file()]
    if not modalities:
        print(f"{subject_dir.name}: no MRI/PET input", flush=True)
        return
    prefix = "" if atlas == "aal2" else f"{atlas}_"
    metadata = loadmat(subject_dir / "conn" / f"{prefix}labels.mat", simplify_cells=True)
    roi_ids = np.asarray(metadata["roi_ids"], dtype=int).reshape(-1)
    labels = np.asarray(metadata["labels"], dtype=object).reshape(-1)
    atlas_image = nib.load(subject_dir / f"{atlas}_slicer.nii")

    for modality in modalities:
        filename = filenames[modality]
        image = nib.load(subject_dir / filename)
        # 两幅图像已在 slicer 物理空间；仅重采样标签，不平滑或插值强度。
        atlas_native = resample_from_to(atlas_image, image, order=0)
        regions = np.asarray(atlas_native.dataobj, dtype=int)
        values = image.get_fdata()
        brain = np.isin(regions, roi_ids)
        if modality == "mri":
            offset, scale = values[brain].mean(), values[brain].std()
            normalization = f"zscore over all retained {atlas} voxels"
        else:
            offset, scale = 0.0, values[brain].mean()
            normalization = f"divide by mean uptake over retained {atlas} voxels"
        # 统一的线性强度变换不会改变理论 KL；绝不逐 ROI 消除均值差异。
        values = (values - offset) / scale
        samples = [values[regions == roi_id] for roi_id in roi_ids]
        connectivity, divergence, grid, probability = kl_network(
            samples, similarity, grid_size
        )
        savemat(subject_dir / "conn" / f"{prefix}{modality}_kl.mat", {
            "connectivity": connectivity,
            "kl_symmetric": divergence,
            "labels": labels[:, None],
            "roi_ids": roi_ids[:, None],
            "n_voxels": np.array([len(x) for x in samples])[:, None],
            "modality": modality,
            "atlas": atlas,
            "method": "single-feature KDE symmetric KL similarity",
            "similarity_transform": ("1/(1+KL_pq+KL_qp)" if similarity == "inverse"
                                     else "exp(-KL_pq-KL_qp)"),
            "normalization": normalization,
            "normalization_offset": offset,
            "normalization_scale": scale,
            "kde_bandwidth": "scott",
            "intensity_grid": grid,
            "roi_probability": probability,
            "input_image": filename,
        }, do_compression=True)
        print(f"{subject_dir.name}: conn/{prefix}{modality}_kl.mat", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--derivatives", type=Path,
                        default=Path(__file__).resolve().parents[1] / "derivatives")
    parser.add_argument("--subjects", nargs="+", help="例如 sub-0001 sub-0002；默认全部")
    parser.add_argument("--atlas", choices=("aal2", "brainnetome", "aicha", "hammers95"),
                        default="aal2", help="图谱名称；默认 AAL2 沿用原文件名")
    parser.add_argument("--modalities", nargs="+", choices=("mri", "pet"),
                        help="默认处理已有 MRI/PET；也可仅指定 mri 或 pet")
    parser.add_argument("--register-only", action="store_true", help="只生成所选图谱的 *_slicer.nii")
    parser.add_argument("--register", action="store_true", help="计算 KL 前重新配准图谱")
    parser.add_argument("--similarity", choices=("inverse", "exp"), default="inverse")
    parser.add_argument("--grid-size", type=int, default=512, help="KDE 积分网格点数")
    args = parser.parse_args()
    subjects = ([args.derivatives / name for name in args.subjects]
                if args.subjects else sorted(args.derivatives.glob("sub-*")))
    for subject_dir in subjects:
        if args.register or args.register_only:
            register_atlas(subject_dir, args.atlas)
            print(f"{subject_dir.name}: {args.atlas}_slicer.nii", flush=True)
        if not args.register_only:
            calculate_subject(subject_dir, args.similarity, args.grid_size, args.modalities, args.atlas)


if __name__ == "__main__":
    main()
