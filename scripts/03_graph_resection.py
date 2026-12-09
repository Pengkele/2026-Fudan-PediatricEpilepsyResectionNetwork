"""计算个体图谱切除映射和各模态的节点图论指标。

用法：
    python scripts/03_graph_resection.py --subjects sub-0001
    python scripts/03_graph_resection.py --density 0.2
    python scripts/03_graph_resection.py --atlas brainnetome --modalities pet_kl

默认保留所有正权边；--density 以全部可能无向边为分母，保留最强的指定比例。
AEC 的负边默认不进入图，可用 --negative absolute 分析绝对连接强度。
原始连接文件不被改写；指标矩阵均为 节点 × 频带，MRI/PET 只有一列。
"""

import argparse
from pathlib import Path

import networkx as nx
import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from scipy.io import loadmat, savemat


MODALITIES = ("meg_aec", "meg_pli", "meg_ciplv", "pet_kl", "mri_kl")


def resection_mapping(subject, roi_ids, atlas="aal2"):
    """在个体图谱网格上计算交集；任一切除体素与脑区相交即记为 1。"""
    atlas_img = nib.load(subject / f"{atlas}_slicer.nii")
    atlas = np.asarray(atlas_img.dataobj, dtype=np.int32)
    # 两幅图已在 Slicer 空间；这里只统一体素网格，不重新做解剖配准。
    res_img = resample_from_to(
        nib.load(subject / "res_slicer.nii"), atlas_img, order=0,
        mode="constant", cval=0,
    )
    resected = np.asarray(res_img.dataobj) > 0
    voxel_count = np.array([np.count_nonzero(atlas == roi) for roi in roi_ids])
    overlap = np.array([
        np.count_nonzero(resected & (atlas == roi)) for roi in roi_ids
    ])
    # 图谱中缺失脑区的比例保留 NaN，不能把未知覆盖率写成 0。
    fraction = np.divide(
        overlap, voxel_count, out=np.full(len(roi_ids), np.nan),
        where=voxel_count > 0,
    )
    return {
        "resected": (overlap > 0).astype(np.uint8),
        "overlap_voxels": overlap,
        "roi_voxels": voxel_count,
        "overlap_fraction": fraction,
    }


def graph_weights(connectivity, density, negative):
    """保留节点顺序，去自连接，再按指定规则处理负边与连接密度。"""
    weights = np.array(connectivity, dtype=float, copy=True)
    weights = np.abs(weights) if negative == "absolute" else np.maximum(weights, 0)
    np.fill_diagonal(weights, 0)
    if density < 1:
        rows, cols = np.triu_indices(len(weights), 1)
        values = weights[rows, cols]
        candidates = np.flatnonzero(values > 0)
        # 并列边按节点顺序选择，保证同一输入重复运行得到相同网络。
        ranked = candidates[np.argsort(-values[candidates], kind="stable")]
        keep = ranked[:int(np.floor(density * len(values)))]
        sparse = np.zeros_like(weights)
        sparse[rows[keep], cols[keep]] = values[keep]
        weights = sparse + sparse.T
    return weights


def node_metrics(weights):
    """连接强度用于聚类/强度，1 / 强度用于最短路径类指标。"""
    graph = nx.from_numpy_array(weights)
    for _, _, edge in graph.edges(data=True):
        edge["distance"] = 1.0 / edge["weight"]

    n = len(weights)
    clustering = nx.clustering(graph, weight="weight")
    betweenness = nx.betweenness_centrality(graph, weight="distance", normalized=True)
    closeness = nx.closeness_centrality(graph, distance="distance", wf_improved=True)
    efficiency = np.zeros(n)
    # 不连通节点的贡献为 0，分母仍是全部其他节点数，保留孤立节点。
    for node, distances in nx.all_pairs_dijkstra_path_length(graph, weight="distance"):
        efficiency[node] = sum(1.0 / d for other, d in distances.items() if other != node) / (n - 1)
    return {
        "degree": np.array([graph.degree(i) for i in range(n)]),
        "strength": weights.sum(axis=1),
        "clustering": np.array([clustering[i] for i in range(n)]),
        "betweenness": np.array([betweenness[i] for i in range(n)]),
        "closeness": np.array([closeness[i] for i in range(n)]),
        "nodal_efficiency": efficiency,
    }


def process_subject(subject, modalities, density, negative, atlas="aal2"):
    prefix = "" if atlas == "aal2" else f"{atlas}_"
    label_data = loadmat(subject / "conn" / f"{prefix}labels.mat", simplify_cells=True)
    labels = np.atleast_1d(label_data["labels"]).astype(object)
    roi_ids = np.atleast_1d(label_data["roi_ids"]).astype(int)
    label_fields = {"labels": labels[:, None], "roi_ids": roi_ids[:, None]}
    mapping = resection_mapping(subject, roi_ids, atlas)
    savemat(subject / f"{prefix}res_roi.mat", {
        **label_fields, **{key: value[:, None] for key, value in mapping.items()},
        "atlas": atlas,
        "definition": "Any positive resection voxel overlapping the ROI; nearest-neighbor resampling",
    }, do_compression=True)

    output_dir = subject / "gt"
    output_dir.mkdir(exist_ok=True)
    # 默认分析已生成的模态；没有连续 MEG 的被试仍可计算 MRI/PET 指标。
    if modalities is None:
        modalities = [name for name in MODALITIES
                      if (subject / "conn" / f"{prefix}{name}.mat").exists()]
    for modality in modalities:
        directory = subject / "conn"
        data = loadmat(directory / f"{prefix}{modality}.mat", simplify_cells=True)
        # 依据 ROI 编号显式排列矩阵，不依赖各来源文件原有行列顺序。
        source_ids = np.atleast_1d(data["roi_ids"]).astype(int)
        index = {roi: i for i, roi in enumerate(source_ids)}
        order = [index[roi] for roi in roi_ids]
        connectivity = np.atleast_3d(data["connectivity"])[order][:, order, :]
        weights = np.stack([
            graph_weights(connectivity[:, :, band], density, negative)
            for band in range(connectivity.shape[2])
        ], axis=2)
        metrics = [node_metrics(weights[:, :, band]) for band in range(weights.shape[2])]
        n = len(roi_ids)
        result = {
            **label_fields,
            "atlas": atlas,
            **{key: np.column_stack([item[key] for item in metrics]) for key in metrics[0]},
            "bands": data.get("bands", np.array(["whole"], dtype=object)),
            "resected": mapping["resected"][:, None],
            "adjacency": weights,
            "density_requested": density,
            "density_actual": np.count_nonzero(weights, axis=(0, 1)) / (n * (n - 1)),
            "negative_policy": negative,
            "distance_definition": "1 / positive edge weight",
            "clustering_definition": "NetworkX weighted Onnela coefficient; normalized by maximum retained edge weight",
            "source_file": str(directory / f"{prefix}{modality}.mat"),
        }
        savemat(output_dir / f"gt_{prefix}{modality}.mat", result, do_compression=True)
        print(f"{subject.name}: gt_{prefix}{modality}.mat")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--subjects", nargs="+", help="被试目录名，如 sub-0001；默认全部被试")
    parser.add_argument("--atlas", choices=("aal2", "brainnetome", "aicha", "hammers95"),
                        default="aal2", help="图谱名称；默认 AAL2 沿用原文件名")
    parser.add_argument("--modalities", nargs="+", choices=MODALITIES,
                        help="默认分析该被试已生成的全部连接；也可明确指定")
    parser.add_argument("--density", type=float, default=1.0, help="保留最强边的目标密度，范围 (0, 1]；默认 1")
    parser.add_argument("--negative", choices=("positive", "absolute"), default="positive")
    args = parser.parse_args()
    derivatives = args.root / "derivatives"
    prefix = "" if args.atlas == "aal2" else f"{args.atlas}_"
    subjects = ([derivatives / name for name in args.subjects]
                if args.subjects else sorted(p.parent.parent for p in
                                             derivatives.glob(f"sub-*/conn/{prefix}labels.mat")))
    for subject in subjects:
        process_subject(subject, args.modalities, args.density, args.negative, args.atlas)


if __name__ == "__main__":
    main()
