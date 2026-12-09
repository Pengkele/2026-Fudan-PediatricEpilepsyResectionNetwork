"""PET 一级图谱稳健性：Brainnetome、AICHA、Hammers95。

运行：python scripts/05_pet_atlas_robustness.py
单人：python scripts/05_pet_atlas_robustness.py --subjects sub-0001
先由 MATLAB 准备个体图谱，再在独立 Python 环境复用 02/03 的连接和图指标算法。
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib
import os
from pathlib import Path
import subprocess


ATLASES = {"brainnetome": "Brainnetome", "aicha": "AICHA", "hammers95": "Hammers95"}
MATLAB = "E:/Software/matlab_R2020a/bin/win64/MATLAB.exe"


def matlab_cell(values):
    """将固定目录名/图谱名传给 MATLAB，单引号按 MATLAB 字符串规则转义。"""
    return "{" + ",".join("'" + value.replace("'", "''") + "'" for value in values) + "}"


def calculate_pet(job):
    """各被试、各图谱独立输出，复用原来的连接和节点指标算法。"""
    directory, atlas = job
    kl = importlib.import_module("02_mri_pet_kl")
    graph = importlib.import_module("03_graph_resection")
    kl.calculate_subject(directory, modalities=["pet"], atlas=atlas)
    graph.process_subject(directory, ["pet_kl"], 1.0, "positive", atlas=atlas)
    print(f"{directory.name} / {atlas}: PET first level complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+", help="默认全部有 PET 的被试")
    parser.add_argument("--atlases", nargs="+", choices=tuple(ATLASES), default=list(ATLASES))
    parser.add_argument("--metrics-only", action="store_true", help="复用已准备的个体图谱，只重算 PET 连接及 GT")
    parser.add_argument("--workers", type=int, default=4, help="并行被试任务数，默认 4")
    args = parser.parse_args()
    scripts = Path(__file__).resolve().parent
    derivatives = scripts.parent / "derivatives"
    subjects = args.subjects or sorted(path.parent.name for path in derivatives.glob("sub-*/pet_slicer.nii"))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "2"

    # MATLAB 只处理图谱，避免其 DLL 搜索环境干扰 Anaconda 的 SciPy。
    scripts_literal = scripts.as_posix().replace("'", "''")
    expression = (f"addpath('{scripts_literal}'); pet_prepare_robustness_atlases("
                  f"{matlab_cell(subjects)}, {matlab_cell([ATLASES[key] for key in args.atlases])});")
    if not args.metrics_only:
        print(f"Preparing {len(subjects)} subjects / {len(args.atlases)} atlases", flush=True)
        subprocess.run([MATLAB, "-batch", expression, "-logfile", str(derivatives / "pet_atlas_robustness.log")],
                       check=True, creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    jobs = [(derivatives / subject, atlas) for atlas in args.atlases for subject in subjects]
    print(f"Computing {len(jobs)} PET networks / {args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(calculate_pet, jobs))
    print(f"PET first level complete: {len(subjects)} subjects / {len(args.atlases)} atlases", flush=True)


if __name__ == "__main__":
    main()
