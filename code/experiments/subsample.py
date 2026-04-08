import random
import shutil
from pathlib import Path

import numpy as np


def reconstruct_task_dir(task_dir: Path, output_task_dir: Path, k: int, rng: random.Random):
    selected_indices = sorted(rng.sample(range(20), k))

    output_task_dir.mkdir(parents=True, exist_ok=True)
    tuple_input_dir = task_dir / "tuple"
    tuple_output_dir = output_task_dir / "tuple"
    tuple_output_dir.mkdir(parents=True, exist_ok=True)

    for new_idx, old_idx in enumerate(selected_indices):
        shutil.copy(tuple_input_dir / f"{old_idx}.tuple", tuple_output_dir / f"{new_idx}.tuple")

    shutil.copy(tuple_input_dir / "all.tuple", tuple_output_dir / "all.tuple")
    shutil.copy(tuple_input_dir / "20.tuple", tuple_output_dir / f"{k}.tuple")

    old_matrix = np.loadtxt(task_dir / "step_matrix.csv", delimiter=",")
    selected_columns = selected_indices + [20]
    new_matrix = old_matrix[:, selected_columns]
    np.savetxt(output_task_dir / "step_matrix.csv", new_matrix, delimiter=",", fmt="%s")

    with open(task_dir / "test", "r", encoding="utf-8") as handle:
        test_lines = handle.readlines()
    new_test_lines = [test_lines[i] for i in selected_indices] + [test_lines[20]]
    with open(output_task_dir / "test", "w", encoding="utf-8") as handle:
        handle.writelines(new_test_lines)

    return selected_indices


def reconstruct_root(root_dir: str, output_root_dir: str, k: int, seed: int | None = None):
    rng = random.Random(seed)
    root_path = Path(root_dir)
    output_root_path = Path(output_root_dir)

    if output_root_path.exists():
        shutil.rmtree(output_root_path)
    output_root_path.mkdir(parents=True, exist_ok=True)

    selected_manifest = {}

    for benchmark_dir in sorted(root_path.iterdir()):
        if not benchmark_dir.is_dir():
            continue

        for task_dir in sorted(benchmark_dir.iterdir()):
            if not task_dir.is_dir():
                continue

            output_task_dir = output_root_path / benchmark_dir.name / task_dir.name
            selected_indices = reconstruct_task_dir(task_dir, output_task_dir, k, rng)
            selected_manifest[f"{benchmark_dir.name}/{task_dir.name}"] = selected_indices

    return selected_manifest
