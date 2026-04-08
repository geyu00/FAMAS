import argparse
import json
import shutil
import statistics
from collections import defaultdict
from pathlib import Path

import pandas as pd

from evaluation.metric import run_metrics_workflow
from experiments.subsample import reconstruct_root
from pipeline import DEFAULT_MATRIX_ROOT, maybe_build_matrices, run_failure_attribution_workflow
from spectrum.formula_config import DEFAULT_FORMULA_CONFIG_PATH, resolve_formula_config


def load_total_counts(csv_path: Path):
    dataframe = pd.read_csv(csv_path)
    total_row = dataframe[dataframe["benchmark"] == "total"]
    if total_row.empty:
        total_row = dataframe.tail(1)
    row = total_row.iloc[0]
    return {column: int(row[column]) for column in dataframe.columns if column != "benchmark"}


def summarise(values_by_method):
    summary = {}
    for method, values in values_by_method.items():
        summary[method] = {
            "min": min(values),
            "max": max(values),
            "avg": statistics.mean(values),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run k-trajectory subsampling for t repeats and summarize the results.")
    parser.add_argument("--k", type=int, required=True, help="Number of rerun trajectories to sample from the 20 available trajectories.")
    parser.add_argument("--times", type=int, required=True, help="Number of repeated subsampling experiments to run.")
    parser.add_argument(
        "--formula-config",
        default=str(DEFAULT_FORMULA_CONFIG_PATH),
        help="Path to the spectrum formula config JSON file.",
    )
    parser.add_argument("--formula", default=None, help="Override formula name from config.")
    parser.add_argument("--matrix_root", default=DEFAULT_MATRIX_ROOT, help="Path to the full spectrum matrix root directory.")
    parser.add_argument(
        "--output_root",
        default=None,
        help="Path to the experiment output directory. Defaults to output/experiments/subsample_k<K>_t<T>.",
    )
    parser.add_argument(
        "--rebuild-base-matrix",
        action="store_true",
        help="Always rebuild the base spectrum matrices before subsampling. If omitted, they are rebuilt only when missing.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Base random seed used to derive the seed for each repeat.")
    args = parser.parse_args()

    if not 1 <= args.k <= 20:
        raise ValueError("--k must be between 1 and 20.")
    if args.times <= 0:
        raise ValueError("--times must be a positive integer.")

    output_root = Path(args.output_root or f"output/experiments/subsample_k{args.k}_t{args.times}")
    output_root.mkdir(parents=True, exist_ok=True)

    maybe_build_matrices(matrix_root=args.matrix_root, rebuild=args.rebuild_base_matrix)
    formula_config = resolve_formula_config(config_path=args.formula_config, formula_name=args.formula)

    action_values = defaultdict(list)
    agent_values = defaultdict(list)
    run_records = []

    for repeat_idx in range(args.times):
        run_name = f"run_{repeat_idx:03d}"
        run_dir = output_root / run_name
        if run_dir.exists():
            shutil.rmtree(run_dir)
        sampled_matrix_root = run_dir / "matrices"
        results_root = run_dir / "results"
        metrics_root = run_dir / "metric"
        run_seed = args.seed + repeat_idx

        selected_manifest = reconstruct_root(args.matrix_root, str(sampled_matrix_root), args.k, seed=run_seed)
        run_failure_attribution_workflow(
            str(sampled_matrix_root),
            str(results_root),
            formula_config_path=args.formula_config,
            formula_name=args.formula,
        )
        run_metrics_workflow(str(results_root), str(metrics_root))

        action_totals = load_total_counts(metrics_root / "action_level_summary.csv")
        agent_totals = load_total_counts(metrics_root / "agent_level_summary.csv")

        for method, value in action_totals.items():
            action_values[method].append(value)
        for method, value in agent_totals.items():
            agent_values[method].append(value)

        run_record = {
            "run": run_name,
            "seed": run_seed,
            "action_totals": action_totals,
            "agent_totals": agent_totals,
            "selected_manifest_path": str(run_dir / "selected_indices.json"),
        }
        run_records.append(run_record)

        with open(run_dir / "selected_indices.json", "w", encoding="utf-8") as handle:
            json.dump(selected_manifest, handle, ensure_ascii=False, indent=2)

    summary = {
        "k": args.k,
        "times": args.times,
        "formula_config_path": args.formula_config,
        "formula": formula_config.name,
        "lambda_value": formula_config.lambda_value,
        "matrix_root": args.matrix_root,
        "output_root": str(output_root),
        "action_summary": summarise(action_values),
        "agent_summary": summarise(agent_values),
        "runs": run_records,
    }

    summary_path = output_root / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"Subsample experiment finished. Summary saved to {summary_path}")
    print("Action summary:")
    print(json.dumps(summary["action_summary"], ensure_ascii=False, indent=2))
    print("Agent summary:")
    print(json.dumps(summary["agent_summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
