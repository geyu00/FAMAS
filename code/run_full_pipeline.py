import argparse

from pipeline import run_full_pipeline
from spectrum.formula_config import DEFAULT_FORMULA_CONFIG_PATH


def main():
    parser = argparse.ArgumentParser(description="Run the full FAMAS spectrum pipeline for all benchmarks.")
    parser.add_argument("--matrix_root", default="data/sbfl_matrixs", help="Path to the spectrum matrix root directory.")
    parser.add_argument("--results_root", default="output/results", help="Path to the fault localization output directory.")
    parser.add_argument("--metrics_root", default="output/metric", help="Path to the metrics output directory.")
    parser.add_argument(
        "--formula-config",
        default=str(DEFAULT_FORMULA_CONFIG_PATH),
        help="Path to the spectrum formula config JSON file.",
    )
    parser.add_argument("--formula", default=None, help="Override formula name from config.")
    parser.add_argument(
        "--rebuild-matrix",
        action="store_true",
        help="Always rebuild spectrum matrices before localization. If omitted, matrices are reused when present and rebuilt only when missing.",
    )
    args = parser.parse_args()

    result = run_full_pipeline(
        matrix_root=args.matrix_root,
        results_root=args.results_root,
        metrics_root=args.metrics_root,
        formula_config_path=args.formula_config,
        formula_name=args.formula,
        rebuild_matrix=args.rebuild_matrix,
    )

    print("Pipeline finished.")
    print(f"Matrices rebuilt: {result['matrices_rebuilt']}")
    print(f"Matrix root: {result['matrix_root']}")
    print(f"Results root: {result['results_root']}")
    print(f"Metrics root: {result['metrics_root']}")
    print(f"Formula config: {result['formula_config_path']}")
    print(f"Formula: {result['formula']}")
    print(f"Lambda value: {result['lambda_value']}")


if __name__ == "__main__":
    main()
