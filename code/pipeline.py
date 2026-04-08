import shutil
from pathlib import Path

from evaluation.metric import DEFAULT_BENCHMARKS, run_metrics_workflow
from spectrum.failure_attribution import process_all_examples
from spectrum.formula_config import DEFAULT_FORMULA_CONFIG_PATH, resolve_formula_config
from spectrum.sbfl_martix import build_default_matrix_sets


DEFAULT_MATRIX_ROOT = "data/sbfl_matrixs"
DEFAULT_RESULTS_ROOT = "output/results"
DEFAULT_METRICS_ROOT = "output/metric"


def benchmark_matrix_dir(matrix_root: str, benchmark: str) -> Path:
    return Path(matrix_root) / benchmark


def benchmark_results_dir(results_root: str, benchmark: str) -> Path:
    return Path(results_root) / benchmark


def matrix_root_exists(matrix_root: str, benchmarks=None) -> bool:
    if benchmarks is None:
        benchmarks = DEFAULT_BENCHMARKS

    for benchmark in benchmarks:
        benchmark_dir = benchmark_matrix_dir(matrix_root, benchmark)
        if not benchmark_dir.exists():
            return False

        task_dirs = [task_dir for task_dir in benchmark_dir.iterdir() if task_dir.is_dir()]
        if not task_dirs:
            return False

        if not any((task_dir / "step_matrix.csv").exists() and (task_dir / "test").exists() for task_dir in task_dirs):
            return False

    return True


def maybe_build_matrices(matrix_root: str = DEFAULT_MATRIX_ROOT, rebuild: bool = False, benchmarks=None):
    if benchmarks is None:
        benchmarks = DEFAULT_BENCHMARKS

    if rebuild or not matrix_root_exists(matrix_root, benchmarks):
        build_default_matrix_sets(output_root=matrix_root, clean=True)
        return True

    return False


def clear_output_dir(path: str):
    output_path = Path(path)
    if output_path.exists():
        shutil.rmtree(output_path)


def run_failure_attribution_workflow(
    matrix_root: str,
    results_root: str,
    formula_config_path: str | None = None,
    formula_name: str | None = None,
):
    formula_config = resolve_formula_config(config_path=formula_config_path, formula_name=formula_name)
    for benchmark in DEFAULT_BENCHMARKS:
        benchmark_input = benchmark_matrix_dir(matrix_root, benchmark)
        benchmark_output = benchmark_results_dir(results_root, benchmark)
        benchmark_output.parent.mkdir(parents=True, exist_ok=True)
        process_all_examples(
            str(benchmark_input),
            str(benchmark_output),
            formula_config.name,
            formula_config.no_lambda,
            formula_config.no_gamma,
            formula_config.no_beta,
            formula_config.lambda_value,
        )


def run_full_pipeline(
    matrix_root: str = DEFAULT_MATRIX_ROOT,
    results_root: str = DEFAULT_RESULTS_ROOT,
    metrics_root: str = DEFAULT_METRICS_ROOT,
    formula_config_path: str = str(DEFAULT_FORMULA_CONFIG_PATH),
    formula_name: str | None = None,
    rebuild_matrix: bool = False,
):
    matrices_rebuilt = maybe_build_matrices(matrix_root=matrix_root, rebuild=rebuild_matrix)
    clear_output_dir(results_root)
    clear_output_dir(metrics_root)

    formula_config = resolve_formula_config(config_path=formula_config_path, formula_name=formula_name)
    run_failure_attribution_workflow(
        matrix_root=matrix_root,
        results_root=results_root,
        formula_config_path=formula_config_path,
        formula_name=formula_name,
    )
    run_metrics_workflow(results_root, metrics_root, benchmarks=DEFAULT_BENCHMARKS)

    return {
        "matrices_rebuilt": matrices_rebuilt,
        "matrix_root": matrix_root,
        "results_root": results_root,
        "metrics_root": metrics_root,
        "formula_config_path": formula_config_path,
        "formula": formula_config.name,
        "lambda_value": formula_config.lambda_value,
    }
