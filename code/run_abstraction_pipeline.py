from __future__ import annotations

import argparse
from pathlib import Path

from abstraction.pipeline import build_client, process_all_benchmarks


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run LLM-based abstraction and clustering for all benchmarks under trajectories."
    )
    parser.add_argument(
        "--trajectories-root",
        default="data/trajectories",
        help="Root directory containing all trajectory benchmarks.",
    )
    parser.add_argument(
        "--example-set",
        choices=["auto", "hand_crafted", "algorithm_generated"],
        default="auto",
        help="Which built-in one-shot example set to use for abstraction.",
    )
    parser.add_argument("--example-q-file", help="Optional override for the example question file.")
    parser.add_argument("--example-a-file", help="Optional override for the example answer file.")
    parser.add_argument("--input-subdir", default="jsonl", help="Task-local input directory name.")
    parser.add_argument(
        "--abstract-output-subdir",
        default="llm_path",
        help="Task-local abstraction output directory name.",
    )
    parser.add_argument(
        "--cluster-output-subdir",
        default="llm_cluster",
        help="Task-local cluster output directory name.",
    )
    parser.add_argument("--abstract-log-file-name", default="abstractor.log", help="Per-task abstractor log file name.")
    parser.add_argument("--cluster-log-file-name", default="cluster.log", help="Per-task cluster log file name.")
    parser.add_argument(
        "--pipeline-log-file-name",
        default="abstraction_pipeline.log",
        help="Root-level pipeline log file name.",
    )

    parser.add_argument("--base-url", required=True, help="Shared LLM base URL.")
    parser.add_argument("--model", required=True, help="Shared LLM model name.")
    parser.add_argument("--api-key", help="Optional shared API key.")
    parser.add_argument(
        "--provider",
        choices=["openai", "deepseek"],
        default="openai",
        help="LLM provider.",
    )
    parser.add_argument("--timeout", type=int, default=300, help="HTTP timeout in seconds.")

    parser.add_argument("--max-total-tokens", type=int, default=5000, help="Window budget for abstraction.")
    parser.add_argument("--max-overlap", type=int, default=5, help="Maximum overlap between abstraction windows.")
    parser.add_argument("--llm-max-tokens", type=int, default=32768, help="Model context window used for slicing.")
    parser.add_argument("--max-retries", type=int, default=10, help="Maximum retries when LLM output is invalid.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing abstraction and cluster outputs.")
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    client = build_client(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        provider=args.provider,
        timeout=args.timeout,
    )

    process_all_benchmarks(
        Path(args.trajectories_root),
        client,
        example_set=args.example_set,
        example_q_file=args.example_q_file,
        example_a_file=args.example_a_file,
        input_subdir=args.input_subdir,
        abstract_output_subdir=args.abstract_output_subdir,
        cluster_output_subdir=args.cluster_output_subdir,
        abstract_log_file_name=args.abstract_log_file_name,
        cluster_log_file_name=args.cluster_log_file_name,
        pipeline_log_file_name=args.pipeline_log_file_name,
        overwrite=args.overwrite,
        max_total_tokens=args.max_total_tokens,
        max_overlap=args.max_overlap,
        llm_max_tokens=args.llm_max_tokens,
        max_retries=args.max_retries,
    )


if __name__ == "__main__":
    main()
