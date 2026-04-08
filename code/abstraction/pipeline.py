from __future__ import annotations

import logging
from pathlib import Path

from .actionstep_abstractor_by_llm import (
    process_task_dir,
    read_example,
    resolve_example_paths,
)
from .cluster_by_llm import cluster_one_example
from .llm_call import LLMChatClient


def build_client(
    *,
    base_url: str,
    model: str,
    api_key: str | None,
    provider: str,
    timeout: int,
) -> LLMChatClient:
    return LLMChatClient(
        base_url=base_url,
        model=model,
        api_key=api_key,
        provider=provider,
        timeout=timeout,
    )


def iter_benchmark_dirs(trajectories_root: Path) -> list[Path]:
    return sorted((path for path in trajectories_root.iterdir() if path.is_dir()), key=lambda path: path.name)


def iter_task_dirs(benchmark_dir: Path) -> list[Path]:
    return sorted((path for path in benchmark_dir.iterdir() if path.is_dir()), key=lambda path: path.name)


def setup_pipeline_logger(log_file: Path) -> logging.Logger:
    logger_name = f"abstraction_pipeline_{log_file}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        handler = logging.FileHandler(log_file, encoding="utf-8", mode="a")
        handler.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def process_benchmark_dir(
    benchmark_dir: Path,
    client: LLMChatClient,
    *,
    example_set: str = "auto",
    example_q_file: str | None = None,
    example_a_file: str | None = None,
    input_subdir: str = "jsonl",
    abstract_output_subdir: str = "llm_path",
    cluster_output_subdir: str = "llm_cluster",
    abstract_log_file_name: str = "abstractor.log",
    cluster_log_file_name: str = "cluster.log",
    overwrite: bool = False,
    max_total_tokens: int = 5000,
    max_overlap: int = 5,
    llm_max_tokens: int = 32768,
    max_retries: int = 10,
) -> None:
    example_q_path, example_a_path = resolve_example_paths(
        benchmark_dir,
        example_set,
        example_q_file,
        example_a_file,
    )
    example_q = read_example(example_q_path)
    example_a = read_example(example_a_path)

    for task_dir in iter_task_dirs(benchmark_dir):
        process_task_dir(
            task_dir,
            example_q,
            example_a,
            client,
            input_subdir=input_subdir,
            output_subdir=abstract_output_subdir,
            log_file_name=abstract_log_file_name,
            overwrite=overwrite,
            max_total_tokens=max_total_tokens,
            max_overlap=max_overlap,
            llm_max_tokens=llm_max_tokens,
            max_retries=max_retries,
        )
        cluster_one_example(
            task_dir,
            client,
            input_subdir=abstract_output_subdir,
            output_subdir=cluster_output_subdir,
            log_file_name=cluster_log_file_name,
            overwrite=overwrite,
            max_retries=max_retries,
        )


def process_all_benchmarks(
    trajectories_root: Path,
    client: LLMChatClient,
    *,
    example_set: str = "auto",
    example_q_file: str | None = None,
    example_a_file: str | None = None,
    input_subdir: str = "jsonl",
    abstract_output_subdir: str = "llm_path",
    cluster_output_subdir: str = "llm_cluster",
    abstract_log_file_name: str = "abstractor.log",
    cluster_log_file_name: str = "cluster.log",
    pipeline_log_file_name: str = "abstraction_pipeline.log",
    overwrite: bool = False,
    max_total_tokens: int = 5000,
    max_overlap: int = 5,
    llm_max_tokens: int = 32768,
    max_retries: int = 10,
) -> None:
    pipeline_logger = setup_pipeline_logger(trajectories_root / pipeline_log_file_name)

    for benchmark_dir in iter_benchmark_dirs(trajectories_root):
        pipeline_logger.info("Start benchmark: %s", benchmark_dir)
        process_benchmark_dir(
            benchmark_dir,
            client,
            example_set=example_set,
            example_q_file=example_q_file,
            example_a_file=example_a_file,
            input_subdir=input_subdir,
            abstract_output_subdir=abstract_output_subdir,
            cluster_output_subdir=cluster_output_subdir,
            abstract_log_file_name=abstract_log_file_name,
            cluster_log_file_name=cluster_log_file_name,
            overwrite=overwrite,
            max_total_tokens=max_total_tokens,
            max_overlap=max_overlap,
            llm_max_tokens=llm_max_tokens,
            max_retries=max_retries,
        )
        pipeline_logger.info("Finish benchmark: %s", benchmark_dir)
