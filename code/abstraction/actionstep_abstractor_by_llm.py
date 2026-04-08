from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

try:
    import tiktoken
except ImportError:  # pragma: no cover - optional dependency
    tiktoken = None

from abstraction.llm_call import LLMChatClient
from abstraction.prompts4abstractor import (
    SYSTEM_PROMPT,
    USER_PROMPT_WITH_CONTEXT,
    USER_PROMPT_WITHOUT_CONTEXT,
)


def setup_logger(log_file: Path) -> logging.Logger:
    logger_name = f"abstractor_logger_{log_file}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        handler = logging.FileHandler(log_file, encoding="utf-8", mode="a")
        handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def _count_text_tokens(text: str) -> int:
    if tiktoken is None:
        return len(text.split())
    encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))


def count_log_tokens(log: dict) -> int:
    agent = log.get("agent", "UnknownAgent")
    idx = log.get("index", -1)
    content = log.get("content", "")
    log_str = f"----- {idx} [{agent}] -----\n{content}"
    return _count_text_tokens(log_str)


def count_prompt_tokens(prompt: str) -> int:
    return _count_text_tokens(prompt)


def find_max_log_chunk(logs: list[dict], base_prompt_tokens: int, max_total_tokens: int) -> int:
    total_tokens = base_prompt_tokens
    for i, log in enumerate(logs):
        total_tokens += count_log_tokens(log)
        if total_tokens >= max_total_tokens:
            return i
    return len(logs)


def compute_following_windows(
    logs: list[dict],
    prev_start: int,
    prev_end: int,
    base_prompt_tokens: int,
    max_total_tokens: int,
    max_overlap: int = 5,
) -> tuple[int, int]:
    total_logs = len(logs)
    end = prev_end + 1
    start = prev_start
    initial_start = start

    while True:
        if end > total_logs:
            total_tokens = base_prompt_tokens + sum(
                count_log_tokens(logs[i]) for i in range(start, total_logs)
            )
            if total_tokens <= max_total_tokens:
                return max(start, prev_end - max_overlap), total_logs
            if start < total_logs - 1:
                start += 1
                continue
            return start, total_logs

        total_tokens = base_prompt_tokens + sum(
            count_log_tokens(logs[i]) for i in range(start, end)
        )

        if total_tokens <= max_total_tokens:
            overlap = prev_end - start
            if overlap <= max_overlap:
                return start, end
            initial_start = start
            end += 1
        else:
            if start < prev_end:
                start += 1
            else:
                fallback_start = max(prev_end - max_overlap, initial_start)
                return fallback_start, end - 1


def read_jsonl(filepath: Path) -> list[dict]:
    logs: list[dict] = []
    with filepath.open("r", encoding="utf-8") as file_obj:
        for line in file_obj:
            if line.strip():
                logs.append(json.loads(line))
    return logs


def format_logs_for_prompt(logs: list[dict], start_idx: int = 0, end_idx: int | None = None) -> str:
    sliced_logs = logs[start_idx:end_idx] if end_idx is not None else logs[start_idx:]
    lines = []
    for idx, log in enumerate(sliced_logs):
        agent = log.get("agent", "UnknownAgent")
        content = log.get("content", "")
        lines.append(f"----- {idx + start_idx} [{agent}] -----\n{content}")
    return "\n".join(lines)


def read_example(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8").strip()


def strip_code_fences(output: str) -> str:
    cleaned = output.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else ""
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
    return cleaned.strip()


def _non_empty_lines(output: str) -> list[str]:
    cleaned = strip_code_fences(output)
    return [line.strip() for line in cleaned.splitlines() if line.strip()]


def validate_abstractor_output(output: str, expected_start: int, expected_end: int) -> list[str]:
    expected_indexes = list(range(expected_start, expected_end))
    lines = _non_empty_lines(output)
    if len(lines) != len(expected_indexes):
        raise ValueError(
            f"Expected {len(expected_indexes)} JSONL lines for indexes "
            f"{expected_start}-{expected_end - 1}, got {len(lines)}."
        )

    actual_indexes = []
    required_keys = {"index", "agent", "action", "label"}
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL line: {line}") from exc

        missing_keys = required_keys - set(record.keys())
        if missing_keys:
            raise ValueError(f"Missing required keys: {sorted(missing_keys)}")

        if not isinstance(record["index"], int):
            raise ValueError(f"Record index must be int, got {type(record['index']).__name__}")
        actual_indexes.append(record["index"])

    if actual_indexes != expected_indexes:
        raise ValueError(
            f"Expected indexes {expected_indexes}, got {actual_indexes}."
        )

    return lines


def request_validated_abstractor_output(
    *,
    client: LLMChatClient,
    logger: logging.Logger,
    system_prompt: str,
    user_prompt: str,
    expected_start: int,
    expected_end: int,
    max_tokens: int,
    max_retries: int,
) -> list[str]:
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            output = client.ask(system_prompt, user_prompt, max_tokens=max_tokens)
            return validate_abstractor_output(output, expected_start, expected_end)
        except Exception as exc:  # pragma: no cover - runtime/network path
            last_error = exc
            logger.warning(
                "Abstractor output validation failed for indexes %s-%s on attempt %d/%d: %s",
                expected_start,
                expected_end - 1,
                attempt,
                max_retries,
                exc,
            )
    raise RuntimeError(
        f"Abstractor output remained invalid after {max_retries} attempts "
        f"for indexes {expected_start}-{expected_end - 1}."
    ) from last_error


def llm_classify(
    logs: list[dict],
    example_q: str,
    example_a: str,
    client: LLMChatClient,
    logger: logging.Logger,
    max_total_tokens: int = 5000,
    max_overlap: int = 5,
    llm_max_tokens: int = 32768,
    max_retries: int = 10,
) -> str:
    outputs: list[str] = []

    system_prompt_tokens = count_prompt_tokens(SYSTEM_PROMPT)
    user_prompt_base_tokens1 = count_prompt_tokens(
        USER_PROMPT_WITHOUT_CONTEXT.format(
            example_q=example_q,
            example_a=example_a,
            logs="",
            idx1=0,
            idx2=0,
        )
    )
    user_prompt_base_tokens2 = count_prompt_tokens(
        USER_PROMPT_WITH_CONTEXT.format(
            overlap_logs="",
            overlap_llm_output="",
            new_logs="",
            idx1=0,
            idx2=0,
        )
    )

    base_prompt_tokens1 = system_prompt_tokens + user_prompt_base_tokens1
    end_idx = find_max_log_chunk(logs, base_prompt_tokens1, llm_max_tokens - 2 * max_total_tokens)
    logs_str = format_logs_for_prompt(logs, 0, end_idx)
    user_prompt = USER_PROMPT_WITHOUT_CONTEXT.format(
        example_q=example_q,
        example_a=example_a,
        logs=logs_str,
        idx1=0,
        idx2=end_idx - 1,
    )
    outputs.extend(
        request_validated_abstractor_output(
            client=client,
            logger=logger,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            expected_start=0,
            expected_end=end_idx,
            max_tokens=5000,
            max_retries=max_retries,
        )
    )

    prev_start, prev_end = 0, end_idx
    base_prompt_tokens2 = system_prompt_tokens + user_prompt_base_tokens2

    while prev_end < len(logs):
        start, end = compute_following_windows(
            logs,
            prev_start,
            prev_end,
            base_prompt_tokens2,
            llm_max_tokens - int(2.5 * max_total_tokens),
            max_overlap,
        )
        overlap_logs_str = format_logs_for_prompt(logs, start, prev_end)
        new_logs_str = format_logs_for_prompt(logs, prev_end, end)
        user_prompt = USER_PROMPT_WITH_CONTEXT.format(
            overlap_logs=overlap_logs_str,
            overlap_llm_output="\n".join(outputs[start:prev_end]),
            new_logs=new_logs_str,
            idx1=start,
            idx2=end - 1,
        )
        outputs.extend(
            request_validated_abstractor_output(
                client=client,
                logger=logger,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                expected_start=prev_end,
                expected_end=end,
                max_tokens=5000,
                max_retries=max_retries,
            )
        )
        prev_start, prev_end = start, end

    return "\n".join(outputs)


def detect_example_set(root_dir: Path) -> str:
    normalized = root_dir.name.lower()
    if "algorithmgenerated" in normalized or "algorithm_generated" in normalized:
        return "algorithm_generated"
    return "hand_crafted"


def resolve_example_paths(
    root_dir: Path,
    example_set: str,
    example_q_file: str | None,
    example_a_file: str | None,
) -> tuple[Path, Path]:
    if bool(example_q_file) != bool(example_a_file):
        raise ValueError("example_q_file and example_a_file must be provided together.")

    if example_q_file and example_a_file:
        return Path(example_q_file), Path(example_a_file)

    selected_set = detect_example_set(root_dir) if example_set == "auto" else example_set
    examples_dir = Path(__file__).resolve().parent / "examples" / selected_set
    return examples_dir / "example_q.txt", examples_dir / "example_a.txt"


def process_task_dir(
    task_dir: Path,
    example_q: str,
    example_a: str,
    client: LLMChatClient,
    input_subdir: str = "jsonl",
    output_subdir: str = "llm_path",
    log_file_name: str = "abstractor.log",
    overwrite: bool = False,
    max_total_tokens: int = 5000,
    max_overlap: int = 5,
    llm_max_tokens: int = 32768,
    max_retries: int = 10,
) -> None:
    input_dir = task_dir / input_subdir
    output_dir = task_dir / output_subdir
    logger = setup_logger(task_dir / log_file_name)

    if not input_dir.is_dir():
        logger.warning("Input directory does not exist: %s", input_dir)
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    for input_path in sorted(input_dir.glob("*.jsonl"), key=lambda path: int(path.stem)):
        output_path = output_dir / input_path.name
        if output_path.exists() and not overwrite:
            logger.info("skip: %s", output_path)
            continue

        logger.info("Processing file: %s", input_path)
        start_time = datetime.now()
        try:
            llm_output = llm_classify(
                read_jsonl(input_path),
                example_q,
                example_a,
                client,
                logger=logger,
                max_total_tokens=max_total_tokens,
                max_overlap=max_overlap,
                llm_max_tokens=llm_max_tokens,
                max_retries=max_retries,
            )
        except Exception as exc:  # pragma: no cover - network/runtime path
            logger.error("%s error: %s", input_path, exc)
            continue

        output_path.write_text(llm_output, encoding="utf-8")
        elapsed = (datetime.now() - start_time).total_seconds()
        logger.info("finish: %s, cost %.2f s, saved to: %s", input_path, elapsed, output_path)


def process_root_dir(
    root_dir: Path,
    client: LLMChatClient,
    example_set: str = "auto",
    example_q_file: str | None = None,
    example_a_file: str | None = None,
    input_subdir: str = "jsonl",
    output_subdir: str = "llm_path",
    log_file_name: str = "abstractor.log",
    overwrite: bool = False,
    max_total_tokens: int = 5000,
    max_overlap: int = 5,
    llm_max_tokens: int = 32768,
    max_retries: int = 10,
) -> None:
    example_q_path, example_a_path = resolve_example_paths(
        root_dir,
        example_set,
        example_q_file,
        example_a_file,
    )
    example_q = read_example(example_q_path)
    example_a = read_example(example_a_path)

    for task_dir in sorted((path for path in root_dir.iterdir() if path.is_dir()), key=lambda path: path.name):
        process_task_dir(
            task_dir,
            example_q,
            example_a,
            client,
            input_subdir=input_subdir,
            output_subdir=output_subdir,
            log_file_name=log_file_name,
            overwrite=overwrite,
            max_total_tokens=max_total_tokens,
            max_overlap=max_overlap,
            llm_max_tokens=llm_max_tokens,
            max_retries=max_retries,
        )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run LLM-based action-step abstraction.")
    parser.add_argument("--root-dir", required=True, help="Benchmark root directory to process.")
    parser.add_argument(
        "--example-set",
        choices=["auto", "hand_crafted", "algorithm_generated"],
        default="auto",
        help="Which built-in one-shot example set to use.",
    )
    parser.add_argument("--example-q-file", help="Optional override for the example question file.")
    parser.add_argument("--example-a-file", help="Optional override for the example answer file.")
    parser.add_argument("--input-subdir", default="jsonl", help="Task-local input directory name.")
    parser.add_argument("--output-subdir", default="llm_path", help="Task-local output directory name.")
    parser.add_argument("--log-file-name", default="abstractor.log", help="Per-task log file name.")
    parser.add_argument("--base-url", required=True, help="LLM server base URL, e.g. http://host:port/v1")
    parser.add_argument("--model", required=True, help="LLM model name.")
    parser.add_argument("--api-key", help="Optional API key. Falls back to OPENAI_API_KEY or DEEPSEEK_API_KEY.")
    parser.add_argument(
        "--provider",
        choices=["openai", "deepseek"],
        default="openai",
        help="LLM provider identifier.",
    )
    parser.add_argument("--timeout", type=int, default=300, help="HTTP timeout in seconds.")
    parser.add_argument("--max-total-tokens", type=int, default=5000, help="Window budget for log tokens.")
    parser.add_argument("--max-overlap", type=int, default=5, help="Maximum overlap between windows.")
    parser.add_argument("--llm-max-tokens", type=int, default=32768, help="Model context window used for slicing.")
    parser.add_argument("--max-retries", type=int, default=10, help="Maximum retries when LLM output is invalid.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    client = LLMChatClient(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        provider=args.provider,
        timeout=args.timeout,
    )
    process_root_dir(
        Path(args.root_dir),
        client,
        example_set=args.example_set,
        example_q_file=args.example_q_file,
        example_a_file=args.example_a_file,
        input_subdir=args.input_subdir,
        output_subdir=args.output_subdir,
        log_file_name=args.log_file_name,
        overwrite=args.overwrite,
        max_total_tokens=args.max_total_tokens,
        max_overlap=args.max_overlap,
        llm_max_tokens=args.llm_max_tokens,
        max_retries=args.max_retries,
    )


if __name__ == "__main__":
    main()
