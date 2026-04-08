from __future__ import annotations

import argparse
import ast
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from abstraction.llm_call import LLMChatClient
from abstraction.prompts4cluster import PROMPT4ACTION_CLUSTER, PROMPT4LABEL_CLUSTER


def setup_logger(log_file: Path) -> logging.Logger:
    logger_name = f"cluster_logger_{log_file}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def parse_literal_response(response: str):
    cleaned = response.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned).strip()
    return ast.literal_eval(cleaned)


def validate_cluster_response(response: str, expected_items: list[str]):
    parsed = parse_literal_response(response)
    if not isinstance(parsed, (list, tuple)):
        raise ValueError(f"Expected top-level list/tuple, got {type(parsed).__name__}")

    normalized_clusters = []
    flattened_items = []
    for cluster in parsed:
        if isinstance(cluster, str) or not isinstance(cluster, (list, tuple)):
            raise ValueError(f"Cluster must be a list/tuple of strings, got {type(cluster).__name__}")

        normalized_cluster = []
        for item in cluster:
            if not isinstance(item, str):
                raise ValueError(f"Cluster item must be str, got {type(item).__name__}")
            normalized_cluster.append(item)
            flattened_items.append(item)
        normalized_clusters.append(tuple(normalized_cluster))

    expected_set = set(expected_items)
    actual_set = set(flattened_items)
    if len(flattened_items) != len(expected_items):
        raise ValueError(
            f"Expected {len(expected_items)} clustered items, got {len(flattened_items)}."
        )
    if len(actual_set) != len(flattened_items):
        raise ValueError("Cluster output contains duplicated items.")

    missing_items = sorted(expected_set - actual_set)
    extra_items = sorted(actual_set - expected_set)
    if missing_items or extra_items:
        raise ValueError(
            f"Cluster output mismatch. Missing={missing_items}, extra={extra_items}"
        )

    return normalized_clusters


def request_validated_cluster_response(
    *,
    client: LLMChatClient,
    logger: logging.Logger,
    prompt: str,
    expected_items: list[str],
    description: str,
    max_tokens: int = 8192,
    max_retries: int = 10,
):
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.ask("", prompt, temperature=0.4, max_tokens=max_tokens)
            logger.info("%s result (attempt %d/%d): %s", description, attempt, max_retries, response)
            return validate_cluster_response(response, expected_items)
        except Exception as exc:  # pragma: no cover - runtime/network path
            last_error = exc
            logger.warning(
                "%s validation failed on attempt %d/%d: %s",
                description,
                attempt,
                max_retries,
                exc,
            )
    raise RuntimeError(f"{description} remained invalid after {max_retries} attempts.") from last_error


def merge_items_by_action_clusters(items_by_action, action_clusters):
    cluster_map = defaultdict(list)
    action_to_cluster = {}
    for cluster in action_clusters:
        cluster_tuple = tuple(cluster)
        for action in cluster_tuple:
            action_to_cluster[action] = cluster_tuple

    for action, items in items_by_action.items():
        cluster = action_to_cluster.get(action, ("others",))
        cluster_map[cluster].extend(items)

    return dict(cluster_map)


def get_label_clusters_json_list(items_by_label, label_clusters):
    clusters_list = []
    for cluster in label_clusters:
        cluster_items = []
        for label in cluster:
            cluster_items.extend(items_by_label.get(label, []))
        if cluster_items:
            clusters_list.append(cluster_items)
    return clusters_list


def group_by_key(data, key):
    grouped = defaultdict(list)
    for record in data:
        grouped[record.get(key)].append(record)
    return dict(grouped)


def read_jsonl_files(folder_path: Path, logger: logging.Logger):
    file_data = {}
    merged_data = []
    pattern = re.compile(r"^(\d+)\.jsonl$")

    def sort_key(path: Path) -> int:
        match = pattern.match(path.name)
        return int(match.group(1)) if match else 10**9

    for file_path in sorted(folder_path.iterdir(), key=sort_key):
        match = pattern.match(file_path.name)
        if not match:
            continue

        lines = []
        with file_path.open("r", encoding="utf-8") as file_obj:
            for line in file_obj:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    lines.append(record)
                    merged_data.append({"file": file_path.name, **record})
                except json.JSONDecodeError:
                    logger.error("JSON decode failed: %s -> %s", file_path.name, line)
        file_data[file_path.name] = lines

    return file_data, merged_data


def cluster_one_example(
    task_dir: Path,
    client: LLMChatClient,
    logger: logging.Logger | None = None,
    input_subdir: str = "llm_path",
    output_subdir: str = "llm_cluster",
    log_file_name: str = "cluster.log",
    overwrite: bool = False,
    max_retries: int = 10,
) -> None:
    input_dir = task_dir / input_subdir
    output_dir = task_dir / output_subdir
    logger = logger or setup_logger(task_dir / log_file_name)

    if not input_dir.is_dir():
        logger.warning("Input directory does not exist: %s", input_dir)
        return

    if output_dir.exists() and not overwrite:
        logger.info("Skip existing directory: %s", output_dir)
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    file_data, merged_data = read_jsonl_files(input_dir, logger)
    if not merged_data:
        logger.warning("No abstraction data found in %s", input_dir)
        return

    logger.info("Start cluster for %s", task_dir)
    items_by_agent = group_by_key(merged_data, "agent")
    clusters = []

    for agent, group_items in items_by_agent.items():
        if agent == "user":
            continue

        logger.info("Processing agent: %s (%d items)", agent, len(group_items))
        items_by_action = group_by_key(group_items, "action")
        unique_actions = list(items_by_action.keys())
        if not unique_actions:
            continue

        prompt1 = PROMPT4ACTION_CLUSTER.format(
            agent_name=agent,
            actions="\n".join(unique_actions),
        )
        logger.info("Requesting action clustering for %s", agent)
        action_clusters = request_validated_cluster_response(
            client=client,
            logger=logger,
            prompt=prompt1,
            expected_items=unique_actions,
            description=f"Action clustering for {agent}",
            max_tokens=8192,
            max_retries=max_retries,
        )

        items_by_actions_cluster = merge_items_by_action_clusters(items_by_action, action_clusters)
        for actions_cluster, actions_cluster_items in items_by_actions_cluster.items():
            items_by_label = group_by_key(actions_cluster_items, "label")
            unique_labels = list(items_by_label.keys())
            if not unique_labels:
                continue

            prompt2 = PROMPT4LABEL_CLUSTER.format(
                actions=actions_cluster,
                agent_name=agent,
                labels="\n".join(unique_labels),
            )
            logger.info("Requesting label clustering for %s / %s", agent, actions_cluster)
            label_clusters = request_validated_cluster_response(
                client=client,
                logger=logger,
                prompt=prompt2,
                expected_items=unique_labels,
                description=f"Label clustering for {agent} / {actions_cluster}",
                max_tokens=8192,
                max_retries=max_retries,
            )
            clusters.extend(get_label_clusters_json_list(items_by_label, label_clusters))

    for cluster in clusters:
        actions = [item["action"] for item in cluster]
        action_counter = Counter(actions)
        max_action_count = max(action_counter.values())
        most_common_actions = [action for action, count in action_counter.items() if count == max_action_count]
        new_action = min(most_common_actions, key=len)

        labels = [item["label"] for item in cluster]
        label_counter = Counter(labels)
        max_label_count = max(label_counter.values())
        most_common_labels = [label for label, count in label_counter.items() if count == max_label_count]
        new_label = min(most_common_labels, key=len)

        for item in cluster:
            item["action"] = new_action
            item["label"] = new_label

            file_name = item["file"]
            file_items = file_data[file_name]
            for index, original_item in enumerate(file_items):
                if original_item["index"] == item["index"]:
                    file_items[index] = {key: item[key] for key in ["index", "agent", "action", "label"]}
                    break

    for filename, items in file_data.items():
        save_path = output_dir / filename
        with save_path.open("w", encoding="utf-8") as file_obj:
            for item in items:
                file_obj.write(json.dumps(item, ensure_ascii=False) + "\n")

    logger.info("Finished clustering for %s", task_dir)


def process_root_dir(
    root_dir: Path,
    client: LLMChatClient,
    input_subdir: str = "llm_path",
    output_subdir: str = "llm_cluster",
    log_file_name: str = "cluster.log",
    overwrite: bool = False,
    max_retries: int = 10,
) -> None:
    for task_dir in sorted((path for path in root_dir.iterdir() if path.is_dir()), key=lambda path: path.name):
        cluster_one_example(
            task_dir,
            client,
            input_subdir=input_subdir,
            output_subdir=output_subdir,
            log_file_name=log_file_name,
            overwrite=overwrite,
            max_retries=max_retries,
        )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run LLM-based action/label clustering.")
    parser.add_argument("--root-dir", required=True, help="Benchmark root directory to process.")
    parser.add_argument("--input-subdir", default="llm_path", help="Task-local abstraction directory name.")
    parser.add_argument("--output-subdir", default="llm_cluster", help="Task-local cluster directory name.")
    parser.add_argument("--log-file-name", default="cluster.log", help="Per-task cluster log file name.")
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
    parser.add_argument("--max-retries", type=int, default=10, help="Maximum retries when LLM output is invalid.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output directories.")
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
        input_subdir=args.input_subdir,
        output_subdir=args.output_subdir,
        log_file_name=args.log_file_name,
        overwrite=args.overwrite,
        max_retries=args.max_retries,
    )


if __name__ == "__main__":
    main()
