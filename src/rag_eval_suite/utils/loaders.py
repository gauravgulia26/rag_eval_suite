"""Utilities for loading configuration files and data files."""

import json
import os
from collections.abc import Sequence
from os import PathLike
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from langchain_core.documents import Document
from langsmith import Client

from rag_eval_suite.utils.get_root import get_project_root


def load_yaml(path: str | PathLike[str]) -> dict:
    """Load and safely parse a YAML file.

    Args:
        path: Path to the YAML file to load.

    Returns:
        The Python value represented by the YAML document. An empty document
        returns ``None``, matching :func:`yaml.safe_load`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    with Path(path).open(encoding="utf-8") as yaml_file:
        return yaml.safe_load(yaml_file)


def load_json(path: str | PathLike[str]) -> Any:
    """Load and parse a JSON file.

    Args:
        path: Path to the JSON file to load.

    Returns:
        The Python value represented by the JSON document. This may be a
        dictionary, list, or scalar value depending on the document contents.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        json.JSONDecodeError: If the file contains invalid JSON.
    """
    with Path(path).open(encoding="utf-8") as json_file:
        return json.load(json_file)


def load_langsmith_dataset(
    project_name: str,
    dataset_name: str,
    as_json: bool = False,
) -> list[dict[str, Any]] | str:
    """Load all examples from a LangSmith dataset.

    LangSmith datasets are workspace-scoped rather than project-scoped. The
    project is still checked so callers can use the same project/dataset pair
    used by their evaluation workflow; the dataset itself is resolved by its
    exact name.

    Args:
        project_name: Existing LangSmith tracing project name.
        dataset_name: Exact LangSmith dataset name.
        as_json: If ``True``, merge each example's ``inputs`` and ``outputs``
            values and return the complete dataset as a list of dictionaries.
            If ``False``, return the original nested LangSmith structure.

    Returns:
        A Python list of dictionaries. With ``as_json=False`` it contains the
        complete nested LangSmith example dictionaries. With ``as_json=True``
        each dictionary contains merged input/output fields.

    Raises:
        ValueError: If the project or dataset cannot be found.
    """
    load_dotenv(dotenv_path=get_project_root() / ".env")
    os.environ["LANGSMITH_PROJECT"] = project_name

    client = Client()
    try:
        client.read_project(project_name=project_name)
    except Exception as exc:
        raise ValueError(f"LangSmith project not found: {project_name!r}") from exc

    datasets = list(client.list_datasets(dataset_name=dataset_name, limit=2))
    if not datasets:
        raise ValueError(f"LangSmith dataset not found: {dataset_name!r}")

    dataset = datasets[0]
    records = [
        example.model_dump(mode="json", exclude_none=True)
        for example in client.list_examples(dataset_id=dataset.id)
    ]
    if not as_json:
        return records

    flattened_records = []
    for record in records:
        inputs = record.get("inputs", {})
        outputs = record.get("outputs", {})
        flattened_records.append(
            {
                **(inputs if isinstance(inputs, dict) else {"inputs": inputs}),
                **(outputs if isinstance(outputs, dict) else {"outputs": outputs}),
            }
        )
    return flattened_records


def load_langsmith_dataset_json(
    project_name: str,
    dataset_name: str,
) -> list[dict[str, Any]]:
    """Load a LangSmith dataset as a flattened list of dictionaries."""
    result = load_langsmith_dataset(project_name, dataset_name, as_json=True)
    assert isinstance(result, list)
    return result


def format_retrieved_context(documents: Sequence[Document]) -> str:
    """Format retrieved LangChain documents as clean, labeled context.

    Each document is separated from the next one and includes its source and
    page when those values are available in the document metadata. Page
    numbers are converted from zero-based loader values to one-based numbers
    for display.

    Args:
        documents: Documents returned by a retriever.

    Returns:
        A string suitable for passing to an LLM prompt. If no documents were
        retrieved, returns a clear fallback message.
    """
    if not documents:
        return "No relevant context was retrieved."

    sections = []
    for index, document in enumerate(documents, start=1):
        metadata = document.metadata or {}
        source = metadata.get("source", "unknown source")
        page = metadata.get("page")
        location = f"{source}, page {page + 1}" if isinstance(page, int) else str(source)
        sections.append(f"[Context {index} | {location}]\n{document.page_content}")

    return "\n\n".join(sections)


__all__ = [
    "format_retrieved_context",
    "load_json",
    "load_langsmith_dataset",
    "load_langsmith_dataset_json",
    "load_yaml",
]
