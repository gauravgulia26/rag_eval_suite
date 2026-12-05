"""Upload JSON examples as a LangSmith dataset.

Run directly with::

    python -m rag_eval_suite.cli.upload_dataset ./data/eval --dataset-name my-eval
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Any

import typer
from dotenv import load_dotenv
from langsmith import Client
from rich import print
from rich.progress import BarColumn, Progress, TextColumn, TimeRemainingColumn

from rag_eval_suite.utils.get_root import get_project_root

app = typer.Typer(help="Upload JSON evaluation examples to a LangSmith dataset.")


def _load_examples(path: Path) -> list[dict[str, Any]]:
    """Load one JSON object or a JSON array of example objects from ``path``."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise typer.BadParameter(f"Invalid JSON in {path}: {exc}") from exc

    if isinstance(payload, dict) and "examples" in payload:
        payload = payload["examples"]
    elif isinstance(payload, dict):
        payload = [payload]

    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise typer.BadParameter(
            f"{path} must contain a JSON object, an array of objects, "
            "or an object with an 'examples' array."
        )

    normalised: list[dict[str, Any]] = []
    for index, example in enumerate(payload, start=1):
        if "inputs" not in example and "query" in example:
            example = {
                "inputs": {"query": example["query"]},
                "outputs": {"answer": example["ideal_answer"]}
                if "ideal_answer" in example
                else None,
                "metadata": {"unique_id": example["unique_id"]}
                if "unique_id" in example
                else None,
            }
        if not isinstance(example.get("inputs"), dict):
            raise typer.BadParameter(f"{path} example {index} must have an 'inputs' object.")
        if "outputs" in example and example["outputs"] is not None and not isinstance(
            example["outputs"], dict
        ):
            raise typer.BadParameter(
                f"{path} example {index} must have an 'outputs' object or null."
            )

        normalised.append(example)

    return normalised


def _find_json_files(path: Path) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() != ".json":
            raise typer.BadParameter(f"Expected a .json file, got {path}")
        return [path]
    if path.is_dir():
        files = sorted(path.rglob("*.json"))
        if not files:
            raise typer.BadParameter(f"No JSON files found in {path}")
        return files
    raise typer.BadParameter(f"Input path does not exist: {path}")


def _normalise_example(example: dict[str, Any]) -> dict[str, Any]:
    """Keep only fields accepted by LangSmith's example creation API."""
    allowed = {"inputs", "outputs", "metadata", "split", "id", "created_at"}
    return {key: value for key, value in example.items() if key in allowed}


@app.command()
def upload_dataset(
    input_path: Annotated[
        Path,
        typer.Argument(help="A JSON file or directory containing JSON files."),
    ],
    dataset_name: Annotated[
        str,
        typer.Option("--dataset-name", help="Name for the new LangSmith dataset."),
    ],
    project: Annotated[
        str | None,
        typer.Option(
            "--project",
            help="User-defined LangSmith project name used for the upload context.",
        ),
    ] = None,
    description: Annotated[
        str | None,
        typer.Option("--description", help="Optional dataset description."),
    ] = None,
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", min=1, help="Number of examples sent per API request."),
    ] = 100,
):
    """Create a LangSmith dataset and upload examples from JSON files."""
    load_dotenv(dotenv_path=get_project_root() / ".env")
    if project:
        os.environ["LANGSMITH_PROJECT"] = project

    files = _find_json_files(input_path)
    examples = [
        _normalise_example(example)
        for path in files
        for example in _load_examples(path)
    ]
    if not examples:
        raise typer.BadParameter("The input contains no examples.")

    client = Client()
    dataset = client.create_dataset(dataset_name, description=description)

    with Progress(
        TextColumn("Uploading examples"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeRemainingColumn(),
    ) as progress:
        task = progress.add_task("upload", total=len(examples))
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            client.create_examples(dataset_id=dataset.id, examples=batch, max_concurrency=1)
            progress.advance(task, len(batch))

    print(
        "[green]LangSmith dataset upload completed[/green] — "
        f"dataset={dataset_name!r}, examples={len(examples)}, "
        f"files={len(files)}"
        + (f", project={project!r}" if project else "")
    )


if __name__ == "__main__":
    app()
