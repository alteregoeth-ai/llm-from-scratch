import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def _get_files(path: Path, file_pattern: str) -> list[Path]:
    """Find source files in a directory or return a single source file."""

    if not path.exists():
        raise FileNotFoundError(f"Local dataset path not found: {path}")

    if path.is_file():
        return [path]

    if not path.is_dir():
        raise ValueError(f"Invalid local dataset path: {path}")

    files = sorted(item for item in path.glob(file_pattern) if item.is_file())

    if not files:
        raise FileNotFoundError(f"No files matching {file_pattern!r} found in {path}.")

    return files


def _iter_text_file(
    path: Path,
    document_format: str,
    encoding: str,
) -> Iterator[str]:
    """Read plain text documents."""

    if document_format == "file":
        text = path.read_text(encoding=encoding)

        if text.strip():
            yield text

    elif document_format == "line":
        with path.open("r", encoding=encoding) as file:
            for line in file:
                line = line.rstrip("\r\n")

                if line.strip():
                    yield line

    else:
        raise ValueError("document_format must be either 'file' or 'line'.")


def _iter_json_file(path: Path, encoding: str) -> Iterator[dict[str, Any]]:
    """Stream records from a JSON object or top-level JSON array."""

    import ijson

    with path.open("rb") as file:
        first_event = next(ijson.parse(file), None)

        if first_event is None:
            return

        file.seek(0)

        if first_event[1] == "start_array":
            yield from ijson.items(file, "item")

        elif first_event[1] == "start_map":
            yield from ijson.items(file, "")

        else:
            raise ValueError(f"JSON file must contain an object or array of objects: {path}")


def _iter_jsonl_file(path: Path, encoding: str) -> Iterator[dict[str, Any]]:
    """Stream JSON Lines records."""

    with path.open("r", encoding=encoding) as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path}, line {line_number}: {error}") from error

            yield record


def _iter_csv_file(path: Path, encoding: str) -> Iterator[dict[str, Any]]:
    """Stream CSV records as dictionaries."""

    with path.open("r", encoding=encoding, newline="") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError(f"CSV file has no header: {path}")

        yield from reader


def _iter_parquet_file(path: Path) -> Iterator[dict[str, Any]]:
    """Stream Parquet records in batches."""

    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ImportError(
            "Parquet support requires the 'pyarrow' package. Install it with: pip install pyarrow"
        ) from error

    parquet_file = pq.ParquetFile(path)

    for batch in parquet_file.iter_batches(batch_size=10_000):
        yield from batch.to_pylist()


def iter_local_records(
    path: str | Path,
    file_format: str = "txt",
    file_pattern: str = "**/*",
    encoding: str = "utf-8",
    document_format: str = "file",
) -> Iterator[Any]:
    """Yield records from local files without loading the entire dataset."""

    source_path = Path(path)

    if not encoding:
        raise ValueError("encoding must not be empty.")

    supported_formats = {"txt", "json", "jsonl", "csv", "parquet"}

    if file_format not in supported_formats:
        raise ValueError(
            "Unsupported local file format. Supported formats: txt, json, jsonl, csv, parquet."
        )

    if not file_pattern:
        raise ValueError("file_pattern must not be empty.")

    files = _get_files(source_path, file_pattern)

    for file_path in files:
        if file_format == "txt":
            yield from _iter_text_file(
                file_path,
                document_format=document_format,
                encoding=encoding,
            )

        elif file_format == "json":
            yield from _iter_json_file(file_path, encoding)

        elif file_format == "jsonl":
            yield from _iter_jsonl_file(file_path, encoding)

        elif file_format == "csv":
            yield from _iter_csv_file(file_path, encoding)

        elif file_format == "parquet":
            yield from _iter_parquet_file(file_path)
