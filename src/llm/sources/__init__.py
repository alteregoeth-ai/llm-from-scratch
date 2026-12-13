from collections.abc import Iterator
from typing import Any

from llm.sources.base import validate_source_type
from llm.sources.huggingface import iter_huggingface_records
from llm.sources.local import iter_local_records
from llm.sources.structured import extract_text


def iter_source_records(config: dict[str, Any]) -> Iterator[Any]:
    """Load records from the configured source."""

    source_type = config.get("type")
    validate_source_type(source_type)

    if source_type == "local":
        yield from iter_local_records(
            path=config.get("path", ""),
            file_format=config.get("format", "txt"),
            file_pattern=config.get("file_pattern", "**/*"),
            encoding=config.get("encoding", "utf-8"),
            document_format=config.get("document_format", "file"),
        )

    elif source_type == "huggingface":
        yield from iter_huggingface_records(config)


def iter_text_documents(config: dict[str, Any]) -> Iterator[str]:
    """Load dataset records and convert them into training documents."""

    fields = config.get("fields")
    template = config.get("template")
    separator = config.get("separator", "\n")

    for record in iter_source_records(config):
        text = extract_text(
            record,
            fields=fields,
            template=template,
            separator=separator,
        )

        if text.strip():
            yield text
