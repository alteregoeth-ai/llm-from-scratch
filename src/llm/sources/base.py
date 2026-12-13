from collections.abc import Iterable, Iterator
from typing import Any, Protocol


class RecordSource(Protocol):
    """Interface implemented by dataset sources."""

    def iter_records(self) -> Iterator[Any]: ...


def validate_source_type(source_type: str) -> None:
    """Validate the configured source type."""

    supported = {"local", "huggingface"}

    if source_type not in supported:
        raise ValueError(
            f"Unsupported data source type: {source_type!r}. "
            f"Supported types: {', '.join(sorted(supported))}."
        )


def ensure_iterable(records: Iterable[Any]) -> Iterator[Any]:
    """Return an iterator for a record collection."""

    return iter(records)
