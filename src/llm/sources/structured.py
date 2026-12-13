from collections.abc import Mapping
from typing import Any


def _get_field(record: Mapping[str, Any], field: str) -> Any:
    """Get a possibly nested field using dot notation."""

    value: Any = record

    for part in field.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise KeyError(field)

        value = value[part]

    return value


def _stringify(value: Any, field: str) -> str:
    """Convert a field value into text."""

    if value is None:
        return ""

    if isinstance(value, (str, int, float, bool)):
        return str(value)

    raise TypeError(
        f"Field {field!r} must contain a string or scalar value, got {type(value).__name__}."
    )


def extract_text(
    record: Any,
    fields: list[str] | None = None,
    template: str | None = None,
    separator: str = "\n",
) -> str:
    """Extract text from a dataset record."""

    if isinstance(record, str):
        if fields or template:
            raise ValueError(
                "Field extraction and templates cannot be used with plain text records."
            )

        return record

    if not isinstance(record, Mapping):
        raise TypeError(
            f"Dataset records must be strings or mappings, got {type(record).__name__}."
        )

    if template is not None:
        if not isinstance(template, str) or not template:
            raise ValueError("template must be a non-empty string.")

        class FieldMapping(dict):
            def __missing__(self, key: str) -> str:
                try:
                    value = _get_field(record, key)
                except KeyError as error:
                    raise KeyError(f"Template references missing field: {key!r}.") from error

                return _stringify(value, key)

        return template.format_map(FieldMapping())

    if not fields:
        raise ValueError(
            "Structured records require either 'fields' or 'template' "
            "to specify which data should become training text."
        )

    if not isinstance(separator, str):
        raise TypeError("separator must be a string.")

    values = []

    for field in fields:
        if not isinstance(field, str) or not field.strip():
            raise ValueError("Every field name must be a non-empty string.")

        try:
            value = _get_field(record, field)
        except KeyError as error:
            raise KeyError(
                f"Configured field {field!r} was not found in a dataset record."
            ) from error

        text = _stringify(value, field)

        if text:
            values.append(text)

    return separator.join(values)
