import os
from collections.abc import Iterator
from typing import Any


def iter_huggingface_records(config: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Stream records from a Hugging Face dataset."""

    try:
        from datasets import load_dataset
    except ImportError as error:
        raise ImportError(
            "Hugging Face dataset support requires the 'datasets' package. "
            "Install it with: pip install datasets"
        ) from error

    dataset_path = config.get("path")
    split = config.get("split", "train")

    if not isinstance(dataset_path, str) or not dataset_path.strip():
        raise ValueError("Hugging Face source requires a non-empty 'path'.")

    if not isinstance(split, str) or not split.strip():
        raise ValueError("Hugging Face source requires a non-empty 'split'.")

    streaming = config.get("streaming", True)

    if not isinstance(streaming, bool):
        raise TypeError("huggingface.streaming must be a boolean.")

    load_kwargs: dict[str, Any] = {
        "path": dataset_path,
        "split": split,
        "streaming": streaming,
    }

    dataset_name = config.get("name")

    if dataset_name is not None:
        load_kwargs["name"] = dataset_name

    revision = config.get("revision")

    if revision is not None:
        load_kwargs["revision"] = revision

    token_env = config.get("token_env", "HF_TOKEN")

    if token_env:
        token = os.environ.get(token_env)

        if token:
            load_kwargs["token"] = token

    dataset = load_dataset(**load_kwargs)

    yield from dataset
