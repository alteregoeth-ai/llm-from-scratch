import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from llm.data import create_document_split, load_token_ids, prepare_tokenized_data


class FakeTokenizer:
    """Simple tokenizer implementing the required interface."""

    def __init__(self, token_map: dict[str, list[int]]) -> None:
        self.token_map = token_map
        self.eos_token = "<|endoftext|>"
        self.vocab_size = 10

    def encode(self, text: str) -> SimpleNamespace:
        return SimpleNamespace(ids=self.token_map[text])

    def get_vocab_size(self) -> int:
        return self.vocab_size

    def token_to_id(self, token: str) -> int | None:
        if token == self.eos_token:
            return 0
        return None


def make_split(tmp_path: Path):
    return create_document_split(
        documents=[
            "train one",
            "train two",
            "train three",
            "train four",
            "validation one",
            "validation two",
        ],
        database_path=tmp_path / "split.sqlite3",
        validation_ratio=0.33,
        seed=42,
    )


def test_prepare_tokenized_data_creates_both_token_files_and_metadata(
    tmp_path: Path,
) -> None:
    split = make_split(tmp_path)

    tokenizer = FakeTokenizer(
        {
            "train one": [1, 2],
            "train two": [3],
            "train three": [4, 5],
            "train four": [6],
            "validation one": [7, 8],
            "validation two": [9],
        }
    )

    output_dir = tmp_path / "artifacts"

    metadata = prepare_tokenized_data(
        document_split=split,
        tokenizer=tokenizer,
        output_dir=output_dir,
    )

    train_tokens = load_token_ids(output_dir / "train_tokens.bin")
    validation_tokens = load_token_ids(output_dir / "val_tokens.bin")

    assert train_tokens.dtype == np.uint16
    assert validation_tokens.dtype == np.uint16

    assert len(train_tokens) == metadata["data"]["train"]["tokens"]
    assert len(validation_tokens) == metadata["data"]["validation"]["tokens"]

    assert metadata["tokenizer"]["vocab_size"] == 10
    assert metadata["tokenizer"]["eos_token_id"] == 0
    assert metadata["data"]["total_documents"] == 6
    assert metadata["data"]["total_tokens"] == len(train_tokens) + len(validation_tokens)

    saved_metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))

    assert saved_metadata == metadata


def test_prepare_tokenized_data_uses_same_tokenizer_for_both_splits(
    tmp_path: Path,
) -> None:
    split = make_split(tmp_path)

    tokenizer = FakeTokenizer(
        {
            "train one": [1],
            "train two": [2],
            "train three": [3],
            "train four": [4],
            "validation one": [5],
            "validation two": [6],
        }
    )

    prepare_tokenized_data(split, tokenizer, tmp_path / "artifacts")

    train_tokens = load_token_ids(tmp_path / "artifacts" / "train_tokens.bin")
    validation_tokens = load_token_ids(tmp_path / "artifacts" / "val_tokens.bin")

    assert set(train_tokens).issubset(set(range(tokenizer.vocab_size)))
    assert set(validation_tokens).issubset(set(range(tokenizer.vocab_size)))


def test_prepare_tokenized_data_rejects_missing_eos_token(tmp_path: Path) -> None:
    split = make_split(tmp_path)
    tokenizer = FakeTokenizer({})

    tokenizer.token_to_id = lambda token: None

    with pytest.raises(ValueError, match="EOS token"):
        prepare_tokenized_data(split, tokenizer, tmp_path / "artifacts")


def test_prepare_tokenized_data_rejects_empty_output_dir(tmp_path: Path) -> None:
    split = make_split(tmp_path)
    tokenizer = FakeTokenizer({})

    with pytest.raises(ValueError, match="output_dir"):
        prepare_tokenized_data(split, tokenizer, "")


def test_prepare_tokenized_data_rejects_empty_eos_token(tmp_path: Path) -> None:
    split = make_split(tmp_path)
    tokenizer = FakeTokenizer({})

    with pytest.raises(ValueError, match="eos_token"):
        prepare_tokenized_data(
            split,
            tokenizer,
            tmp_path / "artifacts",
            eos_token="",
        )


def test_prepare_tokenized_data_rejects_document_count_mismatch(
    tmp_path: Path,
) -> None:
    split = make_split(tmp_path)

    incorrect_split = type(split)(
        database_path=split.database_path,
        train_count=split.train_count + 1,
        validation_count=split.validation_count,
    )

    tokenizer = FakeTokenizer(
        {
            "train one": [1],
            "train two": [2],
            "train three": [3],
            "train four": [4],
            "validation one": [5],
            "validation two": [6],
        }
    )

    with pytest.raises(ValueError, match="training document count"):
        prepare_tokenized_data(
            incorrect_split,
            tokenizer,
            tmp_path / "artifacts",
        )


def test_prepare_tokenized_data_rejects_empty_validation_split(
    tmp_path: Path,
) -> None:
    split = make_split(tmp_path)

    incorrect_split = type(split)(
        database_path=split.database_path,
        train_count=split.train_count,
        validation_count=0,
    )

    tokenizer = FakeTokenizer({})

    with pytest.raises(ValueError, match="both contain documents"):
        prepare_tokenized_data(
            incorrect_split,
            tokenizer,
            tmp_path / "artifacts",
        )
