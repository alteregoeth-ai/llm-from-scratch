from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from llm.data import encode_documents_to_file, load_token_ids


class FakeTokenizer:
    """Simple tokenizer for testing streaming encoding."""

    def __init__(self, token_map: dict[str, list[int]]) -> None:
        self.token_map = token_map

    def encode(self, text: str) -> SimpleNamespace:
        return SimpleNamespace(ids=self.token_map[text])


def test_encode_documents_to_file_writes_tokens_and_eos(tmp_path: Path) -> None:
    tokenizer = FakeTokenizer(
        {
            "first": [1, 2, 3],
            "second": [4, 5],
        }
    )
    output_path = tmp_path / "train_tokens.bin"

    token_count = encode_documents_to_file(
        documents=["first", "second"],
        tokenizer=tokenizer,
        eos_token_id=0,
        vocab_size=10,
        output_path=output_path,
    )

    tokens = load_token_ids(output_path)

    assert token_count == 7
    assert tokens.dtype == np.uint16
    assert tokens.tolist() == [1, 2, 3, 0, 4, 5, 0]


def test_encode_documents_to_file_supports_generators(tmp_path: Path) -> None:
    tokenizer = FakeTokenizer(
        {
            "first": [1, 2],
            "second": [3, 4],
        }
    )
    output_path = tmp_path / "tokens.bin"

    def documents():
        yield "first"
        yield "second"

    token_count = encode_documents_to_file(
        documents=documents(),
        tokenizer=tokenizer,
        eos_token_id=0,
        vocab_size=10,
        output_path=output_path,
    )

    assert token_count == 6
    assert load_token_ids(output_path).tolist() == [1, 2, 0, 3, 4, 0]


def test_encode_documents_to_file_handles_empty_documents(tmp_path: Path) -> None:
    tokenizer = FakeTokenizer({"": []})
    output_path = tmp_path / "tokens.bin"

    token_count = encode_documents_to_file(
        documents=[""],
        tokenizer=tokenizer,
        eos_token_id=0,
        vocab_size=10,
        output_path=output_path,
    )

    assert token_count == 1
    assert load_token_ids(output_path).tolist() == [0]


def test_encode_documents_to_file_handles_empty_input(tmp_path: Path) -> None:
    tokenizer = FakeTokenizer({})
    output_path = tmp_path / "tokens.bin"

    token_count = encode_documents_to_file(
        documents=iter(()),
        tokenizer=tokenizer,
        eos_token_id=0,
        vocab_size=10,
        output_path=output_path,
    )

    assert token_count == 0
    assert output_path.exists()
    assert output_path.stat().st_size == 0


def test_encode_documents_to_file_creates_parent_directories(tmp_path: Path) -> None:
    tokenizer = FakeTokenizer({"document": [1, 2]})
    output_path = tmp_path / "nested" / "data" / "tokens.bin"

    encode_documents_to_file(
        documents=["document"],
        tokenizer=tokenizer,
        eos_token_id=0,
        vocab_size=10,
        output_path=output_path,
    )

    assert output_path.exists()
    assert load_token_ids(output_path).tolist() == [1, 2, 0]


def test_encode_documents_to_file_rejects_out_of_range_token(
    tmp_path: Path,
) -> None:
    tokenizer = FakeTokenizer({"document": [1, 10]})
    output_path = tmp_path / "tokens.bin"

    with pytest.raises(ValueError, match="outside the vocabulary"):
        encode_documents_to_file(
            documents=["document"],
            tokenizer=tokenizer,
            eos_token_id=0,
            vocab_size=10,
            output_path=output_path,
        )

    assert not output_path.exists()


def test_encode_documents_to_file_preserves_existing_file_on_error(
    tmp_path: Path,
) -> None:
    tokenizer = FakeTokenizer(
        {
            "valid": [1, 2],
            "invalid": [10],
        }
    )
    output_path = tmp_path / "tokens.bin"
    output_path.write_bytes(b"previous data")

    with pytest.raises(ValueError, match="outside the vocabulary"):
        encode_documents_to_file(
            documents=["valid", "invalid"],
            tokenizer=tokenizer,
            eos_token_id=0,
            vocab_size=10,
            output_path=output_path,
        )

    assert output_path.read_bytes() == b"previous data"
    assert list(tmp_path.glob("*.tmp")) == []


def test_encode_documents_to_file_rejects_invalid_eos_id(tmp_path: Path) -> None:
    tokenizer = FakeTokenizer({})

    with pytest.raises(ValueError, match="eos_token_id"):
        encode_documents_to_file(
            documents=[],
            tokenizer=tokenizer,
            eos_token_id=10,
            vocab_size=10,
            output_path=tmp_path / "tokens.bin",
        )


def test_encode_documents_to_file_rejects_vocab_size_above_uint16(
    tmp_path: Path,
) -> None:
    tokenizer = FakeTokenizer({})

    with pytest.raises(ValueError, match="uint16"):
        encode_documents_to_file(
            documents=[],
            tokenizer=tokenizer,
            eos_token_id=0,
            vocab_size=65537,
            output_path=tmp_path / "tokens.bin",
        )


def test_encode_documents_to_file_rejects_non_string_document(
    tmp_path: Path,
) -> None:
    tokenizer = FakeTokenizer({})

    with pytest.raises(TypeError, match="Documents must be strings"):
        encode_documents_to_file(
            documents=[123],
            tokenizer=tokenizer,
            eos_token_id=0,
            vocab_size=10,
            output_path=tmp_path / "tokens.bin",
        )


def test_encode_documents_to_file_rejects_empty_output_path() -> None:
    tokenizer = FakeTokenizer({})

    with pytest.raises(ValueError, match="output_path"):
        encode_documents_to_file(
            documents=[],
            tokenizer=tokenizer,
            eos_token_id=0,
            vocab_size=10,
            output_path="",
        )
