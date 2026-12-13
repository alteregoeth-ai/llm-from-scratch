from pathlib import Path

import pytest
from tokenizers import Tokenizer, pre_tokenizers

from llm.tokenizer import train_bpe_tokenizer


class TrainingSplit:
    """Test split that exposes training documents only."""

    def __init__(self, documents: list[str]) -> None:
        self.documents = documents
        self.train_count = len(documents)

    def iter_train(self):
        return iter(self.documents)

    def iter_validation(self):
        raise AssertionError("Validation documents must not be used for tokenizer training.")


def test_train_bpe_tokenizer_saves_tokenizer(tmp_path: Path) -> None:
    split = TrainingSplit(
        [
            "2+2=4",
            "3+3=6",
            "5*5=25",
            "10-3=7",
        ]
    )
    output_path = tmp_path / "artifacts" / "tokenizer.json"

    tokenizer = train_bpe_tokenizer(
        document_split=split,
        output_path=output_path,
        vocab_size=257,
    )

    assert output_path.exists()
    assert isinstance(tokenizer, Tokenizer)
    assert tokenizer.get_vocab_size() == 257
    assert tokenizer.token_to_id("<|endoftext|>") is not None

    loaded_tokenizer = Tokenizer.from_file(str(output_path))

    assert loaded_tokenizer.get_vocab_size() == 257
    assert loaded_tokenizer.token_to_id("<|endoftext|>") is not None


def test_train_bpe_tokenizer_uses_only_training_documents(tmp_path: Path) -> None:
    split = TrainingSplit(
        [
            "training document one",
            "training document two",
        ]
    )

    tokenizer = train_bpe_tokenizer(
        document_split=split,
        output_path=tmp_path / "tokenizer.json",
        vocab_size=257,
    )

    assert tokenizer.token_to_id("<|endoftext|>") is not None


def test_train_bpe_tokenizer_uses_bytelevel(tmp_path: Path) -> None:
    split = TrainingSplit(["hello world", "another document"])

    tokenizer = train_bpe_tokenizer(
        document_split=split,
        output_path=tmp_path / "tokenizer.json",
        vocab_size=257,
    )

    assert isinstance(tokenizer.pre_tokenizer, pre_tokenizers.ByteLevel)


def test_train_bpe_tokenizer_rejects_too_small_vocab_size(tmp_path: Path) -> None:
    split = TrainingSplit(["document one", "document two"])
    minimum_vocab_size = len(pre_tokenizers.ByteLevel.alphabet()) + 1

    with pytest.raises(ValueError, match="at least"):
        train_bpe_tokenizer(
            document_split=split,
            output_path=tmp_path / "tokenizer.json",
            vocab_size=minimum_vocab_size - 1,
        )


def test_train_bpe_tokenizer_rejects_empty_eos_token(tmp_path: Path) -> None:
    split = TrainingSplit(["document one", "document two"])

    with pytest.raises(ValueError, match="eos_token"):
        train_bpe_tokenizer(
            document_split=split,
            output_path=tmp_path / "tokenizer.json",
            vocab_size=257,
            eos_token="",
        )


def test_train_bpe_tokenizer_rejects_empty_training_split(tmp_path: Path) -> None:
    split = TrainingSplit([])

    with pytest.raises(ValueError, match="at least one document"):
        train_bpe_tokenizer(
            document_split=split,
            output_path=tmp_path / "tokenizer.json",
            vocab_size=257,
        )


def test_train_bpe_tokenizer_rejects_empty_output_path() -> None:
    split = TrainingSplit(["document one", "document two"])

    with pytest.raises(ValueError, match="output_path"):
        train_bpe_tokenizer(
            document_split=split,
            output_path="",
            vocab_size=257,
        )
