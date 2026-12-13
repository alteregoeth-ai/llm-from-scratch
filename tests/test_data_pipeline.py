import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from llm.data import (
    create_document_split,
    iter_cleaned_documents,
    iter_documents,
    load_token_ids,
    prepare_tokenized_data,
)
from llm.tokenizer import train_bpe_tokenizer


def test_complete_data_preparation_pipeline(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    for index in range(8):
        document = (
            f"The quick brown fox jumps over the lazy dog. "
            f"Document number {index}. "
            f"Numbers: 12345. "
            f"Training data example {index}.\n"
        )
        (raw_dir / f"document_{index}.txt").write_text(
            document * 3,
            encoding="utf-8",
        )

    documents = iter_cleaned_documents(
        iter_documents(
            raw_dir,
            file_pattern="*.txt",
            document_format="file",
            encoding="utf-8",
        )
    )

    split = create_document_split(
        documents,
        database_path=tmp_path / "split.sqlite3",
        validation_ratio=0.25,
        seed=42,
    )

    assert split.train_count == 6
    assert split.validation_count == 2

    output_dir = tmp_path / "artifacts"
    tokenizer_path = output_dir / "tokenizer.json"

    tokenizer = train_bpe_tokenizer(
        split,
        output_path=tokenizer_path,
        vocab_size=257,
    )

    assert tokenizer_path.exists()
    assert tokenizer.get_vocab_size() == 257

    eos_token_id = tokenizer.token_to_id("<|endoftext|>")
    assert eos_token_id is not None

    metadata = prepare_tokenized_data(
        split,
        tokenizer,
        output_dir=output_dir,
    )

    train_path = output_dir / "train_tokens.bin"
    validation_path = output_dir / "val_tokens.bin"
    metadata_path = output_dir / "metadata.json"

    assert train_path.exists()
    assert validation_path.exists()
    assert metadata_path.exists()

    saved_tokenizer = Tokenizer.from_file(str(tokenizer_path))
    assert saved_tokenizer.get_vocab_size() == 257
    assert saved_tokenizer.token_to_id("<|endoftext|>") == eos_token_id

    train_tokens = load_token_ids(train_path)
    validation_tokens = load_token_ids(validation_path)

    assert train_tokens.dtype == np.uint16
    assert validation_tokens.dtype == np.uint16

    assert len(train_tokens) == metadata["data"]["train"]["tokens"]
    assert len(validation_tokens) == metadata["data"]["validation"]["tokens"]

    assert train_path.stat().st_size == len(train_tokens) * 2
    assert validation_path.stat().st_size == len(validation_tokens) * 2

    assert np.count_nonzero(train_tokens == eos_token_id) == split.train_count
    assert np.count_nonzero(validation_tokens == eos_token_id) == split.validation_count

    assert metadata["data"]["train"]["documents"] == split.train_count
    assert metadata["data"]["validation"]["documents"] == split.validation_count

    assert metadata["data"]["total_documents"] == 8
    assert metadata["data"]["total_tokens"] == len(train_tokens) + len(validation_tokens)

    saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert saved_metadata == metadata

    assert metadata["tokenizer"]["type"] == "bpe"
    assert metadata["tokenizer"]["vocab_size"] == 257
    assert metadata["tokenizer"]["eos_token"] == "<|endoftext|>"
    assert metadata["tokenizer"]["eos_token_id"] == eos_token_id
    assert metadata["data"]["dtype"] == "uint16"
