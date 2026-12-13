import hashlib
import json
import os
import sqlite3
import tempfile
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


class TokenizerProtocol(Protocol):
    """Minimal interface required from a tokenizer."""

    def encode(self, text: str) -> object: ...

    def get_vocab_size(self) -> int: ...

    def token_to_id(self, token: str) -> int | None: ...


@dataclass(frozen=True)
class SQLiteDocumentSplit:
    """Disk-backed train and validation document split."""

    database_path: Path
    train_count: int
    validation_count: int

    def iter_split(self, split: str) -> Iterator[str]:
        """Yield documents from the requested split in their original order."""

        if split not in {"train", "validation"}:
            raise ValueError("split must be either 'train' or 'validation'.")

        with closing(sqlite3.connect(self.database_path, check_same_thread=False)) as connection:
            cursor = connection.execute(
                """
                SELECT document
                FROM documents
                WHERE split = ?
                ORDER BY document_index
                """,
                (split,),
            )

            for (document,) in cursor:
                yield document

    def iter_train(self) -> Iterator[str]:
        """Yield training documents."""

        return self.iter_split("train")

    def iter_validation(self) -> Iterator[str]:
        """Yield validation documents."""

        return self.iter_split("validation")


def iter_documents(
    source_dir: str | Path,
    file_pattern: str = "*.txt",
    document_format: str = "file",
    encoding: str = "utf-8",
) -> Iterator[str]:
    """Yield documents from text files without loading the entire corpus into memory."""

    source_path = Path(source_dir)

    if not source_path.exists():
        raise FileNotFoundError(f"Source directory not found: {source_path}")

    if not source_path.is_dir():
        raise NotADirectoryError(f"Source path is not a directory: {source_path}")

    if not file_pattern:
        raise ValueError("file_pattern must not be empty.")

    if document_format not in {"file", "line"}:
        raise ValueError("document_format must be either 'file' or 'line'.")

    if not encoding:
        raise ValueError("encoding must not be empty.")

    files = sorted(path for path in source_path.glob(file_pattern) if path.is_file())

    for path in files:
        if document_format == "file":
            document = path.read_text(encoding=encoding)

            if document.strip():
                yield document
        else:
            with path.open("r", encoding=encoding) as file:
                for line in file:
                    document = line.rstrip("\r\n")

                    if document.strip():
                        yield document


def normalize_document(document: str) -> str:
    """Normalize Unicode, whitespace, and paragraph breaks in a document."""

    if not isinstance(document, str):
        raise TypeError("Documents must be strings.")

    document = unicodedata.normalize("NFC", document)
    document = document.replace("\r\n", "\n").replace("\r", "\n")

    normalized_lines = [" ".join(line.split()) for line in document.split("\n")]

    result: list[str] = []
    previous_line_was_empty = False

    for line in normalized_lines:
        if not line:
            if result and not previous_line_was_empty:
                result.append("")

            previous_line_was_empty = True
        else:
            result.append(line)
            previous_line_was_empty = False

    return "\n".join(result).strip()


def iter_cleaned_documents(documents: Iterable[str]) -> Iterator[str]:
    """Normalize documents and remove exact duplicates using a temporary SQLite database."""

    with tempfile.TemporaryDirectory(prefix="llm_dedup_") as temp_dir:
        database_path = Path(temp_dir) / "documents.sqlite3"

        with closing(sqlite3.connect(database_path)) as connection:
            with connection:
                connection.execute(
                    """
                    CREATE TABLE seen_documents (
                        document_hash BLOB PRIMARY KEY
                    )
                    """
                )

                for document in documents:
                    normalized = normalize_document(document)

                    if not normalized:
                        continue

                    document_hash = hashlib.sha256(normalized.encode("utf-8")).digest()

                    cursor = connection.execute(
                        """
                        INSERT OR IGNORE INTO seen_documents (document_hash)
                        VALUES (?)
                        """,
                        (document_hash,),
                    )

                    if cursor.rowcount == 1:
                        yield normalized


def create_document_split(
    documents: Iterable[str],
    database_path: str | Path,
    validation_ratio: float = 0.02,
    seed: int = 42,
) -> SQLiteDocumentSplit:
    """Store documents in SQLite and create a deterministic disk-backed split."""

    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0 and 1.")

    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        path.unlink()

    with closing(sqlite3.connect(path)) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE documents (
                    document_index INTEGER PRIMARY KEY,
                    document TEXT NOT NULL,
                    split_key BLOB NOT NULL,
                    split TEXT NOT NULL DEFAULT 'train'
                )
                """
            )

            for document_index, document in enumerate(documents):
                if not isinstance(document, str):
                    raise TypeError("Documents must be strings.")

                split_key = hashlib.sha256(f"{seed}:{document_index}".encode()).digest()

                connection.execute(
                    """
                    INSERT INTO documents (document_index, document, split_key)
                    VALUES (?, ?, ?)
                    """,
                    (document_index, document, split_key),
                )

            document_count = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]

            if document_count < 2:
                raise ValueError("At least two documents are required.")

            validation_size = max(1, round(document_count * validation_ratio))
            validation_size = min(validation_size, document_count - 1)

            connection.execute(
                """
                UPDATE documents
                SET split = 'validation'
                WHERE document_index IN (
                    SELECT document_index
                    FROM documents
                    ORDER BY split_key
                    LIMIT ?
                )
                """,
                (validation_size,),
            )

            connection.execute(
                "CREATE INDEX documents_split_order ON documents (split, document_index)"
            )

    return SQLiteDocumentSplit(
        database_path=path,
        train_count=document_count - validation_size,
        validation_count=validation_size,
    )


def split_documents(
    documents: Sequence[str],
    validation_ratio: float = 0.02,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Split documents deterministically into train and validation sets."""

    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0 and 1.")

    if len(documents) < 2:
        raise ValueError("At least two documents are required.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(documents))

    validation_size = max(1, round(len(documents) * validation_ratio))
    validation_size = min(validation_size, len(documents) - 1)

    validation_indices = set(indices[:validation_size].tolist())

    train_documents = [
        document for index, document in enumerate(documents) if index not in validation_indices
    ]
    validation_documents = [
        document for index, document in enumerate(documents) if index in validation_indices
    ]

    return train_documents, validation_documents


def _validate_encoding_settings(eos_token_id: int, vocab_size: int) -> None:
    """Validate settings shared by document encoding functions."""

    if not isinstance(eos_token_id, int) or not isinstance(vocab_size, int):
        raise TypeError("eos_token_id and vocab_size must be integers.")

    if vocab_size < 1:
        raise ValueError("vocab_size must be positive.")

    if not 0 <= eos_token_id < vocab_size:
        raise ValueError("eos_token_id must be within the vocabulary.")

    if vocab_size > np.iinfo(np.uint16).max + 1:
        raise ValueError("vocab_size exceeds the uint16 token range.")


def _encode_document(
    document: str,
    tokenizer: TokenizerProtocol,
    eos_token_id: int,
    vocab_size: int,
) -> np.ndarray:
    """Encode one document and append EOS."""

    if not isinstance(document, str):
        raise TypeError("Documents must be strings.")

    encoded = tokenizer.encode(document)
    token_ids = getattr(encoded, "ids", None)

    if token_ids is None:
        raise TypeError("tokenizer.encode(text) must return an object with ids.")

    tokens = np.asarray(token_ids, dtype=np.int64)

    if tokens.size and (tokens.min() < 0 or tokens.max() >= vocab_size):
        raise ValueError("Tokenizer produced an ID outside the vocabulary.")

    document_tokens = np.empty(tokens.size + 1, dtype=np.uint16)

    if tokens.size:
        document_tokens[:-1] = tokens.astype(np.uint16)

    document_tokens[-1] = eos_token_id

    return document_tokens


def encode_documents(
    documents: Sequence[str],
    tokenizer: TokenizerProtocol,
    eos_token_id: int,
    vocab_size: int,
) -> np.ndarray:
    """Encode documents and append EOS after each document."""

    _validate_encoding_settings(eos_token_id, vocab_size)

    encoded_parts = [
        _encode_document(document, tokenizer, eos_token_id, vocab_size) for document in documents
    ]

    if not encoded_parts:
        return np.empty(0, dtype=np.uint16)

    return np.concatenate(encoded_parts)


def encode_documents_to_file(
    documents: Iterable[str],
    tokenizer: TokenizerProtocol,
    eos_token_id: int,
    vocab_size: int,
    output_path: str | Path,
) -> int:
    """Stream encoded documents to an atomic uint16 binary file."""

    _validate_encoding_settings(eos_token_id, vocab_size)

    if not str(output_path).strip():
        raise ValueError("output_path must not be empty.")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Path | None = None
    token_count = 0

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f"{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)

            for document in documents:
                document_tokens = _encode_document(
                    document=document,
                    tokenizer=tokenizer,
                    eos_token_id=eos_token_id,
                    vocab_size=vocab_size,
                )

                document_tokens.tofile(output_file)
                token_count += document_tokens.size

            output_file.flush()
            os.fsync(output_file.fileno())

        os.replace(temporary_path, path)
        temporary_path = None

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return token_count


def _write_json_atomic(data: dict, output_path: Path) -> None:
    """Write JSON atomically."""

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f"{output_path.name}.",
            suffix=".tmp",
            dir=output_path.parent,
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)

            json.dump(data, output_file, indent=2, ensure_ascii=False)
            output_file.write("\n")
            output_file.flush()
            os.fsync(output_file.fileno())

        os.replace(temporary_path, output_path)
        temporary_path = None

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def prepare_tokenized_data(
    document_split: SQLiteDocumentSplit,
    tokenizer: TokenizerProtocol,
    output_dir: str | Path,
    eos_token: str = "<|endoftext|>",
) -> dict:
    """Encode train and validation splits and save token files and metadata."""

    if not str(output_dir).strip():
        raise ValueError("output_dir must not be empty.")

    if not eos_token:
        raise ValueError("eos_token must not be empty.")

    if document_split.train_count < 1 or document_split.validation_count < 1:
        raise ValueError("Train and validation splits must both contain documents.")

    vocab_size = tokenizer.get_vocab_size()
    eos_token_id = tokenizer.token_to_id(eos_token)

    if eos_token_id is None:
        raise ValueError(f"EOS token {eos_token!r} is missing from the tokenizer.")

    _validate_encoding_settings(eos_token_id, vocab_size)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    def counted_documents(
        documents: Iterable[str],
        counter: list[int],
    ) -> Iterator[str]:
        for document in documents:
            counter[0] += 1
            yield document

    train_counter = [0]
    validation_counter = [0]

    train_tokens = encode_documents_to_file(
        documents=counted_documents(document_split.iter_train(), train_counter),
        tokenizer=tokenizer,
        eos_token_id=eos_token_id,
        vocab_size=vocab_size,
        output_path=output_path / "train_tokens.bin",
    )

    train_document_count = train_counter[0]

    if train_document_count != document_split.train_count:
        raise ValueError("Actual training document count does not match the split metadata.")

    validation_tokens = encode_documents_to_file(
        documents=counted_documents(document_split.iter_validation(), validation_counter),
        tokenizer=tokenizer,
        eos_token_id=eos_token_id,
        vocab_size=vocab_size,
        output_path=output_path / "val_tokens.bin",
    )

    validation_document_count = validation_counter[0]

    if validation_document_count != document_split.validation_count:
        raise ValueError("Actual validation document count does not match the split metadata.")

    metadata = {
        "format_version": 1,
        "tokenizer": {
            "type": "bpe",
            "vocab_size": vocab_size,
            "eos_token": eos_token,
            "eos_token_id": eos_token_id,
        },
        "data": {
            "dtype": "uint16",
            "train": {
                "file": "train_tokens.bin",
                "documents": train_document_count,
                "tokens": train_tokens,
            },
            "validation": {
                "file": "val_tokens.bin",
                "documents": validation_document_count,
                "tokens": validation_tokens,
            },
            "total_documents": train_document_count + validation_document_count,
            "total_tokens": train_tokens + validation_tokens,
        },
    }

    _write_json_atomic(metadata, output_path / "metadata.json")

    return metadata


def save_token_ids(token_ids: np.ndarray, output_path: str | Path) -> Path:
    """Save token IDs as a flat uint16 binary file."""

    if token_ids.ndim != 1:
        raise ValueError("token_ids must be a one-dimensional array.")

    if token_ids.dtype != np.uint16:
        raise ValueError("token_ids must have dtype uint16.")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    token_ids.tofile(path)

    return path


def load_token_ids(input_path: str | Path) -> np.ndarray:
    """Load token IDs from a flat uint16 binary file."""

    return np.fromfile(input_path, dtype=np.uint16)
