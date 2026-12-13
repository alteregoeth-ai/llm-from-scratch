from pathlib import Path

import numpy as np
import pytest

from llm.data import (
    create_document_split,
    encode_documents,
    iter_cleaned_documents,
    iter_documents,
    load_token_ids,
    normalize_document,
    save_token_ids,
    split_documents,
)


class FakeEncoding:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class FakeTokenizer:
    def __init__(self, mapping: dict[str, list[int]]) -> None:
        self.mapping = mapping

    def encode(self, text: str) -> FakeEncoding:
        return FakeEncoding(self.mapping[text])


def test_iter_documents_reads_one_document_per_file(tmp_path: Path) -> None:
    source_dir = tmp_path / "raw"
    source_dir.mkdir()

    (source_dir / "b.txt").write_text("Second document", encoding="utf-8")
    (source_dir / "a.txt").write_text("First document", encoding="utf-8")

    documents = list(iter_documents(source_dir))

    assert documents == ["First document", "Second document"]


def test_iter_documents_reads_one_document_per_line(tmp_path: Path) -> None:
    source_dir = tmp_path / "raw"
    source_dir.mkdir()

    (source_dir / "documents.txt").write_text(
        "First document\n\nSecond document\n   \nThird document\n",
        encoding="utf-8",
    )

    documents = list(iter_documents(source_dir, document_format="line"))

    assert documents == ["First document", "Second document", "Third document"]


def test_iter_documents_preserves_document_whitespace(tmp_path: Path) -> None:
    source_dir = tmp_path / "raw"
    source_dir.mkdir()

    (source_dir / "documents.txt").write_text(
        "  First document  \n",
        encoding="utf-8",
    )

    documents = list(iter_documents(source_dir, document_format="line"))

    assert documents == ["  First document  "]


def test_iter_documents_supports_file_patterns(tmp_path: Path) -> None:
    source_dir = tmp_path / "raw"
    nested_dir = source_dir / "nested"
    nested_dir.mkdir(parents=True)

    (source_dir / "first.txt").write_text("First", encoding="utf-8")
    (nested_dir / "second.txt").write_text("Second", encoding="utf-8")
    (source_dir / "ignored.md").write_text("Ignored", encoding="utf-8")

    documents = list(iter_documents(source_dir, file_pattern="**/*.txt"))

    assert documents == ["First", "Second"]


def test_iter_documents_skips_empty_files(tmp_path: Path) -> None:
    source_dir = tmp_path / "raw"
    source_dir.mkdir()

    (source_dir / "empty.txt").write_text("   \n", encoding="utf-8")
    (source_dir / "valid.txt").write_text("Document", encoding="utf-8")

    documents = list(iter_documents(source_dir))

    assert documents == ["Document"]


def test_iter_documents_rejects_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        list(iter_documents(tmp_path / "missing"))


def test_iter_documents_rejects_file_as_directory(tmp_path: Path) -> None:
    file_path = tmp_path / "file.txt"
    file_path.write_text("Document", encoding="utf-8")

    with pytest.raises(NotADirectoryError, match="not a directory"):
        list(iter_documents(file_path))


def test_iter_documents_rejects_invalid_format(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="document_format"):
        list(iter_documents(tmp_path, document_format="unknown"))


def test_iter_documents_rejects_empty_pattern(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="file_pattern"):
        list(iter_documents(tmp_path, file_pattern=""))


def test_normalize_document_collapses_whitespace() -> None:
    document = "  Hello   world  \n  This   is   a test  "

    assert normalize_document(document) == "Hello world\nThis is a test"


def test_normalize_document_normalizes_line_endings() -> None:
    document = "First paragraph\r\n\r\nSecond paragraph\rThird paragraph"

    assert normalize_document(document) == ("First paragraph\n\nSecond paragraph\nThird paragraph")


def test_normalize_document_collapses_multiple_blank_lines() -> None:
    document = "First paragraph\n\n\n\nSecond paragraph"

    assert normalize_document(document) == "First paragraph\n\nSecond paragraph"


def test_normalize_document_normalizes_unicode() -> None:
    decomposed = "cafe\u0301"

    assert normalize_document(decomposed) == "café"


def test_normalize_document_returns_empty_for_whitespace() -> None:
    assert normalize_document(" \t\n\r\n ") == ""


def test_normalize_document_rejects_non_string() -> None:
    with pytest.raises(TypeError, match="strings"):
        normalize_document(123)  # type: ignore[arg-type]


def test_iter_cleaned_documents_removes_duplicates() -> None:
    documents = [
        "First document",
        "  First   document  ",
        "Second document",
        "First document\n",
    ]

    result = list(iter_cleaned_documents(documents))

    assert result == ["First document", "Second document"]


def test_iter_cleaned_documents_preserves_first_occurrence_order() -> None:
    documents = ["Third", "First", "Second", "First", "Third"]

    result = list(iter_cleaned_documents(documents))

    assert result == ["Third", "First", "Second"]


def test_iter_cleaned_documents_skips_empty_documents() -> None:
    documents = ["", "   ", "\n\n", "Valid document"]

    result = list(iter_cleaned_documents(documents))

    assert result == ["Valid document"]


def test_iter_cleaned_documents_accepts_generators() -> None:
    def source():
        yield "First"
        yield "Second"
        yield "First"

    result = list(iter_cleaned_documents(source()))

    assert result == ["First", "Second"]


def test_create_document_split_has_exact_sizes(tmp_path: Path) -> None:
    documents = [f"document-{index}" for index in range(100)]

    split = create_document_split(
        documents,
        tmp_path / "split.sqlite3",
        validation_ratio=0.2,
        seed=42,
    )

    assert split.train_count == 80
    assert split.validation_count == 20
    assert len(list(split.iter_train())) == 80
    assert len(list(split.iter_validation())) == 20


def test_create_document_split_has_no_overlap(tmp_path: Path) -> None:
    documents = [f"document-{index}" for index in range(100)]

    split = create_document_split(
        documents,
        tmp_path / "split.sqlite3",
        validation_ratio=0.2,
    )

    train = list(split.iter_train())
    validation = list(split.iter_validation())

    assert set(train).isdisjoint(validation)
    assert set(train) | set(validation) == set(documents)


def test_create_document_split_is_deterministic(tmp_path: Path) -> None:
    documents = [f"document-{index}" for index in range(100)]

    first = create_document_split(
        documents,
        tmp_path / "first.sqlite3",
        validation_ratio=0.2,
        seed=42,
    )
    second = create_document_split(
        documents,
        tmp_path / "second.sqlite3",
        validation_ratio=0.2,
        seed=42,
    )

    assert list(first.iter_train()) == list(second.iter_train())
    assert list(first.iter_validation()) == list(second.iter_validation())


def test_create_document_split_changes_with_seed(tmp_path: Path) -> None:
    documents = [f"document-{index}" for index in range(100)]

    first = create_document_split(
        documents,
        tmp_path / "first.sqlite3",
        validation_ratio=0.2,
        seed=42,
    )
    second = create_document_split(
        documents,
        tmp_path / "second.sqlite3",
        validation_ratio=0.2,
        seed=123,
    )

    assert list(first.iter_validation()) != list(second.iter_validation())


def test_create_document_split_preserves_order_within_splits(tmp_path: Path) -> None:
    documents = [f"document-{index}" for index in range(100)]

    split = create_document_split(
        documents,
        tmp_path / "split.sqlite3",
        validation_ratio=0.2,
    )

    original_order = {document: index for index, document in enumerate(documents)}

    for subset in (list(split.iter_train()), list(split.iter_validation())):
        indices = [original_order[document] for document in subset]
        assert indices == sorted(indices)


def test_create_document_split_rejects_invalid_ratio(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        create_document_split(
            ["First", "Second"],
            tmp_path / "split.sqlite3",
            validation_ratio=1.0,
        )


def test_create_document_split_rejects_fewer_than_two_documents(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="At least two"):
        create_document_split(
            ["Only one"],
            tmp_path / "split.sqlite3",
        )


def test_create_document_split_rejects_non_string_documents(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError, match="strings"):
        create_document_split(
            ["Valid", 123],  # type: ignore[list-item]
            tmp_path / "split.sqlite3",
        )


def test_create_document_split_replaces_existing_database(tmp_path: Path) -> None:
    database_path = tmp_path / "split.sqlite3"

    first = create_document_split(
        ["First", "Second", "Third"],
        database_path,
        validation_ratio=0.33,
    )
    assert first.train_count + first.validation_count == 3

    second = create_document_split(
        ["New first", "New second"],
        database_path,
        validation_ratio=0.5,
    )

    assert second.train_count == 1
    assert second.validation_count == 1
    assert set(second.iter_train()) | set(second.iter_validation()) == {
        "New first",
        "New second",
    }


def test_create_document_split_rejects_invalid_split_name(tmp_path: Path) -> None:
    split = create_document_split(
        ["First", "Second"],
        tmp_path / "split.sqlite3",
    )

    with pytest.raises(ValueError, match="split"):
        list(split.iter_split("test"))


def test_split_documents_has_no_overlap() -> None:
    documents = [f"document-{i}" for i in range(100)]

    train, validation = split_documents(documents, validation_ratio=0.2, seed=42)

    assert len(train) == 80
    assert len(validation) == 20
    assert set(train).isdisjoint(validation)
    assert set(train) | set(validation) == set(documents)


def test_split_documents_is_deterministic() -> None:
    documents = [f"document-{i}" for i in range(20)]

    first = split_documents(documents, validation_ratio=0.2, seed=42)
    second = split_documents(documents, validation_ratio=0.2, seed=42)

    assert first == second


def test_split_documents_rejects_invalid_input() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        split_documents(["a", "b"], validation_ratio=1.0)

    with pytest.raises(ValueError, match="At least two"):
        split_documents(["only one document"])


def test_encode_documents_appends_eos() -> None:
    tokenizer = FakeTokenizer({"hello": [5, 6], "world": [7]})

    result = encode_documents(
        ["hello", "world"],
        tokenizer,
        eos_token_id=2,
        vocab_size=128,
    )

    assert result.tolist() == [5, 6, 2, 7, 2]
    assert result.dtype == np.uint16


def test_encode_documents_empty_input() -> None:
    tokenizer = FakeTokenizer({})

    result = encode_documents(
        [],
        tokenizer,
        eos_token_id=2,
        vocab_size=128,
    )

    assert result.size == 0
    assert result.dtype == np.uint16


def test_encode_documents_rejects_out_of_range_token() -> None:
    tokenizer = FakeTokenizer({"bad": [128]})

    with pytest.raises(ValueError, match="outside the vocabulary"):
        encode_documents(["bad"], tokenizer, eos_token_id=2, vocab_size=128)


def test_save_and_load_token_ids(tmp_path: Path) -> None:
    expected = np.array([1, 42, 255, 2], dtype=np.uint16)
    output_path = tmp_path / "nested" / "tokens.bin"

    saved_path = save_token_ids(expected, output_path)
    actual = load_token_ids(saved_path)

    assert saved_path == output_path
    assert actual.dtype == np.uint16
    np.testing.assert_array_equal(actual, expected)


def test_save_rejects_wrong_dtype(tmp_path: Path) -> None:
    tokens = np.array([1, 2, 3], dtype=np.int32)

    with pytest.raises(ValueError, match="uint16"):
        save_token_ids(tokens, tmp_path / "tokens.bin")
