import csv
import json
import sys
from types import ModuleType
from typing import Any

import pytest

from llm.sources import iter_source_records, iter_text_documents
from llm.sources.huggingface import iter_huggingface_records
from llm.sources.local import iter_local_records
from llm.sources.structured import extract_text


def test_local_txt_file_mode(tmp_path):
    (tmp_path / "first.txt").write_text("First document.", encoding="utf-8")
    (tmp_path / "second.txt").write_text("Second document.", encoding="utf-8")

    documents = list(
        iter_local_records(
            path=tmp_path,
            file_format="txt",
            file_pattern="*.txt",
            document_format="file",
        )
    )

    assert documents == ["First document.", "Second document."]


def test_local_txt_line_mode(tmp_path):
    (tmp_path / "documents.txt").write_text(
        "First line.\n\nSecond line.\n",
        encoding="utf-8",
    )

    documents = list(
        iter_local_records(
            path=tmp_path,
            file_format="txt",
            file_pattern="*.txt",
            document_format="line",
        )
    )

    assert documents == ["First line.", "Second line."]


def test_local_txt_recursive_file_search(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()

    (tmp_path / "first.txt").write_text("First.", encoding="utf-8")
    (nested / "second.txt").write_text("Second.", encoding="utf-8")

    documents = list(
        iter_local_records(
            path=tmp_path,
            file_format="txt",
            file_pattern="**/*.txt",
        )
    )

    assert documents == ["First.", "Second."]


def test_local_json_array(tmp_path):
    path = tmp_path / "documents.json"
    path.write_text(
        json.dumps(
            [
                {"text": "First document."},
                {"text": "Second document."},
            ]
        ),
        encoding="utf-8",
    )

    records = list(iter_local_records(path, file_format="json"))

    assert records == [
        {"text": "First document."},
        {"text": "Second document."},
    ]


def test_local_json_object(tmp_path):
    path = tmp_path / "document.json"
    path.write_text(
        json.dumps({"text": "A single document."}),
        encoding="utf-8",
    )

    records = list(iter_local_records(path, file_format="json"))

    assert records == [{"text": "A single document."}]


def test_local_jsonl(tmp_path):
    path = tmp_path / "documents.jsonl"
    path.write_text(
        '{"text": "First document."}\n{"text": "Second document."}\n',
        encoding="utf-8",
    )

    records = list(iter_local_records(path, file_format="jsonl"))

    assert records == [
        {"text": "First document."},
        {"text": "Second document."},
    ]


def test_local_jsonl_skips_empty_lines(tmp_path):
    path = tmp_path / "documents.jsonl"
    path.write_text(
        '{"text": "First."}\n\n{"text": "Second."}\n',
        encoding="utf-8",
    )

    records = list(iter_local_records(path, file_format="jsonl"))

    assert len(records) == 2


def test_local_jsonl_reports_invalid_json(tmp_path):
    path = tmp_path / "documents.jsonl"
    path.write_text('{"text": "Valid."}\ninvalid\n', encoding="utf-8")

    with pytest.raises(ValueError, match="line 2"):
        list(iter_local_records(path, file_format="jsonl"))


def test_local_csv(tmp_path):
    path = tmp_path / "documents.csv"

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["question", "answer"])
        writer.writeheader()
        writer.writerow({"question": "2 + 2?", "answer": "4"})
        writer.writerow({"question": "3 + 3?", "answer": "6"})

    records = list(iter_local_records(path, file_format="csv"))

    assert records == [
        {"question": "2 + 2?", "answer": "4"},
        {"question": "3 + 3?", "answer": "6"},
    ]


def test_extract_text_from_plain_string():
    assert extract_text("A plain text document.") == "A plain text document."


def test_extract_text_from_single_field():
    record = {"text": "Document content."}

    assert extract_text(record, fields=["text"]) == "Document content."


def test_extract_text_from_multiple_fields():
    record = {
        "question": "What is 2 + 2?",
        "answer": "4",
    }

    result = extract_text(
        record,
        fields=["question", "answer"],
        separator="\n",
    )

    assert result == "What is 2 + 2?\n4"


def test_extract_text_with_template():
    record = {
        "question": "What is 2 + 2?",
        "answer": "4",
    }

    result = extract_text(
        record,
        template="Question: {question}\nAnswer: {answer}",
    )

    assert result == "Question: What is 2 + 2?\nAnswer: 4"


def test_extract_text_with_nested_fields():
    record = {
        "metadata": {
            "title": "Example",
        }
    }

    assert extract_text(record, fields=["metadata.title"]) == "Example"


def test_extract_text_skips_empty_values():
    record = {
        "first": "First",
        "second": None,
        "third": "",
    }

    assert extract_text(record, fields=["first", "second", "third"]) == "First"


def test_extract_text_converts_scalar_values():
    record = {
        "number": 42,
        "enabled": True,
    }

    assert extract_text(record, fields=["number", "enabled"]) == "42\nTrue"


def test_extract_text_rejects_missing_field():
    with pytest.raises(KeyError, match="missing"):
        extract_text({"text": "Example"}, fields=["missing"])


def test_extract_text_rejects_missing_template_field():
    with pytest.raises(KeyError, match="missing"):
        extract_text(
            {"question": "Example"},
            template="{question}\n{answer}",
        )


def test_extract_text_requires_fields_for_mapping():
    with pytest.raises(ValueError, match="fields"):
        extract_text({"text": "Example"})


def test_extract_text_rejects_non_scalar_field():
    with pytest.raises(TypeError, match="scalar"):
        extract_text({"items": ["one", "two"]}, fields=["items"])


def test_extract_text_rejects_non_mapping_record():
    with pytest.raises(TypeError, match="records"):
        extract_text(123)


def test_extract_text_rejects_fields_for_plain_text():
    with pytest.raises(ValueError, match="plain text"):
        extract_text("Example", fields=["text"])


def test_iter_source_records_local(tmp_path):
    (tmp_path / "document.txt").write_text("Example document.", encoding="utf-8")

    records = list(
        iter_source_records(
            {
                "type": "local",
                "path": str(tmp_path),
                "format": "txt",
                "file_pattern": "*.txt",
            }
        )
    )

    assert records == ["Example document."]


def test_iter_text_documents_local_jsonl(tmp_path):
    path = tmp_path / "documents.jsonl"
    path.write_text(
        '{"question": "2 + 2?", "answer": "4"}\n',
        encoding="utf-8",
    )

    documents = list(
        iter_text_documents(
            {
                "type": "local",
                "path": str(path),
                "format": "jsonl",
                "fields": ["question", "answer"],
                "separator": "\n",
            }
        )
    )

    assert documents == ["2 + 2?\n4"]


def test_iter_text_documents_skips_empty_text(tmp_path):
    path = tmp_path / "documents.jsonl"
    path.write_text(
        '{"text": ""}\n{"text": "Useful document."}\n',
        encoding="utf-8",
    )

    documents = list(
        iter_text_documents(
            {
                "type": "local",
                "path": str(path),
                "format": "jsonl",
                "fields": ["text"],
            }
        )
    )

    assert documents == ["Useful document."]


def test_iter_source_records_rejects_unknown_type():
    with pytest.raises(ValueError, match="Unsupported data source type"):
        list(iter_source_records({"type": "unknown"}))


def test_local_source_rejects_missing_path(tmp_path):
    missing_path = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        list(iter_local_records(missing_path))


def test_local_source_rejects_unsupported_format(tmp_path):
    with pytest.raises(ValueError, match="Unsupported local file format"):
        list(iter_local_records(tmp_path, file_format="xml"))


def test_huggingface_source_passes_configuration(monkeypatch):
    records = [
        {"text": "First document."},
        {"text": "Second document."},
    ]
    captured: dict[str, Any] = {}

    def fake_load_dataset(**kwargs):
        captured.update(kwargs)
        return iter(records)

    fake_datasets = ModuleType("datasets")
    fake_datasets.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setenv("HF_TOKEN", "test-token")

    result = list(
        iter_huggingface_records(
            {
                "path": "example/dataset",
                "name": "default",
                "split": "train",
                "streaming": True,
                "revision": "main",
            }
        )
    )

    assert result == records
    assert captured == {
        "path": "example/dataset",
        "name": "default",
        "split": "train",
        "streaming": True,
        "revision": "main",
        "token": "test-token",
    }


def test_huggingface_source_without_token(monkeypatch):
    captured: dict[str, Any] = {}

    def fake_load_dataset(**kwargs):
        captured.update(kwargs)
        return iter([{"text": "Example."}])

    fake_datasets = ModuleType("datasets")
    fake_datasets.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    result = list(
        iter_huggingface_records(
            {
                "path": "example/dataset",
                "split": "train",
            }
        )
    )

    assert result == [{"text": "Example."}]
    assert "token" not in captured


def test_huggingface_source_rejects_missing_path():
    with pytest.raises(ValueError, match="non-empty 'path'"):
        list(iter_huggingface_records({"split": "train"}))


def test_huggingface_source_rejects_invalid_streaming():
    with pytest.raises(TypeError, match="streaming"):
        list(
            iter_huggingface_records(
                {
                    "path": "example/dataset",
                    "streaming": "yes",
                }
            )
        )


def test_local_parquet(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "documents.parquet"

    table = pa.table(
        {
            "text": ["First document.", "Second document."],
            "label": [1, 2],
        }
    )
    pq.write_table(table, path)

    records = list(iter_local_records(path, file_format="parquet"))

    assert records == [
        {"text": "First document.", "label": 1},
        {"text": "Second document.", "label": 2},
    ]


def test_local_parquet_recursive_file_search(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    nested = tmp_path / "nested"
    nested.mkdir()

    pq.write_table(
        pa.table({"text": ["First."]}),
        tmp_path / "first.parquet",
    )
    pq.write_table(
        pa.table({"text": ["Second."]}),
        nested / "second.parquet",
    )

    records = list(
        iter_local_records(
            path=tmp_path,
            file_format="parquet",
            file_pattern="**/*.parquet",
        )
    )

    assert records == [{"text": "First."}, {"text": "Second."}]


def test_iter_text_documents_local_parquet(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "documents.parquet"

    pq.write_table(
        pa.table(
            {
                "question": ["2 + 2?", "3 + 3?"],
                "answer": ["4", "6"],
            }
        ),
        path,
    )

    documents = list(
        iter_text_documents(
            {
                "type": "local",
                "path": str(path),
                "format": "parquet",
                "fields": ["question", "answer"],
                "separator": "\n",
            }
        )
    )

    assert documents == ["2 + 2?\n4", "3 + 3?\n6"]
