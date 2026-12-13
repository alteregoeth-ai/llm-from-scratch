import json
from pathlib import Path

import pytest
import yaml

from scripts.prepare_data import load_data_config, prepare_data


def make_config() -> dict:
    return {
        "data": {
            "source": {
                "type": "local",
                "path": "datasets/raw",
                "format": "txt",
                "file_pattern": "*.txt",
                "document_format": "file",
                "encoding": "utf-8",
            },
            "split_database": "artifacts/split.sqlite3",
            "validation_ratio": 0.25,
            "seed": 42,
            "max_documents": None,
        },
        "tokenizer": {
            "type": "bpe",
            "output_path": "artifacts/tokenizer.json",
            "vocab_size": 257,
            "eos_token": "<|endoftext|>",
        },
        "output": {
            "directory": "artifacts",
        },
    }


def write_config(config_path: Path, config: dict) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )


def create_text_documents(source_dir: Path, count: int = 8) -> None:
    source_dir.mkdir(parents=True, exist_ok=True)

    for index in range(count):
        document = (
            f"The quick brown fox jumps over the lazy dog. "
            f"Document number {index}. "
            f"Numbers: 12345. "
            f"Training data example {index}.\n"
        )
        (source_dir / f"document_{index}.txt").write_text(
            document * 3,
            encoding="utf-8",
        )


def test_load_data_config_resolves_relative_paths(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    write_config(config_path, make_config())

    loaded = load_data_config(config_path)

    assert loaded["data"]["source"]["path"] == str(tmp_path / "datasets" / "raw")
    assert loaded["data"]["split_database"] == str(tmp_path / "artifacts" / "split.sqlite3")
    assert loaded["tokenizer"]["output_path"] == str(tmp_path / "artifacts" / "tokenizer.json")
    assert loaded["output"]["directory"] == str(tmp_path / "artifacts")


def test_load_data_config_preserves_absolute_local_path(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()
    absolute_source = tmp_path / "external_dataset"
    config["data"]["source"]["path"] = str(absolute_source)

    write_config(config_path, config)

    loaded = load_data_config(config_path)

    assert loaded["data"]["source"]["path"] == str(absolute_source)


def test_load_data_config_does_not_resolve_huggingface_dataset_path(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()
    config["data"]["source"] = {
        "type": "huggingface",
        "path": "HuggingFaceFW/fineweb",
        "split": "train",
        "streaming": True,
        "fields": ["text"],
    }

    write_config(config_path, config)

    loaded = load_data_config(config_path)

    assert loaded["data"]["source"]["path"] == "HuggingFaceFW/fineweb"


def test_load_data_config_rejects_unknown_source_type(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()
    config["data"]["source"]["type"] = "unknown"
    write_config(config_path, config)

    with pytest.raises(ValueError, match="Unsupported data source type"):
        load_data_config(config_path)


def test_load_data_config_rejects_missing_source_path(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()
    config["data"]["source"]["path"] = ""
    write_config(config_path, config)

    with pytest.raises(ValueError, match="data.source.path"):
        load_data_config(config_path)


def test_load_data_config_accepts_parquet_format(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()
    config["data"]["source"]["format"] = "parquet"
    write_config(config_path, config)

    loaded = load_data_config(config_path)

    assert loaded["data"]["source"]["format"] == "parquet"


def test_load_data_config_rejects_invalid_file_format(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()
    config["data"]["source"]["format"] = "xml"
    write_config(config_path, config)

    with pytest.raises(ValueError, match="data.source.format"):
        load_data_config(config_path)


def test_load_data_config_rejects_invalid_document_format(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()
    config["data"]["source"]["document_format"] = "paragraph"
    write_config(config_path, config)

    with pytest.raises(ValueError, match="document_format"):
        load_data_config(config_path)


def test_load_data_config_rejects_invalid_validation_ratio(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()
    config["data"]["validation_ratio"] = 1.0
    write_config(config_path, config)

    with pytest.raises(ValueError, match="validation_ratio"):
        load_data_config(config_path)


def test_load_data_config_rejects_invalid_seed(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()
    config["data"]["seed"] = "42"
    write_config(config_path, config)

    with pytest.raises(ValueError, match="data.seed"):
        load_data_config(config_path)


def test_load_data_config_rejects_invalid_max_documents(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()
    config["data"]["max_documents"] = 0
    write_config(config_path, config)

    with pytest.raises(ValueError, match="max_documents"):
        load_data_config(config_path)


def test_load_data_config_rejects_invalid_huggingface_streaming(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()
    config["data"]["source"] = {
        "type": "huggingface",
        "path": "some-dataset",
        "streaming": "yes",
    }
    write_config(config_path, config)

    with pytest.raises(ValueError, match="streaming"):
        load_data_config(config_path)


def test_load_data_config_rejects_invalid_fields(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()
    config["data"]["source"]["fields"] = "text"
    write_config(config_path, config)

    with pytest.raises(ValueError, match="fields"):
        load_data_config(config_path)


def test_load_data_config_rejects_fields_and_template_together(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()
    config["data"]["source"]["fields"] = ["text"]
    config["data"]["source"]["template"] = "{text}"
    write_config(config_path, config)

    with pytest.raises(ValueError, match="either"):
        load_data_config(config_path)


def test_load_data_config_rejects_unsupported_tokenizer(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()
    config["tokenizer"]["type"] = "wordpiece"
    write_config(config_path, config)

    with pytest.raises(ValueError, match="bpe"):
        load_data_config(config_path)


def test_load_data_config_rejects_invalid_vocab_size(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()
    config["tokenizer"]["vocab_size"] = 256
    write_config(config_path, config)

    with pytest.raises(ValueError, match="vocab_size"):
        load_data_config(config_path)


def test_load_data_config_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        load_data_config(tmp_path / "missing.yaml")


def test_prepare_data_rejects_missing_local_source(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    write_config(config_path, make_config())

    loaded = load_data_config(config_path)

    with pytest.raises(FileNotFoundError, match="Local dataset path not found"):
        prepare_data(loaded)


def test_prepare_data_runs_complete_pipeline(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()

    source_dir = tmp_path / "datasets" / "raw"
    create_text_documents(source_dir)

    write_config(config_path, config)
    loaded = load_data_config(config_path)

    metadata = prepare_data(loaded)

    output_dir = tmp_path / "artifacts"

    assert (output_dir / "split.sqlite3").is_file()
    assert (output_dir / "tokenizer.json").is_file()
    assert (output_dir / "train_tokens.bin").is_file()
    assert (output_dir / "val_tokens.bin").is_file()
    assert (output_dir / "metadata.json").is_file()

    assert metadata["data"]["train"]["documents"] == 6
    assert metadata["data"]["validation"]["documents"] == 2
    assert metadata["data"]["total_documents"] == 8

    saved_metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
    assert saved_metadata == metadata


def test_prepare_data_respects_max_documents(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "data.yaml"
    config = make_config()
    config["data"]["max_documents"] = 4

    source_dir = tmp_path / "datasets" / "raw"
    create_text_documents(source_dir)

    write_config(config_path, config)
    loaded = load_data_config(config_path)

    metadata = prepare_data(loaded)

    assert metadata["data"]["total_documents"] == 4
    assert metadata["data"]["train"]["documents"] == 3
    assert metadata["data"]["validation"]["documents"] == 1
