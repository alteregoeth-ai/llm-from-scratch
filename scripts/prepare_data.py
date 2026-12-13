import argparse
from itertools import islice
from pathlib import Path
from typing import Any

import yaml

from llm.data import (
    create_document_split,
    iter_cleaned_documents,
    prepare_tokenized_data,
)
from llm.sources import iter_text_documents
from llm.sources.base import validate_source_type
from llm.tokenizer import train_bpe_tokenizer


def _validate_string(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")


def load_data_config(path: str | Path) -> dict[str, Any]:
    """Load and validate the data preparation configuration."""

    config_path = Path(path).resolve()

    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("The configuration file must contain a YAML mapping.")

    for section in ("data", "tokenizer", "output"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Missing or invalid configuration section: {section}")

    data = config["data"]
    tokenizer = config["tokenizer"]
    output = config["output"]
    source = data.get("source")

    if not isinstance(source, dict):
        raise ValueError("data.source must be a configuration mapping.")

    source_type = source.get("type")
    validate_source_type(source_type)

    _validate_string(source.get("path"), "data.source.path")

    if source_type == "local":
        file_format = source.get("format", "txt")

        if file_format not in ("txt", "json", "jsonl", "csv", "parquet"):
            raise ValueError("data.source.format must be one of: txt, json, jsonl, csv, parquet.")

        _validate_string(
            source.get("file_pattern", "**/*"),
            "data.source.file_pattern",
        )
        _validate_string(
            source.get("encoding", "utf-8"),
            "data.source.encoding",
        )

        if file_format == "txt":
            document_format = source.get("document_format", "file")

            if document_format not in ("file", "line"):
                raise ValueError("data.source.document_format must be either 'file' or 'line'.")

    elif source_type == "huggingface":
        split = source.get("split", "train")
        _validate_string(split, "data.source.split")

        streaming = source.get("streaming", True)

        if not isinstance(streaming, bool):
            raise ValueError("data.source.streaming must be a boolean.")

        for key in ("name", "revision"):
            value = source.get(key)

            if value is not None:
                _validate_string(value, f"data.source.{key}")

        token_env = source.get("token_env", "HF_TOKEN")

        if token_env is not None and not isinstance(token_env, str):
            raise ValueError("data.source.token_env must be a string or null.")

    fields = source.get("fields")

    if fields is not None:
        if (
            not isinstance(fields, list)
            or not fields
            or any(not isinstance(field, str) or not field.strip() for field in fields)
        ):
            raise ValueError("data.source.fields must be a non-empty list of non-empty strings.")

    template = source.get("template")

    if template is not None:
        _validate_string(template, "data.source.template")

    if fields is not None and template is not None:
        raise ValueError("Configure either data.source.fields or data.source.template, not both.")

    separator = source.get("separator", "\n")

    if not isinstance(separator, str):
        raise ValueError("data.source.separator must be a string.")

    _validate_string(data.get("split_database"), "data.split_database")

    validation_ratio = data.get("validation_ratio")

    if (
        isinstance(validation_ratio, bool)
        or not isinstance(validation_ratio, (int, float))
        or not 0 < validation_ratio < 1
    ):
        raise ValueError("data.validation_ratio must be between 0 and 1.")

    seed = data.get("seed")

    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("data.seed must be an integer.")

    max_documents = data.get("max_documents")

    if max_documents is not None and (
        not isinstance(max_documents, int) or isinstance(max_documents, bool) or max_documents <= 0
    ):
        raise ValueError("data.max_documents must be a positive integer or null.")

    if tokenizer.get("type") != "bpe":
        raise ValueError("Only the 'bpe' tokenizer type is currently supported.")

    vocab_size = tokenizer.get("vocab_size")

    if not isinstance(vocab_size, int) or isinstance(vocab_size, bool):
        raise ValueError("tokenizer.vocab_size must be an integer.")

    if not 257 <= vocab_size <= 65536:
        raise ValueError("tokenizer.vocab_size must be between 257 and 65536.")

    for key in ("output_path", "eos_token"):
        _validate_string(tokenizer.get(key), f"tokenizer.{key}")

    _validate_string(output.get("directory"), "output.directory")

    # Resolve relative paths from the project root.
    project_root = config_path.parent.parent

    if source_type == "local":
        source_path = Path(source["path"])

        if not source_path.is_absolute():
            source["path"] = str(project_root / source_path)

    for section, keys in {
        "data": ("split_database",),
        "tokenizer": ("output_path",),
        "output": ("directory",),
    }.items():
        for key in keys:
            configured_path = Path(config[section][key])

            if not configured_path.is_absolute():
                config[section][key] = str(project_root / configured_path)

    return config


def prepare_data(config: dict[str, Any]) -> dict[str, Any]:
    """Run the complete source, document, tokenizer, and token preparation pipeline."""

    data_config = config["data"]
    source_config = data_config["source"]
    tokenizer_config = config["tokenizer"]
    output_config = config["output"]

    source_path = source_config["path"]
    split_database = Path(data_config["split_database"])
    tokenizer_path = Path(tokenizer_config["output_path"])
    output_dir = Path(output_config["directory"])

    if source_config["type"] == "local" and not Path(source_path).exists():
        raise FileNotFoundError(f"Local dataset path not found: {source_path}")

    split_database.parent.mkdir(parents=True, exist_ok=True)
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Source type: {source_config['type']}")

    if source_config["type"] == "local":
        print(f"Source path: {source_path}")
        print(f"Source format: {source_config.get('format', 'txt')}")
    else:
        print(f"Hugging Face dataset: {source_path}")
        print(f"Dataset split: {source_config.get('split', 'train')}")
        print(f"Streaming: {source_config.get('streaming', True)}")

    print("Reading and cleaning documents...")

    documents = iter_text_documents(source_config)
    max_documents = data_config.get("max_documents")

    if max_documents is not None:
        print(f"Document limit: {max_documents:,}")
        documents = islice(documents, max_documents)

    cleaned_documents = iter_cleaned_documents(documents)

    print("Creating train/validation split...")

    document_split = create_document_split(
        documents=cleaned_documents,
        database_path=split_database,
        validation_ratio=data_config["validation_ratio"],
        seed=data_config["seed"],
    )

    print(f"Training documents: {document_split.train_count:,}")
    print(f"Validation documents: {document_split.validation_count:,}")

    print("Training BPE tokenizer on training documents...")

    tokenizer = train_bpe_tokenizer(
        document_split=document_split,
        output_path=tokenizer_path,
        vocab_size=tokenizer_config["vocab_size"],
        eos_token=tokenizer_config["eos_token"],
    )

    print(f"Tokenizer vocabulary size: {tokenizer.get_vocab_size():,}")
    print(f"Tokenizer saved to: {tokenizer_path}")

    print("Encoding train and validation documents...")

    metadata = prepare_tokenized_data(
        document_split=document_split,
        tokenizer=tokenizer,
        output_dir=output_dir,
        eos_token=tokenizer_config["eos_token"],
    )

    print("\nData preparation completed.")
    print(f"Training tokens: {metadata['data']['train']['tokens']:,}")
    print(f"Validation tokens: {metadata['data']['validation']['tokens']:,}")
    print(f"Total tokens: {metadata['data']['total_tokens']:,}")
    print(f"Output directory: {output_dir}")

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare text data and train a BPE tokenizer.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data.yaml",
        help="Path to the data preparation YAML configuration.",
    )
    args = parser.parse_args()

    config = load_data_config(args.config)
    prepare_data(config)


if __name__ == "__main__":
    main()
