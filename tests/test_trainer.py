import errno
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import llm.trainer as trainer_module
from llm.dataset import TokenDataset
from llm.model import GPTLanguageModel
from llm.trainer import (
    _atomic_link,
    _cleanup_stale_temporary_files,
    _prune_checkpoints,
    evaluate_loss,
    get_learning_rate,
    load_checkpoint,
    save_checkpoint,
    train,
)


@pytest.fixture
def tiny_config(tmp_path):
    return {
        "model": {
            "vocab_size": 32,
            "d_model": 16,
            "n_heads": 4,
            "n_layers": 1,
            "max_seq_len": 8,
            "dropout": 0.0,
            "bias": False,
        },
        "training": {
            "batch_size": 2,
            "gradient_accumulation_steps": 1,
            "max_steps": 2,
            "learning_rate": 0.001,
            "weight_decay": 0.01,
            "warmup_steps": 1,
            "max_grad_norm": 1.0,
            "seed": 42,
        },
        "checkpoint": {
            "output_dir": str(tmp_path / "checkpoints"),
            "save_every": 1,
            "keep_last": 2,
        },
    }


@pytest.fixture
def tiny_datasets(tmp_path):
    rng = np.random.default_rng(42)
    train_tokens = rng.integers(0, 32, size=128, dtype=np.uint16)
    val_tokens = rng.integers(0, 32, size=64, dtype=np.uint16)

    train_path = tmp_path / "train.bin"
    val_path = tmp_path / "val.bin"
    train_tokens.tofile(train_path)
    val_tokens.tofile(val_path)

    return (
        TokenDataset(train_path, max_seq_len=8),
        TokenDataset(val_path, max_seq_len=8),
    )


def tmp_path_from_config(config):
    return Path(config["checkpoint"]["output_dir"])


def test_learning_rate_warmup_and_decay():
    assert get_learning_rate(0, 10, 2, 1.0) == pytest.approx(0.5)
    assert get_learning_rate(1, 10, 2, 1.0) == pytest.approx(1.0)
    assert get_learning_rate(10, 10, 2, 1.0) == pytest.approx(0.0)


def test_evaluate_loss_returns_finite_value(tiny_config, tiny_datasets):
    _, val_dataset = tiny_datasets
    model = GPTLanguageModel(tiny_config)

    loss = evaluate_loss(
        model,
        val_dataset,
        batch_size=2,
        device="cpu",
        num_batches=2,
    )

    assert np.isfinite(loss)
    assert loss > 0
    assert model.training


def test_save_and_load_checkpoint(tiny_config, tmp_path):
    model = GPTLanguageModel(tiny_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    path = tmp_path / "manual.pt"

    save_checkpoint(
        path=path,
        model=model,
        optimizer=optimizer,
        step=7,
        best_val_loss=2.5,
        config=tiny_config,
    )

    restored_model = GPTLanguageModel(tiny_config)
    restored_optimizer = torch.optim.AdamW(
        restored_model.parameters(),
        lr=0.001,
    )

    metadata = load_checkpoint(
        path=path,
        model=restored_model,
        optimizer=restored_optimizer,
        device="cpu",
    )

    assert metadata["step"] == 7
    assert metadata["best_val_loss"] == pytest.approx(2.5)
    assert metadata["train_rng_state"] is None

    for original, restored in zip(
        model.parameters(),
        restored_model.parameters(),
        strict=True,
    ):
        assert torch.equal(original, restored)


def test_save_checkpoint_preserves_previous_file_if_write_fails(
    tiny_config,
    tmp_path,
    monkeypatch,
):
    model = GPTLanguageModel(tiny_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    path = tmp_path / "protected.pt"

    save_checkpoint(path, model, optimizer, 1, 2.5, tiny_config)
    original_contents = path.read_bytes()

    def fail_save(*args, **kwargs):
        raise OSError("simulated disk write failure")

    monkeypatch.setattr(torch, "save", fail_save)

    with pytest.raises(OSError, match="simulated disk write failure"):
        save_checkpoint(path, model, optimizer, 2, 2.0, tiny_config)

    assert path.read_bytes() == original_contents
    assert list(tmp_path.glob(".protected.pt.*.tmp")) == []


def test_save_checkpoint_handles_disk_full(
    tiny_config,
    tmp_path,
    monkeypatch,
):
    model = GPTLanguageModel(tiny_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    path = tmp_path / "latest.pt"
    best_path = tmp_path / "best.pt"

    save_checkpoint(path, model, optimizer, 1, 2.5, tiny_config)
    original_contents = path.read_bytes()

    trainer_module._atomic_link(path, best_path)

    def fail_save(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(torch, "save", fail_save)

    with pytest.raises(RuntimeError, match="Not enough disk space"):
        save_checkpoint(path, model, optimizer, 2, 2.0, tiny_config)

    assert path.read_bytes() == original_contents
    assert best_path.read_bytes() == original_contents
    assert path.samefile(best_path)
    assert list(tmp_path.glob(".latest.pt.*.tmp")) == []


def test_atomic_link_shares_data_and_preserves_old_checkpoint_after_source_replacement(
    tmp_path,
):
    source = tmp_path / "latest.pt"
    destination = tmp_path / "best.pt"

    source.write_bytes(b"old checkpoint")

    _atomic_link(source, destination)

    assert source.samefile(destination)
    assert destination.read_bytes() == b"old checkpoint"

    temporary_path = tmp_path / "new_latest.tmp"
    temporary_path.write_bytes(b"new checkpoint")
    temporary_path.replace(source)

    assert source.read_bytes() == b"new checkpoint"
    assert destination.read_bytes() == b"old checkpoint"
    assert not source.samefile(destination)


def test_atomic_link_falls_back_to_copy_when_hard_links_fail(
    tmp_path,
    monkeypatch,
):
    source = tmp_path / "latest.pt"
    destination = tmp_path / "best.pt"
    source.write_bytes(b"checkpoint data")

    def fail_link(*args, **kwargs):
        raise OSError("hard links are not supported")

    monkeypatch.setattr(trainer_module.os, "link", fail_link)

    _atomic_link(source, destination)

    assert destination.read_bytes() == b"checkpoint data"
    assert not source.samefile(destination)
    assert list(tmp_path.glob(".best.pt.*.tmp")) == []


def test_cleanup_stale_temporary_files_removes_only_checkpoint_temps(tmp_path):
    stale_files = (
        ".latest.pt.old.tmp",
        ".best.pt.old.tmp",
        ".step_000100.pt.old.tmp",
    )

    for filename in stale_files:
        (tmp_path / filename).touch()

    unrelated_file = tmp_path / "other.tmp"
    unrelated_file.touch()

    _cleanup_stale_temporary_files(tmp_path)

    for filename in stale_files:
        assert not (tmp_path / filename).exists()

    assert unrelated_file.is_file()


def test_prune_checkpoints_keeps_newest_and_preserves_named_checkpoints(tmp_path):
    (tmp_path / "latest.pt").touch()
    (tmp_path / "best.pt").touch()

    for step in (100, 200, 300):
        (tmp_path / f"step_{step:06d}.pt").touch()

    _prune_checkpoints(tmp_path, keep_last=2)

    assert (tmp_path / "latest.pt").is_file()
    assert (tmp_path / "best.pt").is_file()
    assert not (tmp_path / "step_000100.pt").exists()
    assert (tmp_path / "step_000200.pt").is_file()
    assert (tmp_path / "step_000300.pt").is_file()


def test_prune_checkpoints_zero_removes_all_archives_but_not_latest_or_best(
    tmp_path,
):
    (tmp_path / "latest.pt").touch()
    (tmp_path / "best.pt").touch()
    (tmp_path / "step_000100.pt").touch()
    (tmp_path / "step_000200.pt").touch()

    _prune_checkpoints(tmp_path, keep_last=0)

    assert (tmp_path / "latest.pt").is_file()
    assert (tmp_path / "best.pt").is_file()
    assert list(tmp_path.glob("step_*.pt")) == []


def test_prune_checkpoints_rejects_negative_keep_last(tmp_path):
    with pytest.raises(
        ValueError,
        match="keep_last must be greater than or equal to zero",
    ):
        _prune_checkpoints(tmp_path, keep_last=-1)


def test_train_creates_checkpoints_and_metrics(tiny_config, tiny_datasets):
    train_dataset, val_dataset = tiny_datasets
    model = GPTLanguageModel(tiny_config)

    history = train(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=tiny_config,
        device="cpu",
        eval_batches=2,
        log_every=1,
    )

    checkpoint_dir = tmp_path_from_config(tiny_config)

    assert len(history) == 2
    assert all(np.isfinite(item["train_loss"]) for item in history)
    assert all(np.isfinite(item["val_loss"]) for item in history)
    assert (checkpoint_dir / "latest.pt").is_file()
    assert (checkpoint_dir / "best.pt").is_file()
    assert (checkpoint_dir / "step_000002.pt").is_file()
    assert (checkpoint_dir / "latest.pt").samefile(checkpoint_dir / "step_000002.pt")

    checkpoint = torch.load(
        checkpoint_dir / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert checkpoint["step"] == 2
    assert checkpoint["train_rng_state"] is not None

    metrics = [
        json.loads(line)
        for line in (checkpoint_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert [record["step"] for record in metrics] == [1, 2]


def test_train_cleans_stale_temporary_files_on_startup(
    tiny_config,
    tiny_datasets,
):
    train_dataset, val_dataset = tiny_datasets
    checkpoint_dir = tmp_path_from_config(tiny_config)
    checkpoint_dir.mkdir(parents=True)

    stale_file = checkpoint_dir / ".latest.pt.interrupted.tmp"
    stale_file.touch()

    model = GPTLanguageModel(tiny_config)

    train(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=tiny_config,
        device="cpu",
        eval_batches=1,
    )

    assert not stale_file.exists()


def test_train_stops_after_max_seconds_and_saves_checkpoint(
    tiny_config,
    tiny_datasets,
    monkeypatch,
):
    train_dataset, val_dataset = tiny_datasets
    tiny_config["training"]["max_steps"] = 2
    tiny_config["training"]["max_seconds"] = 1
    tiny_config["checkpoint"]["save_every"] = 2

    model = GPTLanguageModel(tiny_config)

    monotonic_values = iter((0.0, 2.0, 2.1))
    monkeypatch.setattr(
        trainer_module.time,
        "monotonic",
        lambda: next(monotonic_values),
    )

    history = train(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=tiny_config,
        device="cpu",
        eval_batches=1,
        log_every=1,
    )

    checkpoint_dir = tmp_path_from_config(tiny_config)

    assert len(history) == 1
    assert history[0]["step"] == 1
    assert (checkpoint_dir / "latest.pt").is_file()

    checkpoint = torch.load(
        checkpoint_dir / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert checkpoint["step"] == 1


@pytest.mark.parametrize("invalid_value", [0, -1, float("inf"), float("nan"), True])
def test_train_rejects_invalid_max_seconds(
    tiny_config,
    tiny_datasets,
    invalid_value,
):
    train_dataset, val_dataset = tiny_datasets
    tiny_config["training"]["max_seconds"] = invalid_value
    model = GPTLanguageModel(tiny_config)

    with pytest.raises(ValueError, match="training.max_seconds"):
        train(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            config=tiny_config,
            device="cpu",
        )


def test_train_with_keep_last_zero_does_not_create_archives(
    tiny_config,
    tiny_datasets,
):
    train_dataset, val_dataset = tiny_datasets
    tiny_config["checkpoint"]["keep_last"] = 0
    model = GPTLanguageModel(tiny_config)

    train(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=tiny_config,
        device="cpu",
        eval_batches=1,
        log_every=1,
    )

    checkpoint_dir = tmp_path_from_config(tiny_config)

    assert (checkpoint_dir / "latest.pt").is_file()
    assert (checkpoint_dir / "best.pt").is_file()
    assert list(checkpoint_dir.glob("step_*.pt")) == []


def test_best_checkpoint_is_updated_only_when_validation_improves(
    tiny_config,
    tiny_datasets,
    monkeypatch,
):
    train_dataset, val_dataset = tiny_datasets
    model = GPTLanguageModel(tiny_config)
    validation_losses = iter((1.0, 2.0))

    monkeypatch.setattr(
        trainer_module,
        "evaluate_loss",
        lambda *args, **kwargs: next(validation_losses),
    )

    train(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=tiny_config,
        device="cpu",
        eval_batches=1,
        log_every=1,
    )

    checkpoint_dir = tmp_path_from_config(tiny_config)
    best_checkpoint = torch.load(
        checkpoint_dir / "best.pt",
        map_location="cpu",
        weights_only=False,
    )
    latest_checkpoint = torch.load(
        checkpoint_dir / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )

    assert best_checkpoint["step"] == 1
    assert best_checkpoint["best_val_loss"] == pytest.approx(1.0)
    assert latest_checkpoint["step"] == 2
    assert latest_checkpoint["best_val_loss"] == pytest.approx(1.0)


def test_train_resumes_from_checkpoint_and_appends_metrics(
    tiny_config,
    tiny_datasets,
):
    train_dataset, val_dataset = tiny_datasets
    model = GPTLanguageModel(tiny_config)

    first_history = train(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=tiny_config,
        device="cpu",
        eval_batches=2,
        log_every=1,
    )

    checkpoint_path = tmp_path_from_config(tiny_config) / "latest.pt"
    assert first_history[-1]["step"] == 2

    tiny_config["training"]["max_steps"] = 3

    resumed_history = train(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=tiny_config,
        device="cpu",
        eval_batches=2,
        log_every=1,
        resume_from=checkpoint_path,
    )

    assert len(resumed_history) == 1
    assert resumed_history[0]["step"] == 3
    assert np.isfinite(resumed_history[0]["train_loss"])
    assert np.isfinite(resumed_history[0]["val_loss"])

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    assert checkpoint["step"] == 3
    assert checkpoint["train_rng_state"] is not None

    metrics_path = checkpoint_path.parent / "metrics.jsonl"
    metrics = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]

    assert [record["step"] for record in metrics] == [1, 2, 3]


def test_train_rejects_checkpoint_without_train_rng_state(
    tiny_config,
    tiny_datasets,
    tmp_path,
):
    train_dataset, val_dataset = tiny_datasets
    model = GPTLanguageModel(tiny_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    checkpoint_path = tmp_path / "old_checkpoint.pt"

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        step=1,
        best_val_loss=2.5,
        config=tiny_config,
    )

    with pytest.raises(ValueError, match="does not contain train_rng_state"):
        train(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            config=tiny_config,
            device="cpu",
            eval_batches=2,
            resume_from=checkpoint_path,
        )
