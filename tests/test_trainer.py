import numpy as np
import pytest
import torch

import llm.trainer as trainer_module
from llm.dataset import TokenDataset
from llm.model import GPTLanguageModel
from llm.trainer import (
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
    from pathlib import Path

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


def test_prune_checkpoints_keeps_newest_and_preserves_named_checkpoints(tmp_path):
    output_dir = tmp_path
    (output_dir / "latest.pt").touch()
    (output_dir / "best.pt").touch()

    for step in (100, 200, 300):
        (output_dir / f"step_{step:06d}.pt").touch()

    _prune_checkpoints(output_dir, keep_last=2)

    assert (output_dir / "latest.pt").is_file()
    assert (output_dir / "best.pt").is_file()
    assert not (output_dir / "step_000100.pt").exists()
    assert (output_dir / "step_000200.pt").is_file()
    assert (output_dir / "step_000300.pt").is_file()


def test_prune_checkpoints_zero_removes_all_archives_but_not_latest_or_best(tmp_path):
    (tmp_path / "latest.pt").touch()
    (tmp_path / "best.pt").touch()
    (tmp_path / "step_000100.pt").touch()
    (tmp_path / "step_000200.pt").touch()

    _prune_checkpoints(tmp_path, keep_last=0)

    assert (tmp_path / "latest.pt").is_file()
    assert (tmp_path / "best.pt").is_file()
    assert list(tmp_path.glob("step_*.pt")) == []


def test_prune_checkpoints_rejects_negative_keep_last(tmp_path):
    with pytest.raises(ValueError, match="keep_last must be greater than or equal to zero"):
        _prune_checkpoints(tmp_path, keep_last=-1)


def test_train_creates_checkpoints(tiny_config, tiny_datasets):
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

    checkpoint = torch.load(
        checkpoint_dir / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert checkpoint["step"] == 2
    assert checkpoint["train_rng_state"] is not None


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


def test_train_resumes_from_checkpoint(tiny_config, tiny_datasets):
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
