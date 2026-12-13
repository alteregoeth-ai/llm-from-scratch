from pathlib import Path
from typing import Protocol

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


class DocumentSplitProtocol(Protocol):
    """Minimal interface required from a document split."""

    train_count: int

    def iter_train(self): ...


def train_bpe_tokenizer(
    document_split: DocumentSplitProtocol,
    output_path: str | Path,
    vocab_size: int = 16000,
    eos_token: str = "<|endoftext|>",
) -> Tokenizer:
    """Train a ByteLevel BPE tokenizer using only training documents."""

    minimum_vocab_size = len(pre_tokenizers.ByteLevel.alphabet()) + 1

    if vocab_size < minimum_vocab_size:
        raise ValueError(
            f"vocab_size must be at least {minimum_vocab_size} "
            "to contain the ByteLevel alphabet and EOS token."
        )

    if not eos_token:
        raise ValueError("eos_token must not be empty.")

    if document_split.train_count < 1:
        raise ValueError("The training split must contain at least one document.")

    if not str(output_path).strip():
        raise ValueError("output_path must not be empty.")

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[eos_token],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    tokenizer.train_from_iterator(
        document_split.iter_train(),
        trainer=trainer,
        length=document_split.train_count,
    )

    actual_vocab_size = tokenizer.get_vocab_size()

    if actual_vocab_size != vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary size is {actual_vocab_size}, "
            f"but {vocab_size} was requested. "
            "The training corpus may be too small or repetitive. "
            "Use a larger corpus or reduce vocab_size."
        )

    eos_token_id = tokenizer.token_to_id(eos_token)

    if eos_token_id is None:
        raise RuntimeError("EOS token was not added to the tokenizer vocabulary.")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path))

    return tokenizer
