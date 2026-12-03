import urllib.request
import zipfile
from pathlib import Path

import torch
from torch.utils.data import Dataset

from ngd_tools.provenance import sha256_file


WIKITEXT2_URLS = {
    "train": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt",
    "validation": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt",
    "test": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt",
}
WIKITEXT2_SHA256 = {
    "train": "9e9fa1ad55b1c2c95b08e37dd8e653f638fac2c6de904b79e813611eefbc985f",
    "validation": "f0737ed31fc1329026e95cb8b98e19c2a182c39c240ab909dc31abf2f8af58e8",
    "test": "d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0",
}

WIKITEXT103_ZIP_URL = "https://wikitext.smerity.com/wikitext-103-raw-v1.zip"
WIKITEXT103_FILES = {
    "train": "wiki.train.raw",
    "validation": "wiki.valid.raw",
    "test": "wiki.test.raw",
}

TOY_TEXT = """
Adam estimates a minibatch second moment. The empirical Fisher estimates mean
per-example squared gradients. This toy corpus is only for offline smoke tests.
Language model diagnostics should use WikiText-2 for paper-facing evidence.
"""


class ByteTokenizer:
    """Byte-level tokenizer with explicit EOS and PAD ids."""

    pad_token_id = 0
    eos_token_id = 1
    vocab_size = 258

    def encode(self, text: str, add_eos: bool = True) -> list[int]:
        ids = [byte + 2 for byte in text.encode("utf-8", errors="ignore")]
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def encode_tensor(self, text: str, add_eos: bool = True) -> torch.Tensor:
        """Encode without materializing one Python integer per byte."""
        encoded = bytearray(text.encode("utf-8", errors="ignore"))
        ids = torch.frombuffer(encoded, dtype=torch.uint8).to(dtype=torch.long).add_(2)
        if add_eos:
            ids = torch.cat((ids, torch.tensor([self.eos_token_id], dtype=torch.long)))
        return ids


class TokenSequenceDataset(Dataset):
    """Windows of ``context_length`` (+1 target shift) over a token tensor.

    ``stride=1`` yields every one-token-shifted window (the training
    population the sampling theory is stated over); ``stride=context_length``
    yields non-overlapping blocks, the standard protocol for reporting
    evaluation perplexity (each token scored exactly once).
    """

    def __init__(
        self,
        tokens: torch.Tensor,
        context_length: int,
        max_sequences: int | None = None,
        stride: int = 1,
    ):
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        if stride <= 0:
            raise ValueError("stride must be positive")
        if tokens.numel() <= context_length:
            repeats = context_length + 2
            tokens = tokens.repeat((repeats // max(tokens.numel(), 1)) + 1)
        self.tokens = tokens.to(dtype=torch.long)
        self.context_length = context_length
        self.stride = stride
        self.n_sequences = max(1, (self.tokens.numel() - context_length - 1) // stride + 1)
        if max_sequences is not None:
            self.n_sequences = min(self.n_sequences, max_sequences)

    def __len__(self) -> int:
        return self.n_sequences

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = (idx % self.n_sequences) * self.stride
        chunk = self.tokens[start : start + self.context_length + 1]
        return chunk[:-1], chunk[1:]


def load_lm_datasets(
    dataset_name: str,
    data_dir: str | Path,
    context_length: int,
    max_train_sequences: int | None = None,
    max_eval_sequences: int | None = None,
) -> tuple[TokenSequenceDataset, TokenSequenceDataset, TokenSequenceDataset, ByteTokenizer]:
    tokenizer = ByteTokenizer()
    if dataset_name == "toy_text":
        texts = {"train": TOY_TEXT * 64, "validation": TOY_TEXT * 8, "test": TOY_TEXT * 8}
    elif dataset_name == "wikitext2":
        texts = {
            split: _read_or_download_wikitext2(split, Path(data_dir))
            for split in ("train", "validation", "test")
        }
    elif dataset_name == "wikitext103":
        texts = {
            split: _read_or_download_wikitext103(split, Path(data_dir))
            for split in ("train", "validation", "test")
        }
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    train_tokens = tokenizer.encode_tensor(texts["train"])
    val_tokens = tokenizer.encode_tensor(texts["validation"])
    test_tokens = tokenizer.encode_tensor(texts["test"])
    return (
        TokenSequenceDataset(train_tokens, context_length, max_train_sequences),
        TokenSequenceDataset(val_tokens, context_length, max_eval_sequences, stride=context_length),
        TokenSequenceDataset(test_tokens, context_length, max_eval_sequences, stride=context_length),
        tokenizer,
    )


def _read_or_download_wikitext103(split: str, data_dir: Path) -> str:
    """WikiText-103 raw. The train split is ~517MB of text (~4GB as an int64
    token tensor), so use this on machines with enough RAM."""
    path = data_dir / "wikitext-103-raw" / WIKITEXT103_FILES[split]
    if not path.exists():
        zip_path = data_dir / "wikitext-103-raw-v1.zip"
        try:
            if not zip_path.exists():
                zip_path.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(WIKITEXT103_ZIP_URL, zip_path)
            with zipfile.ZipFile(zip_path) as archive:
                archive.extractall(data_dir)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "WikiText-103 is not available locally and automatic download failed. "
                f"Place wiki.train.raw/wiki.valid.raw/wiki.test.raw under {path.parent} "
                f"(zip: {WIKITEXT103_ZIP_URL}); original error: {exc}"
            ) from exc
    return path.read_text(encoding="utf-8")


def _read_or_download_wikitext2(split: str, data_dir: Path) -> str:
    path = data_dir / "wikitext-2-raw-v1" / f"{split}.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(WIKITEXT2_URLS[split], path)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "WikiText-2 is not available locally and automatic download failed. "
                f"Expected {path}; original error: {exc}"
            ) from exc
    observed = sha256_file(path)
    expected = WIKITEXT2_SHA256[split]
    if observed != expected:
        raise RuntimeError(
            f"WikiText-2 {split} checksum mismatch for {path}: "
            f"expected {expected}, observed {observed}. Quarantine the file "
            "instead of mixing dataset revisions."
        )
    return path.read_text(encoding="utf-8")


def lm_dataset_checksums(dataset_name: str, data_dir: str | Path):
    data_dir = Path(data_dir)
    if dataset_name == "toy_text":
        return {}
    if dataset_name == "wikitext2":
        paths = {
            split: data_dir / "wikitext-2-raw-v1" / f"{split}.txt"
            for split in ("train", "validation", "test")
        }
    elif dataset_name == "wikitext103":
        paths = {
            split: data_dir / "wikitext-103-raw" / WIKITEXT103_FILES[split]
            for split in ("train", "validation", "test")
        }
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    return {split: sha256_file(path) for split, path in paths.items()}
