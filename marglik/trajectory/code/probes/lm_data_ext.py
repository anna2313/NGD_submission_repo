"""Dataset shim for the probes: the repo loader plus byte-level enwik8.

enwik8 is the first 10^8 bytes of a 2006 English Wikipedia XML dump, the standard byte-level benchmark. We use the
usual 90M / 5M / 5M split and map every byte b to id b + 2, the ByteTokenizer convention used for WikiText (0 = PAD,
1 = EOS), so models and probes are unchanged.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

import torch

from language_model_experiments.data import ByteTokenizer, TokenSequenceDataset
from language_model_experiments.data import load_lm_datasets as _repo_load

ENWIK8_URL = "http://mattmahoney.net/dc/enwik8.zip"


def _enwik8_bytes(data_dir: Path) -> bytes:
    path = data_dir / "enwik8" / "enwik8"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(ENWIK8_URL, timeout=120) as resp:
            payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            path.write_bytes(zf.read("enwik8"))
    raw = path.read_bytes()
    if len(raw) != 100_000_000:
        raise ValueError(f"enwik8 has {len(raw)} bytes, expected 10^8")
    return raw


def load_lm_datasets(dataset_name: str, data_dir, context_length: int, max_train_sequences=None, max_eval_sequences=None):
    if dataset_name != "enwik8":
        return _repo_load(dataset_name, data_dir, context_length, max_train_sequences, max_eval_sequences)
    raw = _enwik8_bytes(Path(data_dir))
    ids = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(dtype=torch.long).add_(2)
    train, val, test = ids[:90_000_000], ids[90_000_000:95_000_000], ids[95_000_000:]
    return (
        TokenSequenceDataset(train, context_length, max_train_sequences),
        TokenSequenceDataset(val, context_length, max_eval_sequences, stride=context_length),
        TokenSequenceDataset(test, context_length, max_eval_sequences, stride=context_length),
        ByteTokenizer(),
    )
