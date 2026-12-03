import math

import torch
from torch import nn
from torch.nn import functional as F


class DecoderOnlyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        n_layers: int = 4,
        n_heads: int = 4,
        d_model: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(context_length, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.size(1) > self.context_length:
            raise ValueError("input sequence exceeds context_length")
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        positions = positions.unsqueeze(0).expand(input_ids.size(0), -1)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        mask = torch.full((input_ids.size(1), input_ids.size(1)), float("-inf"), device=input_ids.device)
        mask = torch.triu(mask, diagonal=1)
        x = self.blocks(x, mask=mask)
        x = self.final_norm(x)
        return self.lm_head(x)


def sequence_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
    )


def build_model(
    model_name: str,
    vocab_size: int,
    context_length: int,
    n_layers: int,
    n_heads: int,
    d_model: int,
    dropout: float,
) -> nn.Module:
    if model_name != "tiny_transformer":
        raise ValueError(f"Unknown model: {model_name}")
    return DecoderOnlyTransformer(
        vocab_size=vocab_size,
        context_length=context_length,
        n_layers=n_layers,
        n_heads=n_heads,
        d_model=d_model,
        dropout=dropout,
    )


def perplexity(loss: float) -> float:
    return math.exp(min(loss, 50.0))
