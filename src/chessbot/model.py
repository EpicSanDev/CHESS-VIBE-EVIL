from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import torch
from torch import nn

from .features import FEATURE_DIM


@dataclass
class ModelConfig:
    hidden_dim: int = 1024
    hidden_layers: int = 6
    dropout: float = 0.2


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.layers(x))


class NeuralEvaluator(nn.Module):
    """
    Feed-forward evaluator with residual connections.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        
        self.entry = nn.Sequential(
            nn.Linear(FEATURE_DIM, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.ReLU(inplace=True),
        )

        blocks = []
        for _ in range(config.hidden_layers):
            blocks.append(ResidualBlock(config.hidden_dim, config.dropout))
        self.backbone = nn.Sequential(*blocks)

        self.head = nn.Linear(config.hidden_dim, 1)
        self.activation = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.entry(x)
        logits = self.backbone(x)
        value = self.head(logits)
        return self.activation(value).squeeze(-1)


def create_model(config: Optional[ModelConfig] = None) -> NeuralEvaluator:
    return NeuralEvaluator(config or ModelConfig())


def load_weights(model: nn.Module, path: Optional[str | Path], map_location: str | torch.device) -> None:
    if not path:
        return
    ckpt_path = Path(path)
    state_dict = torch.load(ckpt_path, map_location=map_location)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Failed to load weights from '{ckpt_path}'. "
            "Re-train with the updated encoder before hosting the bot."
        ) from exc


def save_weights(model: nn.Module, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)