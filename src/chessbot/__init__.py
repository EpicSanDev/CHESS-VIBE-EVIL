"""
chessbot package

Provides ML-driven chess engine components, training helpers, and a Lichess bot
client. The modules are intentionally small to keep experimentation easy.
"""

from .engine import NeuralEngine, EngineConfig
from .trainer import TrainingConfig, Trainer

__all__ = ["NeuralEngine", "EngineConfig", "TrainingConfig", "Trainer"]
