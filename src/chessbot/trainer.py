from __future__ import annotations

import random
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import chess
import chess.pgn
import torch
from torch import nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

from .features import encode_board
from .model import ModelConfig, NeuralEvaluator, create_model, load_weights, save_weights


@dataclass(frozen=True)
class PositionSample:
    fen: str
    result: float


def _result_to_value(result: str | None, perspective_white: bool) -> float:
    if result == "1-0":
        return 1.0 if perspective_white else -1.0
    if result == "0-1":
        return -1.0 if perspective_white else 1.0
    return 0.0


class PGNDataset(Dataset):
    """
    Loads all positions from a PGN file into memory.
    """

    def __init__(self, path: str | Path, max_games: Optional[int] = None, augment_mirror: bool = False):
        self.samples: List[PositionSample] = []
        self.augment_mirror = augment_mirror
        with open(path) as handle:
            for idx in range(max_games or 10**12):
                game = chess.pgn.read_game(handle)
                if game is None:
                    break
                self._digest_game(game)

    def _digest_game(self, game: chess.pgn.Game) -> None:
        board = game.board()
        result = game.headers.get("Result")
        for move in game.mainline_moves():
            value = _result_to_value(result, board.turn == chess.WHITE)
            self.samples.append(PositionSample(board.fen(), value))
            board.push(move)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        position = self.samples[idx]
        fen = position.fen
        try:
            board = chess.Board(fen)
        except ValueError as e:
            if "invalid half-move clock" in str(e):
                fen_parts = fen.split()
                fen = " ".join(fen_parts[:4])
                board = chess.Board(fen)
            else:
                raise e
        if self.augment_mirror:
            board = self._augment_board(board)
        features = torch.from_numpy(encode_board(board))
        target = torch.tensor(position.result, dtype=torch.float32)
        return features, target

    def _augment_board(self, board: chess.Board) -> chess.Board:
        if random.random() < 0.5:
            board.apply_transform(chess.flip_horizontal)
        if random.random() < 0.5:
            board.apply_transform(chess.flip_vertical)
        # Occasionally swap colors to expose the network to mirrored roles.
        if random.random() < 0.2:
            board.apply_mirror()
        return board


@dataclass
class TrainingConfig:
    pgn_path: str = "data/train.pgn"
    epochs: int = 5
    batch_size: int = 1024
    learning_rate: float = 1e-3  # Good default for Adam, but might need tuning for large batches
    weight_decay: float = 1e-5
    device: str = "cuda"
    checkpoint_dir: str = "checkpoints"
    save_every: int = 1
    init_model_path: Optional[str] = None
    max_games: Optional[int] = None
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2
    use_amp: bool = True
    grad_accum_steps: int = 1
    augment_mirror: bool = True


class Trainer:
    def __init__(self, config: TrainingConfig, model_config: Optional[ModelConfig] = None):
        self.config = config
        self.model = create_model(model_config)
        self.device = torch.device(config.device)
        self.model.to(self.device)
        self._maybe_load_init_weights()

    def train(self) -> Optional[Path]:
        dataset = PGNDataset(
            self.config.pgn_path,
            max_games=self.config.max_games,
            augment_mirror=self.config.augment_mirror,
        )
        loader_kwargs = dict(
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory,
        )
        if self.config.num_workers > 0 and self.config.prefetch_factor:
            loader_kwargs["prefetch_factor"] = self.config.prefetch_factor
        loader = DataLoader(dataset, **loader_kwargs)

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        loss_fn = nn.MSELoss()
        amp_enabled = self.config.use_amp and self.device.type == "cuda"
        scaler = GradScaler(device="cuda", enabled=amp_enabled)
        grad_accum = max(1, self.config.grad_accum_steps)

        def autocast_context():
            if not amp_enabled:
                return nullcontext()
            return autocast(device_type="cuda", dtype=torch.float16)

        last_checkpoint: Optional[Path] = None
        for epoch in range(1, self.config.epochs + 1):
            epoch_loss = 0.0
            optimizer.zero_grad(set_to_none=True)
            for step, (features, targets) in enumerate(loader, start=1):
                features = features.to(self.device)
                targets = targets.to(self.device)

                with autocast_context():
                    raw_loss = loss_fn(self.model(features), targets)

                epoch_loss += raw_loss.item() * features.size(0)
                loss = raw_loss / grad_accum

                scaler.scale(loss).backward()

                if step % grad_accum == 0 or step == len(loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

            avg_loss = epoch_loss / len(loader.dataset)
            print(f"Epoch {epoch}/{self.config.epochs}: loss={avg_loss:.4f}")
            if epoch % self.config.save_every == 0:
                last_checkpoint = self.save_checkpoint(epoch)
        return last_checkpoint

    def save_checkpoint(self, epoch: int) -> Path:
        ckpt_dir = Path(self.config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"model_epoch_{epoch}.pt"
        save_weights(self.model, path)
        print(f"Saved checkpoint to {path}")
        return path

    def _maybe_load_init_weights(self) -> None:
        if not self.config.init_model_path:
            return
        init_path = Path(self.config.init_model_path)
        if not init_path.exists():
            print(f"[trainer] Warning: init weights '{init_path}' not found, training from scratch.")
            self.config.init_model_path = None
            return
        load_weights(self.model, init_path, self.device)
