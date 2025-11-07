from __future__ import annotations

from pathlib import Path
from typing import Iterable

import chess
import chess.pgn

from .engine import EngineConfig, NeuralEngine


def generate_games(
    engine_config: EngineConfig,
    games: int = 10,
    output_path: str | Path = "data/self_play.pgn",
) -> Path:
    """
    Let the engine play against itself to bootstrap training data.
    """

    engine = NeuralEngine(engine_config)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w") as handle:
        for idx in range(games):
            board = chess.Board()
            game = chess.pgn.Game()
            node = game

            while not board.is_game_over():
                move = engine.select_move(board)
                board.push(move)
                node = node.add_variation(move)

            outcome = board.outcome()
            if outcome:
                game.headers["Result"] = outcome.result()

            print(f"Generated game {idx+1}/{games}: {game.headers.get('Result', '*')}")
            print(game, file=handle, end="\n\n")

    return out_path
