from __future__ import annotations

from pathlib import Path
from string import Template


_TEMPLATE = Template(
    '''"""
Auto-generated homemade adapter for lichess-bot.
Copy this file into the lichess-bot project (e.g. as homemade.py) and point
config.yml -> engine -> name to $class_name.
"""
from __future__ import annotations

import os
from typing import Optional

import chess
from chess.engine import Limit, PlayResult

from lib.engine_wrapper import MinimalEngine

from chessbot.engine import NeuralEngine
from chessbot.lichess_bot import load_bot_config
from chessbot.time_manager import TimeBudget


class $class_name(MinimalEngine):
    def __init__(self, config_path: str = "$config_path"):
        super().__init__()
        resolved = os.path.expanduser(config_path)
        self._bot_config = load_bot_config(resolved)
        self._engine = NeuralEngine(self._bot_config.engine)

    def search(self, board: chess.Board, time_limit: Limit, ponder: bool, draw_offered: bool, root_moves):
        time_budget = _limit_to_budget(time_limit, board)
        allowed = root_moves if isinstance(root_moves, list) else None
        move = self._engine.select_move(board, time_budget=time_budget, root_moves=allowed)
        return PlayResult(move, None, draw_offered=draw_offered)


def _limit_to_budget(limit: Limit, board: chess.Board) -> Optional[TimeBudget]:
    if board.turn == chess.WHITE:
        remaining = limit.white_clock if limit.white_clock is not None else limit.time
        increment = limit.white_inc if limit.white_inc is not None else (limit.increment or 0.0)
    else:
        remaining = limit.black_clock if limit.black_clock is not None else limit.time
        increment = limit.black_inc if limit.black_inc is not None else (limit.increment or 0.0)

    if remaining is None:
        return None

    return TimeBudget(
        remaining_ms=int(remaining * 1000),
        increment_ms=int(increment * 1000),
        moves_to_go=limit.moves,
    )
'''
)


def write_homemade_adapter(dest: str | Path, config_path: str, class_name: str = "ChessVibeEvilEngine") -> Path:
    """
    Emit a ready-to-drop homemade engine adapter for the official lichess-bot bridge.
    """

    path = Path(dest)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = _TEMPLATE.substitute(class_name=class_name, config_path=config_path)
    path.write_text(content, encoding="utf-8")
    return path


__all__ = ["write_homemade_adapter"]

