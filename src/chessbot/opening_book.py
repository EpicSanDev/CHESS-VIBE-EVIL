from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, List, Optional

import chess
import chess.pgn


class OpeningBook:
    """
    Lightweight PGN-backed opening book used to guide the first few plies.
    """

    def __init__(self, path: str | Path, max_depth: int = 16):
        self.path = Path(path)
        self.max_depth = max_depth
        self._moves: DefaultDict[str, List[str]] = defaultdict(list)
        self._load()

    def pick(self, board: chess.Board) -> Optional[chess.Move]:
        key = self._key(board)
        entries = self._moves.get(key)
        if not entries:
            return None

        for _ in range(len(entries)):
            uci = random.choice(entries)
            move = chess.Move.from_uci(uci)
            if move in board.legal_moves:
                return move
        return None

    def _load(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(self.path)

        with open(self.path) as handle:
            while True:
                game = chess.pgn.read_game(handle)
                if game is None:
                    break
                self._digest_game(game)

    def _digest_game(self, game: chess.pgn.Game) -> None:
        board = game.board()
        for ply_count, move in enumerate(game.mainline_moves()):
            if ply_count >= self.max_depth:
                break
            key = self._key(board)
            self._moves[key].append(move.uci())
            board.push(move)

    @staticmethod
    def _key(board: chess.Board) -> str:
        fen = board.fen().split()
        return " ".join(fen[:4])

