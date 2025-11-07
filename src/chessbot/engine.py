from __future__ import annotations

import math
import random
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import chess

from .features import encode_board
from .model import ModelConfig, NeuralEvaluator, create_model, load_weights
from .opening_book import OpeningBook
from .time_manager import TimeBudget, TimeManager, TimeManagerConfig


@dataclass
class EngineConfig:
    model_path: Optional[str] = None
    model_config: ModelConfig = field(default_factory=ModelConfig)
    device: str = "cuda"
    search_depth: int = 6
    iterative_deepening: bool = True
    quiescence_depth: int = 8
    temperature: float = 0.0
    randomness: float = 0.05  # mix network eval with random noise
    transposition_size: int = 1_000_000
    max_time_ms: Optional[int] = None
    max_nodes: Optional[int] = None
    aspiration_window: Optional[float] = 0.2
    opening_book_path: Optional[str] = None
    book_max_ply: int = 16
    time_manager: TimeManagerConfig = field(default_factory=TimeManagerConfig)
    null_move_pruning: bool = True
    null_move_reduction: int = 3
    null_move_min_depth: int = 3
    late_move_reduction: bool = True
    lmr_min_depth: int = 2
    lmr_move_threshold: int = 4
    lmr_reduction: int = 1
    check_extension: int = 1
    futility_pruning: bool = True
    futility_margin: float = 0.35
    futility_max_depth: int = 2
    principal_variation_search: bool = True
    eval_cache_size: int = 1_000_000
    see_move_ordering: bool = True
    see_capture_margin: int = -50  # centipawns
    see_quiescence_margin: int = -20  # centipawns
    counter_move_heuristic: bool = True


class Bound(Enum):
    EXACT = auto()
    LOWER = auto()
    UPPER = auto()


@dataclass
class TTEntry:
    depth: int
    value: float
    flag: Bound
    best_move: Optional[chess.Move]


@dataclass
class SearchInfo:
    depth: int
    nodes: int
    best_value: float
    elapsed_ms: float
    best_move: chess.Move


class NeuralEngine:
    """
    Lightweight negamax searcher backed by a neural evaluation.
    """

    def __init__(self, config: EngineConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.model = create_model(config.model_config).to(self.device)
        load_weights(self.model, config.model_path, self.device)
        self.model.eval()
        self.table: Dict[int, TTEntry] = {}
        self.history_scores: Dict[Tuple[int, int], int] = defaultdict(int)
        self.killer_moves: Dict[int, list[chess.Move]] = defaultdict(list)
        self.eval_cache: OrderedDict[int, float] = OrderedDict()
        self.node_count: int = 0
        self.search_start: float = 0.0
        self._search_time_limit_ms: Optional[int] = config.max_time_ms
        self.time_manager = TimeManager(config.time_manager)
        self.book: Optional[OpeningBook] = None
        if config.opening_book_path:
            try:
                self.book = OpeningBook(config.opening_book_path, max_depth=config.book_max_ply)
            except FileNotFoundError:
                print(f"[engine] Opening book '{config.opening_book_path}' not found, skipping.")
        self._piece_values = {
            chess.PAWN: 100,
            chess.KNIGHT: 320,
            chess.BISHOP: 330,
            chess.ROOK: 500,
            chess.QUEEN: 900,
            chess.KING: 2_000,
        }
        self.last_search: Optional[SearchInfo] = None

    @torch.no_grad()
    def evaluate(self, board: chess.Board) -> float:
        cached = self._lookup_eval(board)
        if cached is None:
            features = encode_board(board)
            tensor = torch.from_numpy(features).unsqueeze(0).to(self.device)
            cached = self.model(tensor).item()
            self._store_eval(board, cached)
        value = cached
        if self.config.randomness > 0:
            value = value * (1 - self.config.randomness) + self.config.randomness * random.uniform(-1, 1)
        return value

    def select_move(
        self,
        board: chess.Board,
        time_budget: Optional[TimeBudget] = None,
        allow_book: bool = True,
        root_moves: Optional[Iterable[chess.Move]] = None,
    ) -> chess.Move:
        legal_moves = list(board.legal_moves)
        allowed_root: Optional[set[chess.Move]] = None
        if root_moves:
            allowed = {move for move in root_moves if move in legal_moves}
            if allowed:
                legal_moves = list(allowed)
                allowed_root = allowed

        if not legal_moves:
            raise RuntimeError("No legal moves available")
        ply_count = len(board.move_stack)
        if allow_book and self.book and ply_count < self.config.book_max_ply:
            book_move = self.book.pick(board)
            if book_move and (allowed_root is None or book_move in allowed_root):
                self.last_search = SearchInfo(depth=0, nodes=0, best_value=0.0, elapsed_ms=0.0, best_move=book_move)
                return book_move

        self.node_count = 0
        self.search_start = time.perf_counter()
        best_move = legal_moves[0]
        best_value = -math.inf
        root_scores: list[tuple[chess.Move, float]] = []
        total_moves = len(legal_moves)

        depths = (
            range(1, self.config.search_depth + 1)
            if self.config.iterative_deepening
            else range(self.config.search_depth, self.config.search_depth + 1)
        )
        aspiration_alpha = -math.inf
        aspiration_beta = math.inf

        depth_completed = 0

        prev_limit = self._search_time_limit_ms
        self._search_time_limit_ms = self._resolve_time_limit(time_budget, board.fullmove_number)

        search_timer_start = time.perf_counter()

        try:
            for depth in depths:
                iteration_scores: list[tuple[chess.Move, float]] = []
                iteration_best_value = -math.inf
                alpha = aspiration_alpha
                beta = aspiration_beta
                fail_high = False

                for move in self._ordered_moves(board, tt_move=self._tt_move(board), ply=0):
                    if allowed_root is not None and move not in allowed_root:
                        continue
                    board.push(move)
                    score = self._search(board, depth - 1, -beta, -alpha, ply=1)
                    board.pop()

                    if score is None:
                        break
                    score = -score
                    iteration_scores.append((move, score))
                    iteration_best_value = max(iteration_best_value, score)

                    if score > best_value + 1e-6:
                        best_value = score
                        best_move = move
                    alpha = max(alpha, score)
                    if alpha >= beta:
                        fail_high = True
                        break

                    if self._out_of_time():
                        break

                if not iteration_scores:
                    break

                root_scores = iteration_scores
                depth_completed = depth

                if self.config.aspiration_window and len(iteration_scores) == total_moves:
                    window = self.config.aspiration_window
                    prev_alpha, prev_beta = aspiration_alpha, aspiration_beta
                    if iteration_best_value <= prev_alpha:
                        aspiration_alpha = -math.inf
                        aspiration_beta = iteration_best_value + window
                    elif fail_high or iteration_best_value >= prev_beta:
                        aspiration_alpha = iteration_best_value - window
                        aspiration_beta = math.inf
                    else:
                        aspiration_alpha = iteration_best_value - window
                        aspiration_beta = iteration_best_value + window

                if self._out_of_time():
                    break
        finally:
            self._search_time_limit_ms = prev_limit

        if self.config.temperature > 0 and root_scores:
            logits = [score / max(1e-3, self.config.temperature) for _, score in root_scores]
            max_logit = max(logits)
            weights = [math.exp(logit - max_logit) for logit in logits]
            moves = [move for move, _ in root_scores]
            elapsed_ms = (time.perf_counter() - search_timer_start) * 1000
            self.last_search = SearchInfo(depth=depth_completed, nodes=self.node_count, best_value=best_value, elapsed_ms=elapsed_ms, best_move=best_move)
            return random.choices(moves, weights=weights, k=1)[0]

        elapsed_ms = (time.perf_counter() - search_timer_start) * 1000
        self.last_search = SearchInfo(depth=depth_completed, nodes=self.node_count, best_value=best_value, elapsed_ms=elapsed_ms, best_move=best_move)
        return best_move

    def _search(self, board: chess.Board, depth: int, alpha: float, beta: float, ply: int) -> Optional[float]:
        if self._out_of_time():
            return None
        self.node_count += 1

        zobrist = self._zobrist(board)
        alpha_orig = alpha
        entry = self.table.get(zobrist)
        if entry and entry.depth >= depth:
            if entry.flag == Bound.EXACT:
                return entry.value
            if entry.flag == Bound.LOWER and entry.value > alpha:
                alpha = entry.value
            elif entry.flag == Bound.UPPER and entry.value < beta:
                beta = entry.value
            if alpha >= beta:
                return entry.value

        if depth == 0 or board.is_game_over():
            value = self._quiescence(board, alpha, beta, self.config.quiescence_depth)
            if value is not None:
                self._store(zobrist, depth, value, Bound.EXACT, None)
            return value

        in_check = board.is_check()
        if (
            self.config.null_move_pruning
            and depth >= self.config.null_move_min_depth
            and not in_check
            and not board.is_game_over()
        ):
            reduction = self.config.null_move_reduction + depth // 4
            reduced_depth = max(0, depth - 1 - reduction)
            board.push(chess.Move.null())
            score = self._search(board, reduced_depth, -beta, -beta + 1, ply + 1)
            board.pop()
            if score is None:
                return None
            score = -score
            if score >= beta:
                return beta

        static_eval: Optional[float] = None
        use_futility = self.config.futility_pruning and depth <= self.config.futility_max_depth and not in_check
        if use_futility:
            static_eval = self.evaluate(board)

        value = -math.inf
        best_move = None
        moves_searched = 0
        tt_move = entry.best_move if entry else None
        for move in self._ordered_moves(board, tt_move=tt_move, ply=ply):
            moves_searched += 1
            is_capture = board.is_capture(move)
            gives_check = board.gives_check(move)
            if (
                use_futility
                and not is_capture
                and not gives_check
                and static_eval is not None
                and static_eval + self.config.futility_margin * depth <= alpha
            ):
                continue

            extension = self.config.check_extension if (self.config.check_extension and gives_check) else 0
            next_depth = max(0, depth - 1 + extension)
            search_depth = next_depth
            lmr_applied = False
            if (
                self.config.late_move_reduction
                and next_depth > 1
                and depth >= self.config.lmr_min_depth
                and moves_searched > self.config.lmr_move_threshold
                and not is_capture
                and not gives_check
                and not in_check
            ):
                reduction = self.config.lmr_reduction + (moves_searched // 12)
                search_depth = max(1, next_depth - reduction)
                lmr_applied = True

            use_pvs = (
                self.config.principal_variation_search
                and moves_searched > 1
                and not lmr_applied
                and alpha > -math.inf
            )
            window_alpha = -beta
            window_beta = -alpha
            if use_pvs:
                window_alpha = -alpha - 1e-6
                window_beta = -alpha

            board.push(move)
            score = self._search(board, search_depth, window_alpha, window_beta, ply + 1)
            board.pop()
            if score is None:
                return None
            score = -score

            need_full_search = False
            if score < beta:
                if lmr_applied and score > alpha:
                    need_full_search = True
                if use_pvs and score > alpha:
                    need_full_search = True

            if need_full_search:
                board.push(move)
                full_score = self._search(board, next_depth, -beta, -alpha, ply + 1)
                board.pop()
                if full_score is None:
                    return None
                score = -full_score

            if score > value:
                value = score
                best_move = move
            if score > alpha:
                alpha = score
            if alpha >= beta:
                if not is_capture:
                    self._store_killer(ply, move)
                    self._update_history(move, depth)
                break

        if value == -math.inf:
            return self._terminal_value(board)

        flag = Bound.EXACT
        if value <= alpha_orig:
            flag = Bound.UPPER
        elif value >= beta:
            flag = Bound.LOWER
        self._store(zobrist, depth, value, flag, best_move)
        return value

    def _quiescence(self, board: chess.Board, alpha: float, beta: float, depth: int) -> Optional[float]:
        if self._out_of_time():
            return None

        stand_pat = self._terminal_value(board)
        if stand_pat >= beta:
            return stand_pat
        if stand_pat > alpha:
            alpha = stand_pat

        if depth == 0:
            return stand_pat

        for move in self._ordered_moves(board, captures_only=True):
            board.push(move)
            score = self._quiescence(board, -beta, -alpha, depth - 1)
            board.pop()
            if score is None:
                return None
            score = -score
            if score >= beta:
                return score
            if score > alpha:
                alpha = score
        return alpha

    def _terminal_value(self, board: chess.Board) -> float:
        if board.is_game_over():
            outcome = board.outcome(claim_draw=True)
            if not outcome:
                return 0.0
            if outcome.winner is None:
                return 0.0
            return 1.0 if outcome.winner == board.turn else -1.0
        return self.evaluate(board)

    def _ordered_moves(
        self,
        board: chess.Board,
        tt_move: Optional[chess.Move] = None,
        ply: int = 0,
        captures_only: bool = False,
    ) -> Iterable[chess.Move]:
        if captures_only:
            moves = list(board.generate_legal_captures())
        else:
            moves = list(board.legal_moves)

        killers = self.killer_moves.get(ply, [])

        def move_score(move: chess.Move) -> int:
            score = 0
            if tt_move and move == tt_move:
                return 1_000_000
            if board.is_capture(move):
                victim = board.piece_at(move.to_square)
                attacker = board.piece_at(move.from_square)
                victim_value = self._piece_values.get(victim.piece_type if victim else chess.PAWN, 0)
                attacker_value = self._piece_values.get(
                    board.piece_at(move.from_square).piece_type if board.piece_at(move.from_square) else chess.PAWN, 0
                )
                score += 500_000 + 10 * victim_value - attacker_value
            if move in killers:
                score += 250_000
            score += self.history_scores.get((move.from_square, move.to_square), 0)
            return score

        moves.sort(key=move_score, reverse=True)
        return moves

    def _store(self, key: int, depth: int, value: float, flag: Bound, best_move: Optional[chess.Move]) -> None:
        if len(self.table) >= self.config.transposition_size and self.table:
            self.table.pop(next(iter(self.table)))
        self.table[key] = TTEntry(depth=depth, value=value, flag=flag, best_move=best_move)

    def _lookup_eval(self, board: chess.Board) -> Optional[float]:
        if self.config.eval_cache_size <= 0:
            return None
        key = self._zobrist(board)
        value = self.eval_cache.get(key)
        if value is not None:
            self.eval_cache.move_to_end(key)
        return value

    def _store_eval(self, board: chess.Board, value: float) -> None:
        if self.config.eval_cache_size <= 0:
            return
        key = self._zobrist(board)
        if key in self.eval_cache:
            self.eval_cache[key] = value
            self.eval_cache.move_to_end(key)
            return
        if len(self.eval_cache) >= self.config.eval_cache_size:
            self.eval_cache.popitem(last=False)
        self.eval_cache[key] = value

    def _store_killer(self, ply: int, move: chess.Move) -> None:
        killers = self.killer_moves[ply]
        if move in killers:
            return
        killers.insert(0, move)
        if len(killers) > 2:
            killers.pop()

    def _update_history(self, move: chess.Move, depth: int) -> None:
        key = (move.from_square, move.to_square)
        self.history_scores[key] += depth * depth

    def _tt_move(self, board: chess.Board) -> Optional[chess.Move]:
        entry = self.table.get(self._zobrist(board))
        return entry.best_move if entry else None

    def _zobrist(self, board: chess.Board) -> int:
        return board.zobrist_hash()

    def _resolve_time_limit(self, budget: Optional[TimeBudget], fullmove_number: int) -> Optional[int]:
        if budget:
            return self.time_manager.allocate(budget, fullmove_number)
        return self.config.max_time_ms

    def _out_of_time(self) -> bool:
        if self.config.max_nodes is not None and self.node_count >= self.config.max_nodes:
            return True
        if self._search_time_limit_ms is None:
            return False
        elapsed_ms = (time.perf_counter() - self.search_start) * 1000
        return elapsed_ms >= self._search_time_limit_ms
