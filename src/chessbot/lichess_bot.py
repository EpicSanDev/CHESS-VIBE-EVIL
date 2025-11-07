from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import berserk
import chess
import requests
import yaml

from .engine import EngineConfig, NeuralEngine
from .model import ModelConfig
from .time_manager import TimeBudget, TimeManagerConfig





@dataclass
class ChallengePolicy:
    allowed_speeds: tuple[str, ...] = ("bullet", "blitz", "rapid", "classical")
    allowed_variants: tuple[str, ...] = ("standard",)
    rated_only: bool = True
    allow_humans: bool = True
    allow_bots: bool = True
    min_initial_seconds: int = 30
    max_initial_seconds: Optional[int] = None
    min_increment_seconds: int = 0
    max_increment_seconds: Optional[int] = None
    min_rating: Optional[int] = None
    max_rating: Optional[int] = None

    def allows(self, challenge: dict) -> tuple[bool, str]:
        variant = challenge["variant"]["key"]
        if variant not in self.allowed_variants:
            return False, f"variant:{variant}"

        speed = challenge["speed"]
        if speed not in self.allowed_speeds:
            return False, f"speed:{speed}"

        if self.rated_only and not challenge.get("rated", False):
            return False, "unrated"

        challenger = challenge.get("challenger") or {}
        is_bot = challenger.get("title") == "BOT"
        if is_bot and not self.allow_bots:
            return False, "bot"
        if not is_bot and not self.allow_humans:
            return False, "human"

        rating = challenger.get("rating")
        if rating is not None:
            if self.min_rating is not None and rating < self.min_rating:
                return False, "rating_low"
            if self.max_rating is not None and rating > self.max_rating:
                return False, "rating_high"

        initial, increment = self._time_limits(challenge)
        if initial < self.min_initial_seconds:
            return False, "initial_fast"
        if self.max_initial_seconds is not None and initial > self.max_initial_seconds:
            return False, "initial_slow"
        if increment < self.min_increment_seconds:
            return False, "inc_low"
        if self.max_increment_seconds is not None and increment > self.max_increment_seconds:
            return False, "inc_high"
        return True, "ok"

    @staticmethod
    def _time_limits(challenge: dict) -> Tuple[int, int]:
        control = challenge.get("timeControl") or {}
        initial = control.get("limit") or control.get("initial") or 0
        increment = control.get("increment") or 0
        try:
            initial = int(initial)
        except (TypeError, ValueError):
            initial = 0
        try:
            increment = int(increment)
        except (TypeError, ValueError):
            increment = 0
        return initial, increment


@dataclass
class BotConfig:
    api_token: str
    engine: EngineConfig
    max_concurrent_games: int = 1
    abort_time_sec: int = 15
    challenge_policy: ChallengePolicy = field(default_factory=ChallengePolicy)

    @staticmethod
    def from_dict(data: dict) -> "BotConfig":
        engine_block = data.get("engine", {})
        engine_data = {**data, **engine_block}
        model_cfg = ModelConfig(**engine_data.get("model", {}))
        time_manager_cfg = TimeManagerConfig(**engine_data.get("time_manager", {}))
        engine_cfg = EngineConfig(
            model_path=engine_data.get("model_path"),
            model_config=model_cfg,
            device=engine_data.get("device", "cpu"),
            search_depth=engine_data.get("search_depth", 2),
            iterative_deepening=engine_data.get("iterative_deepening", True),
            quiescence_depth=engine_data.get("quiescence_depth", 8),
            temperature=engine_data.get("temperature", 0.0),
            randomness=engine_data.get("randomness", 0.05),
            transposition_size=engine_data.get("transposition_size", 10_000),
            max_time_ms=engine_data.get("max_time_ms"),
            max_nodes=engine_data.get("max_nodes"),
            aspiration_window=engine_data.get("aspiration_window", 0.2),
            opening_book_path=engine_data.get("opening_book_path"),
            book_max_ply=engine_data.get("book_max_ply", 16),
            time_manager=time_manager_cfg,
            null_move_pruning=engine_data.get("null_move_pruning", True),
            null_move_reduction=engine_data.get("null_move_reduction", 2),
            null_move_min_depth=engine_data.get("null_move_min_depth", 3),
            late_move_reduction=engine_data.get("late_move_reduction", True),
            lmr_min_depth=engine_data.get("lmr_min_depth", 2),
            lmr_move_threshold=engine_data.get("lmr_move_threshold", 4),
            lmr_reduction=engine_data.get("lmr_reduction", 1),
            check_extension=engine_data.get("check_extension", 1),
            futility_pruning=engine_data.get("futility_pruning", True),
            futility_margin=engine_data.get("futility_margin", 0.35),
            futility_max_depth=engine_data.get("futility_max_depth", 2),
            principal_variation_search=engine_data.get("principal_variation_search", True),
            eval_cache_size=engine_data.get("eval_cache_size", 100_000),
        )
        policy_cfg = ChallengePolicy(**data.get("challenge_policy", {}))
        return BotConfig(
            api_token=data["api_token"],
            engine=engine_cfg,
            max_concurrent_games=data.get("max_concurrent_games", 1),
            abort_time_sec=data.get("abort_time_sec", 15),
            challenge_policy=policy_cfg,
        )





class LichessBot:
    def __init__(self, config: BotConfig):
        self.config = config
        session = berserk.TokenSession(config.api_token)
        self.client = berserk.Client(session=session)
        self.account = self.client.account.get()
        self.bot_id = self.account["id"]
        self.engine = NeuralEngine(config.engine)
        self.running_games = 0
        self.processing_challenges = set()

    def serve(self) -> None:
        print("Starting Lichess event loop…")
        try:
            for event in self.client.bots.stream_incoming_events():
                self._dispatch_event(event)
        except requests.exceptions.RequestException as e:
            print(f"Lichess event stream closed: {e}")

    def _dispatch_event(self, event: dict) -> None:
        event_type = event.get("type")
        if event_type == "challenge":
            self._handle_challenge(event["challenge"])
        elif event_type == "gameStart":
            game_id = event["game"]["id"]
            threading.Thread(target=self._play_game, args=(game_id,), daemon=True).start()



    def _try_make_move(self, game_id: str, move: str) -> None:
        try:
            self.client.bots.make_move(game_id, move)
        except berserk.exceptions.ResponseError as exc:
            if self._is_not_your_turn_error(exc):
                print(f"{game_id}: move {move} rejected (not our turn yet)")
                return
            raise

    @staticmethod
    def _is_not_your_turn_error(exc: berserk.exceptions.ResponseError) -> bool:
        response = getattr(exc, "response", None)
        if response is None or getattr(response, "status_code", None) != 400:
            return False
        payload = None
        try:
            payload = response.json()
        except Exception:
            pass
        message = ""
        if isinstance(payload, dict):
            message = str(payload.get("error") or payload)
        if not message:
            message = str(exc)
        return "not your turn" in message.lower()

    def _handle_challenge(self, challenge: dict) -> None:
        challenge_id = challenge["id"]
        if challenge_id in self.processing_challenges:
            print(f"Challenge {challenge_id} is already being processed, ignoring")
            return

        self.processing_challenges.add(challenge_id)
        try:
            if self.running_games >= self.config.max_concurrent_games:
                print("Declining challenge: at capacity")
                self.client.bots.decline_challenge(challenge["id"])
                return
            allowed, reason = self.config.challenge_policy.allows(challenge)
            if not allowed:
                print(f"Declining challenge {challenge['id']}: {reason}")
                self.client.bots.decline_challenge(challenge["id"])
                return

            speed = challenge["speed"]
            print(f"Accepting challenge {challenge['id']} ({speed})")
            self.client.bots.accept_challenge(challenge["id"])
        finally:
            self.processing_challenges.remove(challenge_id)

    def _play_game(self, game_id: str) -> None:
        self.running_games += 1
        try:
            board = chess.Board()
            color: Optional[str] = None
            clock_state: Optional[dict] = None
            wait_start = time.time()

            events = self.client.bots.stream_game_state(game_id)
            for event in events:
                if event["type"] == "gameFull":
                    color = "white" if event["white"]["id"] == self.bot_id else "black"
                    board = chess.Board()
                    state = event["state"]
                    self._load_moves(board, state.get("moves", ""))
                    clock_state = self._extract_clock(state)
                    wait_start = time.time()
                elif event["type"] == "gameState":
                    self._load_moves(board, event.get("moves", ""))
                    clock_state = self._extract_clock(event)
                else:
                    continue

                if color is None:
                    continue

                if self._should_abort_idle(color, board, wait_start):
                    print(f"{game_id}: aborting idle opponent after {self.config.abort_time_sec}s")
                    self.client.bots.abort(game_id)
                    break

                if board.is_game_over():
                    print(f"Game {game_id} finished: {board.outcome()}")
                    break

                if self._my_turn(board, color):
                    budget = self._build_time_budget(clock_state, color)
                    move = self.engine.select_move(board, time_budget=budget)
                    info = self.engine.last_search
                    score = f"{info.best_value:+.3f}" if info else "book"
                    prefix = (
                        f"{board.fullmove_number}..." if color == "black" else f"{board.fullmove_number}."
                    )
                    print(f"{game_id}: {prefix} {move.uci()} [{score}]")
                    self._try_make_move(game_id, move.uci())

        except (requests.RequestException, berserk.exceptions.ResponseError) as e:
            print(f"{game_id}: game stream error: {e}")
        finally:
            self.running_games -= 1

    @staticmethod
    def _load_moves(board: chess.Board, moves: str) -> None:
        board.reset()
        if not moves:
            return
        for move in moves.split():
            board.push_uci(move)

    @staticmethod
    def _my_turn(board: chess.Board, color: str) -> bool:
        return (color == "white" and board.turn == chess.WHITE) or (
            color == "black" and board.turn == chess.BLACK
        )

    def _should_abort_idle(self, color: Optional[str], board: chess.Board, start_ts: float) -> bool:
        if self.config.abort_time_sec <= 0:
            return False
        if color != "black":
            return False
        if board.move_stack:
            return False
        if board.turn != chess.WHITE:
            return False
        return (time.time() - start_ts) >= self.config.abort_time_sec

    @staticmethod
    def _extract_clock(state: dict) -> Optional[dict]:
        if "wtime" not in state or "btime" not in state:
            return None
        try:
            return {
                "wtime": int(state.get("wtime", 0)),
                "btime": int(state.get("btime", 0)),
                "winc": int(state.get("winc", 0) or 0),
                "binc": int(state.get("binc", 0) or 0),
            }
        except (TypeError, ValueError):
            return None

    def _build_time_budget(self, clock: Optional[dict], color: str) -> Optional[TimeBudget]:
        if not clock:
            return None
        if color == "white":
            remaining = clock.get("wtime")
            increment = clock.get("winc", 0)
        else:
            remaining = clock.get("btime")
            increment = clock.get("binc", 0)
        if remaining is None:
            return None
        try:
            remaining_ms = int(remaining)
            increment_ms = int(increment or 0)
        except (TypeError, ValueError):
            return None
        return TimeBudget(remaining_ms=remaining_ms, increment_ms=increment_ms)


def load_bot_config(path: str | Path) -> BotConfig:
    with open(path) as handle:
        data = yaml.safe_load(handle)
    return BotConfig.from_dict(data)


def run_from_yaml(path: str | Path) -> None:
    config = load_bot_config(path)
    bot = LichessBot(config)
    bot.serve()
