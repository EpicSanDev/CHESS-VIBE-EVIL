from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

import berserk

from .model import ModelConfig
from .trainer import Trainer, TrainingConfig


@dataclass
class FetchConfig:
    api_token: str
    usernames: Iterable[str]
    output_path: str = "data/lichess_stream.pgn"
    state_path: Optional[str] = None
    rated_only: bool = True
    max_games_per_user: int = 200


class LichessGameFetcher:
    def __init__(self, config: FetchConfig):
        self.config = config
        session = berserk.TokenSession(config.api_token)
        self.client = berserk.Client(session=session)
        path = config.state_path or f"{config.output_path}.state.json"
        self.state_path = Path(path)
        self.state = self._load_state()

    def update_dataset(self) -> int:
        dataset_path = Path(self.config.output_path)
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        seen_ids = set(self.state.get("seen_ids", []))
        new_games = 0
        rated_param = True if self.config.rated_only else None

        with open(dataset_path, "a") as handle:
            for username in self.config.usernames:
                since = self.state.setdefault("since", {}).get(username)
                stream = self.client.games.export_by_player(
                    username,
                    as_pgn=True,
                    rated=rated_param,
                    since=since,
                    max=self.config.max_games_per_user,
                    moves=True,
                    evals=False,
                    clocks=False,
                )
                for pgn in stream:
                    game_id = self._extract_game_id(pgn)
                    if game_id and game_id in seen_ids:
                        continue
                    handle.write(pgn.rstrip() + "\n\n")
                    new_games += 1
                    if game_id:
                        seen_ids.add(game_id)
                self.state["since"][username] = int(time.time() * 1000)

        self.state["seen_ids"] = list(seen_ids)[-5000:]
        self._save_state()
        print(f"Fetched {new_games} new games into {dataset_path}")
        return new_games

    def _load_state(self) -> Dict:
        if self.state_path.exists():
            with open(self.state_path) as handle:
                try:
                    state = json.load(handle)
                    state.setdefault("since", {})
                    state.setdefault("seen_ids", [])
                    return state
                except json.JSONDecodeError:
                    pass
        return {"since": {}, "seen_ids": []}

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.state_path, "w") as handle:
            json.dump(self.state, handle, indent=2)

    @staticmethod
    def _extract_game_id(pgn: str) -> Optional[str]:
        for line in pgn.splitlines():
            if not line.startswith("[Site "):
                continue
            try:
                url = line.split('"')[1]
            except IndexError:
                return None
            return url.rstrip().rsplit("/", 1)[-1]
        return None


class ContinualTrainer:
    def __init__(
        self,
        fetch_config: FetchConfig,
        training_config: TrainingConfig,
        model_config: Optional[ModelConfig] = None,
        poll_interval_sec: int = 1800,
    ):
        self.fetcher = LichessGameFetcher(fetch_config)
        self.training_config = training_config
        self.model_config = model_config
        self.poll_interval = poll_interval_sec

    def run(self, cycles: Optional[int] = None) -> None:
        iteration = 0
        try:
            while cycles is None or iteration < cycles:
                iteration += 1
                print(f"[continual] Cycle {iteration} – fetching new data")
                new_games = self.fetcher.update_dataset()
                if new_games == 0:
                    print(f"[continual] No new games, sleeping {self.poll_interval}s")
                    time.sleep(self.poll_interval)
                    continue
                print(f"[continual] Training on {self.training_config.pgn_path}")
                trainer = Trainer(self.training_config, self.model_config)
                checkpoint = trainer.train()
                if checkpoint:
                    self.training_config.init_model_path = str(checkpoint)
                if cycles is None or iteration < cycles:
                    print(f"[continual] Sleeping {self.poll_interval}s before next fetch")
                    time.sleep(self.poll_interval)
        except KeyboardInterrupt:
            print("[continual] Interrupted, exiting gracefully.")
