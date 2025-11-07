from __future__ import annotations

import argparse
from pathlib import Path

from .continual import ContinualTrainer, FetchConfig
from .engine import EngineConfig
from .integrations.homemade_adapter import write_homemade_adapter
from .lichess_bot import run_from_yaml
from .model import ModelConfig
from .self_play import generate_games
from .trainer import Trainer, TrainingConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Neural chess bot utilities.")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Train the evaluation network from PGN data.")
    train_p.add_argument("--pgn", default="data/train.pgn")
    train_p.add_argument("--epochs", type=int, default=5)
    train_p.add_argument("--batch-size", type=int, default=1024)
    train_p.add_argument("--lr", type=float, default=1e-3)
    train_p.add_argument("--device", default="cuda")
    train_p.add_argument("--max-games", type=int, default=None, help="Limit the number of PGN games to ingest.")
    train_p.add_argument("--num-workers", type=int, default=4, help="DataLoader worker processes.")
    train_p.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True, help="Pin DataLoader batches in host memory.")
    train_p.add_argument("--prefetch-factor", type=int, default=2, help="Batches to prefetch per worker.")
    train_p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps.")
    train_p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="Enable CUDA AMP mixed precision.")
    train_p.add_argument("--augment-mirror", action=argparse.BooleanOptionalAction, default=True, help="Randomly mirror boards for augmentation.")

    sp_p = sub.add_parser("self-play", help="Generate self-play games.")
    sp_p.add_argument("--games", type=int, default=10)
    sp_p.add_argument("--output", default="data/self_play.pgn")

    lichess_p = sub.add_parser("lichess", help="Run the Lichess bot.")
    lichess_p.add_argument("--config", default="config/lichess.yml")

    continual_p = sub.add_parser("continual", help="Continuously download Lichess games and fine-tune.")
    continual_p.add_argument("--token", required=True, help="Lichess API token with bot:play.")
    continual_p.add_argument("--users", nargs="+", required=True, help="Usernames to harvest games from.")
    continual_p.add_argument("--dest", default="data/lichess_stream.pgn", help="Where to store aggregated PGNs.")
    continual_p.add_argument("--state", default=None, help="Path to persist fetch progress.")
    continual_p.add_argument("--interval", type=int, default=1800, help="Seconds between fetch attempts.")
    continual_p.add_argument("--max-games", type=int, default=200, help="Max games per user per fetch.")
    continual_p.add_argument("--allow-unrated", action="store_true", help="Include unrated games.")
    continual_p.add_argument("--epochs", type=int, default=1)
    continual_p.add_argument("--batch-size", type=int, default=1024)
    continual_p.add_argument("--lr", type=float, default=5e-4)
    continual_p.add_argument("--device", default="cuda")
    continual_p.add_argument("--checkpoint-dir", default="checkpoints")
    continual_p.add_argument("--save-every", type=int, default=1)
    continual_p.add_argument("--init-weights", default=None, help="Optional starting checkpoint.")
    continual_p.add_argument("--cycles", type=int, default=None, help="Limit the number of fetch/train loops.")
    continual_p.add_argument("--train-max-games", type=int, default=None, help="Limit the number of games loaded per continual epoch.")
    continual_p.add_argument("--train-num-workers", type=int, default=4, help="DataLoader workers for continual training.")
    continual_p.add_argument("--train-pin-memory", action=argparse.BooleanOptionalAction, default=True, help="Pin continual training batches in host memory.")
    continual_p.add_argument("--train-prefetch-factor", type=int, default=2, help="Prefetch factor for continual training.")
    continual_p.add_argument("--train-grad-accum", type=int, default=1, help="Grad accumulation for continual training.")
    continual_p.add_argument("--train-amp", action=argparse.BooleanOptionalAction, default=True, help="Enable AMP during continual training (CUDA only).")
    continual_p.add_argument("--train-augment-mirror", action=argparse.BooleanOptionalAction, default=True, help="Mirror augmentation for continual training.")

    export_p = sub.add_parser("export-homemade", help="Generate a lichess-bot homemade engine adapter.")
    export_p.add_argument("--dest", required=True, help="Where to write the adapter (e.g. ../lichess-bot/homemade.py).")
    export_p.add_argument("--config", default="config/lichess.yml", help="Bot config path the adapter should load.")
    export_p.add_argument("--class-name", default="ChessVibeEvilEngine", help="Adapter class name to expose.")

    args = parser.parse_args()

    if args.command == "train":
        train_cfg = TrainingConfig(
            pgn_path=args.pgn,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            device=args.device,
            max_games=args.max_games,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
            prefetch_factor=args.prefetch_factor,
            grad_accum_steps=args.grad_accum,
            use_amp=args.amp,
            augment_mirror=args.augment_mirror,
        )
        trainer = Trainer(train_cfg, ModelConfig())
        trainer.train()
    elif args.command == "self-play":
        engine_cfg = EngineConfig()
        generate_games(engine_cfg, games=args.games, output_path=args.output)
    elif args.command == "lichess":
        run_from_yaml(args.config)
    elif args.command == "continual":
        fetch_cfg = FetchConfig(
            api_token=args.token,
            usernames=args.users,
            output_path=args.dest,
            state_path=args.state,
            rated_only=not args.allow_unrated,
            max_games_per_user=args.max_games,
        )
        train_cfg = TrainingConfig(
            pgn_path=args.dest,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            device=args.device,
            checkpoint_dir=args.checkpoint_dir,
            save_every=args.save_every,
            init_model_path=args.init_weights,
            max_games=args.train_max_games,
            num_workers=args.train_num_workers,
            pin_memory=args.train_pin_memory,
            prefetch_factor=args.train_prefetch_factor,
            grad_accum_steps=args.train_grad_accum,
            use_amp=args.train_amp,
            augment_mirror=args.train_augment_mirror,
        )
        trainer = ContinualTrainer(fetch_cfg, train_cfg, ModelConfig(), poll_interval_sec=args.interval)
        trainer.run(cycles=args.cycles)
    elif args.command == "export-homemade":
        dest = write_homemade_adapter(args.dest, args.config, args.class_name)
        print(f"Wrote homemade adapter to {dest}")


if __name__ == "__main__":
    main()