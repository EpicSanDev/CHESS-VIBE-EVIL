# Chess Vibe Evil

Neural-network-driven chess engine paired with tooling to train on PGN data, bootstrap games via self-play, and wire the engine into a Lichess bot account.

## Features

- Compact PyTorch value network fed by python-chess feature planes.
- Expanded encoder now bakes in attack maps, king-ring pressure, passed pawn fractions, mobility, and draw heuristics so the evaluator sees both tactics and structure.
- Richer scalar context (material balance, draw claims, tempo) injected directly into the board representation for stronger evaluations.
- Iterative deepening negamax with transposition table, killer/history heuristics, quiescence search, null-move pruning, late-move reductions, check extensions, principal variation search, and neural-eval caching for sharper calculations per millisecond.
- PGN ingestion + trainer for supervised fine-tuning.
- Trainer upgrades: optional AMP mixed precision, gradient accumulation, mirror augmentation, capped dataset streaming, and configurable DataLoader workers/pinned memory.
- Self-play generator to create fresh training data.
- Lichess bot loop using the official API via `berserk`.
- Continual training loop that streams fresh data directly from the Lichess API.
- Opening book support and a configurable time manager for saner clock usage.
- Auto-generated homemade adapter for the [lichess-bot bridge](https://github.com/lichess-bot-devs/lichess-bot).
- Single CLI entry point for training, self-play, and bot hosting.

## Getting Started

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

Recommended Python ≥ 3.10. GPU training works if PyTorch detects CUDA.

## Training Workflow

NOTE: The feature vector changed in this version. Re-train to generate new checkpoints before hosting the bot or running self-play; legacy weights will no longer load.

1. Drop PGN files into `data/train.pgn` (or point to another path).
2. Launch training:

```bash
python -m chessbot.cli train --pgn data/train.pgn --epochs 10 --batch-size 512 --device cuda
```

Need faster experiments on big PGNs? Cap the loader and enable the new strength boosters:

```bash
python -m chessbot.cli train \
  --pgn data/train.pgn \
  --epochs 4 \
  --batch-size 1024 \
  --device cuda \
  --max-games 50_000 \
  --grad-accum 4 \
  --amp \
  --augment-mirror \
  --num-workers 4 \
  --pin-memory
```

`--max-games` trims huge archives, `--grad-accum` fakes larger batches, `--amp` toggles CUDA mixed precision, and `--augment-mirror` now applies true board symmetries (horizontal, vertical, and color swaps) so the scalars stay consistent while regularizing the evaluator.

Checkpoints land in `checkpoints/model_epoch_X.pt`. Update `config/lichess.yml` to point at the checkpoint you like.

### Continual Learning via Lichess

Use the built-in pipeline to ingest games from any list of Lichess users and fine-tune on a loop:

```bash
python -m chessbot.cli continual \
  --token "$LICHESS_TOKEN" \
  --users alphazero penguingim1 Yarebore cutemouse83 Dr_Tiger yuuki-asuna\
  --dest data/lichess_stream.pgn \
  --interval 900 \
  --epochs 1 \
  --init-weights checkpoints/model_epoch_5.pt
```

Add `--train-amp`, `--train-grad-accum`, `--train-num-workers`, etc. to reuse the new trainer knobs inside the continual loop.

The command:

- Streams up to `--max-games` per user each cycle (default 200) and appends them to `--dest`.
- Persists fetch progress in `data/lichess_stream.pgn.state.json` (override with `--state`).
- Re-trains the network for the requested number of epochs, updating the checkpoint path in-place so the next cycle keeps fine-tuning.
- Sleeps `--interval` seconds between cycles when there is no new data, enabling true continual learning.

Combine this with a cron/systemd job or keep it running on a spare GPU to ensure the model is always learning from the latest human games.

### Generate Self-Play Data

```bash
python -m chessbot.cli self-play --games 50 --output data/self_play.pgn
```

Mix self-play PGNs with human games to keep training targets balanced.

## Running the Lichess Bot

1. Create a Lichess bot account, generate an API token with `bot:play`, and upgrade it to a bot profile.
2. Copy `config/lichess.yml`, fill in the token + checkpoint, and optionally point `engine.opening_book_path` at a PGN to get book moves for the first few plies.
3. Tune `challenge_policy` to decide which time controls, ratings, or variants you want to accept.
4. Start the loop:

```bash
python -m chessbot.cli lichess --config config/lichess.yml
```

The bot now:

- Filters incoming challenges according to `challenge_policy` (speed, rated/unrated, rating bands, etc.).
- Uses incremental clock data from the live game stream to drive the new neural time manager and avoid flagging.
- Aborts idle opponents automatically (configurable via `abort_time_sec`) to stay in lichess' good graces.
- Emits basic search telemetry (score + ply) for each move so you can tail logs and spot trouble.

### Engine Tuning

The `engine` block inside `config/lichess.yml` exposes strength-related knobs you can tweak without touching code:

- `null_move_pruning`, `null_move_*`: control the aggressiveness of null-move pruning to speed up cutoffs in quiet positions.
- `late_move_reduction`, `lmr_*`: reduce search depth for late quiet moves, with automatic re-search when a reduced move looks good.
- `check_extension`: extend nodes that deliver check so tactic detection goes one ply deeper automatically.
- `futility_pruning`, `futility_*`: skip obviously hopeless quiet moves near the leaves based on the neural static evaluation.
- `principal_variation_search`: enables zero-window searches on non-PV moves for faster cutoffs.
- `eval_cache_size`: size of the neural evaluation cache (per zobrist), keeping repeated board evaluations off the GPU/CPU.

Raise `search_depth` once these heuristics are enabled if you have headroom; the extra pruning keeps the node count manageable even at depth 4–5 on CPU.

## Project Layout

```
src/chessbot/
├── cli.py             # command-line entry point
├── engine.py          # neural searcher
├── features.py        # board encoders
├── lichess_bot.py     # streaming client
├── model.py           # PyTorch evaluator
├── self_play.py       # data bootstrapper
└── trainer.py         # PGN trainer
```

## Next Steps

- Expand features (piece-square tables, repetition info).
- Add policy head and MCTS for stronger play.
- Implement continual learning by periodically replaying game archives and fine-tuning.
- Integrate evaluation benchmarks (perft, lichess puzzles) to track progress.

## Integrate with the official lichess-bot bridge

If you need tournaments, seeks, takebacks, or any of the other power features provided by [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot), you can drive that project with this engine through the homemade interface:

1. Clone the bridge repo and follow its README to set up the environment.
2. Install this project into the same virtualenv (`pip install -e /path/to/chess-vibe-evil`).
3. Generate the adapter file directly into your lichess-bot checkout:

   ```bash
   python -m chessbot.cli export-homemade \
     --config /path/to/chess-vibe-evil/config/lichess.yml \
     --dest /path/to/lichess-bot/homemade.py \
     --class-name ChessVibeEvilEngine
   ```

4. In `lichess-bot/config.yml`, set `engine.protocol: homemade` and `engine.name: "ChessVibeEvilEngine"`.
5. Launch lichess-bot as usual; it will import the generated adapter, which in turn spins up the neural engine/time manager defined here.

Because the adapter simply shells into this package, you get the same training checkpoints, search heuristics, and config knobs whether you run via our lightweight loop or the full lichess-bot stack.
