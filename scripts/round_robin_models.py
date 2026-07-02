#!/usr/bin/env python3
"""
Run a round-robin evaluation between AlphaHoldem checkpoints.

Example:
    python scripts/round_robin_models.py \
        --agent-dir checkpoints/iter500_smalltest/agent_pool \
        --iterations 0 100 200 300 400 499 \
        --config configs/config_main.yaml \
        --games 200 \
        --device cuda
"""

import argparse
import csv
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from tqdm import tqdm

project_root = str(Path(__file__).parent.parent)
sys.path.insert(0, project_root)

from alphaholdem.environment.hunl_env import HUNLEnvironment
from alphaholdem.models.network import AlphaHoldemNet


DEFAULT_ITERATIONS = [0, 100, 200, 300, 400, 499]


@dataclass
class ModelSpec:
    name: str
    iteration: int
    path: str


@dataclass
class HandResult:
    model_a: str
    model_b: str
    model_a_position: int
    chips_a: float
    chips_b: float
    winner: Optional[str]
    steps: int
    reached_max_steps: bool


@dataclass
class PairResult:
    model_a: str
    model_b: str
    games: int
    wins_a: int
    wins_b: int
    ties: int
    win_rate_a: float
    win_rate_b: float
    avg_chips_a: float
    avg_chips_b: float
    total_chips_a: float
    total_chips_b: float


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r") as f:
        return yaml.safe_load(f)


def build_model(config: Dict[str, Any]) -> AlphaHoldemNet:
    model_config = config["model"]
    return AlphaHoldemNet(
        card_channels=model_config["card_channels"],
        action_channels=model_config["action_channels"],
        conv_channels=model_config["conv_channels"],
        num_resnet_blocks=model_config["num_resnet_blocks"],
        fc_hidden_sizes=model_config["fc_hidden_sizes"],
        num_actions=model_config["num_actions"],
        dropout_rate=model_config["dropout_rate"],
        verbose=False,
    )


def load_model(model_path: Path, config: Dict[str, Any], device: torch.device) -> AlphaHoldemNet:
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    model = build_model(config)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def discover_models(agent_dir: Path, iterations: Sequence[int]) -> List[ModelSpec]:
    models = []
    for iteration in iterations:
        path = agent_dir / f"main_agent_iter_{iteration}.pt"
        if not path.exists():
            raise FileNotFoundError(f"Missing checkpoint for iter {iteration}: {path}")
        models.append(ModelSpec(name=f"iter_{iteration}", iteration=iteration, path=str(path)))
    return models


def create_environment(config: Dict[str, Any], seed: Optional[int] = None) -> HUNLEnvironment:
    env_config = config["environment"]
    return HUNLEnvironment(
        starting_chips=env_config["starting_chips"],
        big_blind=env_config["big_blind"],
        small_blind=env_config["small_blind"],
        normalize_rewards=env_config["normalize_rewards"],
        reward_scale=env_config["reward_scale"],
        reward_shaping=env_config.get("reward_shaping", False),
        intermediate_rewards=env_config.get("intermediate_rewards", False),
        discipline_rewards=env_config.get("discipline_rewards", False),
        seed=seed,
    )


def choose_action(
    model: AlphaHoldemNet,
    observation: Tuple[np.ndarray, np.ndarray],
    legal_actions: Sequence[int],
    device: torch.device,
    deterministic: bool,
) -> int:
    card_tensor, action_tensor = observation
    card_batch = torch.as_tensor(card_tensor, dtype=torch.float32, device=device).unsqueeze(0)
    action_batch = torch.as_tensor(action_tensor, dtype=torch.float32, device=device).unsqueeze(0)
    action_mask = torch.zeros((1, model.num_actions), dtype=torch.float32, device=device)
    action_mask[0, list(legal_actions)] = 1.0

    with torch.no_grad():
        if deterministic:
            action, _, _ = model.act(card_batch, action_batch, action_mask, deterministic=True)
            return int(action.item())

        policy_logits, _ = model(card_batch, action_batch, action_mask)
        policy_probs = torch.softmax(policy_logits, dim=-1)
        action = torch.distributions.Categorical(policy_probs).sample()
        return int(action.item())


def play_hand(
    env: HUNLEnvironment,
    model_a: AlphaHoldemNet,
    model_b: AlphaHoldemNet,
    spec_a: ModelSpec,
    spec_b: ModelSpec,
    model_a_position: int,
    device: torch.device,
    deterministic: bool,
    max_steps: int,
) -> HandResult:
    observation = env.reset()
    start_stacks = [float(env.starting_chips), float(env.starting_chips)]
    done = False
    steps = 0
    info: Dict[str, Any] = {}

    while not done and steps < max_steps:
        current_player = env.current_player
        legal_actions = env.get_legal_actions()
        if not legal_actions:
            break

        current_model = model_a if current_player == model_a_position else model_b
        action = choose_action(current_model, observation, legal_actions, device, deterministic)
        observation, _, done, info = env.step(action)
        steps += 1

    final_stacks = info.get("final_stacks", env.game.player_stacks)
    player_deltas = [
        float(final_stacks[player_id] - start_stacks[player_id])
        for player_id in range(2)
    ]

    chips_a = player_deltas[model_a_position]
    chips_b = player_deltas[1 - model_a_position]
    if chips_a > chips_b:
        winner = spec_a.name
    elif chips_b > chips_a:
        winner = spec_b.name
    else:
        winner = None

    return HandResult(
        model_a=spec_a.name,
        model_b=spec_b.name,
        model_a_position=model_a_position,
        chips_a=chips_a,
        chips_b=chips_b,
        winner=winner,
        steps=steps,
        reached_max_steps=not done,
    )


def summarize_pair(spec_a: ModelSpec, spec_b: ModelSpec, hands: List[HandResult]) -> PairResult:
    wins_a = sum(1 for hand in hands if hand.winner == spec_a.name)
    wins_b = sum(1 for hand in hands if hand.winner == spec_b.name)
    ties = len(hands) - wins_a - wins_b
    total_chips_a = sum(hand.chips_a for hand in hands)
    total_chips_b = sum(hand.chips_b for hand in hands)
    games = len(hands)
    return PairResult(
        model_a=spec_a.name,
        model_b=spec_b.name,
        games=games,
        wins_a=wins_a,
        wins_b=wins_b,
        ties=ties,
        win_rate_a=wins_a / games if games else 0.0,
        win_rate_b=wins_b / games if games else 0.0,
        avg_chips_a=total_chips_a / games if games else 0.0,
        avg_chips_b=total_chips_b / games if games else 0.0,
        total_chips_a=total_chips_a,
        total_chips_b=total_chips_b,
    )


def build_model_summary(models: Sequence[ModelSpec], pair_results: Sequence[PairResult]) -> List[Dict[str, Any]]:
    summary = {
        spec.name: {
            "model": spec.name,
            "iteration": spec.iteration,
            "games": 0,
            "wins": 0,
            "losses": 0,
            "ties": 0,
            "total_chips": 0.0,
        }
        for spec in models
    }

    for pair in pair_results:
        a = summary[pair.model_a]
        b = summary[pair.model_b]
        a["games"] += pair.games
        b["games"] += pair.games
        a["wins"] += pair.wins_a
        a["losses"] += pair.wins_b
        a["ties"] += pair.ties
        a["total_chips"] += pair.total_chips_a
        b["wins"] += pair.wins_b
        b["losses"] += pair.wins_a
        b["ties"] += pair.ties
        b["total_chips"] += pair.total_chips_b

    rows = []
    for row in summary.values():
        games = row["games"]
        row["win_rate"] = row["wins"] / games if games else 0.0
        row["avg_chips"] = row["total_chips"] / games if games else 0.0
        rows.append(row)
    return sorted(rows, key=lambda item: (item["win_rate"], item["avg_chips"]), reverse=True)


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def write_matrix(path: Path, models: Sequence[ModelSpec], pair_results: Sequence[PairResult]) -> None:
    names = [spec.name for spec in models]
    matrix = {row: {col: "" for col in names} for row in names}
    for name in names:
        matrix[name][name] = 0.0

    for pair in pair_results:
        matrix[pair.model_a][pair.model_b] = pair.avg_chips_a
        matrix[pair.model_b][pair.model_a] = pair.avg_chips_b

    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model"] + names)
        for row_name in names:
            writer.writerow([row_name] + [matrix[row_name][col_name] for col_name in names])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run round-robin matches between AlphaHoldem checkpoints.")
    parser.add_argument("--agent-dir", default="checkpoints/iter500_smalltest/agent_pool",
                        help="Directory containing main_agent_iter_*.pt checkpoints.")
    parser.add_argument("--iterations", type=int, nargs="+", default=DEFAULT_ITERATIONS,
                        help="Checkpoint iterations to evaluate.")
    parser.add_argument("--config", default="configs/config_main.yaml",
                        help="Training config used to build the models.")
    parser.add_argument("--games", type=int, default=200,
                        help="Hands to play for each model pair.")
    parser.add_argument("--output-dir", default="round_robin_results",
                        help="Directory for JSON and CSV result files.")
    parser.add_argument("--device", default="cuda",
                        help="Device to use, for example cuda or cpu.")
    parser.add_argument("--seed", type=int, default=20260702,
                        help="Random seed for reproducible match order and action sampling.")
    parser.add_argument("--max-steps", type=int, default=128,
                        help="Maximum actions per hand before forcing a recorded timeout.")
    parser.add_argument("--deterministic", action="store_true",
                        help="Use argmax policy actions instead of sampling.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    requested_device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    config = load_config(Path(args.config))
    models = discover_models(Path(args.agent_dir), args.iterations)

    print(f"Loading {len(models)} models on {requested_device}...")
    loaded_models = {
        spec.name: load_model(Path(spec.path), config, requested_device)
        for spec in models
    }

    env = create_environment(config, seed=args.seed)
    all_hands: List[HandResult] = []
    pair_results: List[PairResult] = []
    total_pairs = len(models) * (len(models) - 1) // 2

    with torch.no_grad():
        with tqdm(total=total_pairs, desc="Model pairs") as progress:
            for i, spec_a in enumerate(models):
                for spec_b in models[i + 1:]:
                    pair_hands = []
                    for game_idx in range(args.games):
                        model_a_position = game_idx % 2
                        hand = play_hand(
                            env=env,
                            model_a=loaded_models[spec_a.name],
                            model_b=loaded_models[spec_b.name],
                            spec_a=spec_a,
                            spec_b=spec_b,
                            model_a_position=model_a_position,
                            device=requested_device,
                            deterministic=args.deterministic,
                            max_steps=args.max_steps,
                        )
                        pair_hands.append(hand)
                        all_hands.append(hand)

                    pair_results.append(summarize_pair(spec_a, spec_b, pair_hands))
                    progress.update(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    prefix = output_dir / f"round_robin_{timestamp}"

    model_summary = build_model_summary(models, pair_results)
    output_data = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(Path(args.config)),
        "agent_dir": str(Path(args.agent_dir)),
        "iterations": args.iterations,
        "games_per_pair": args.games,
        "device": str(requested_device),
        "deterministic": args.deterministic,
        "seed": args.seed,
        "models": [asdict(spec) for spec in models],
        "summary": model_summary,
        "pair_results": [asdict(result) for result in pair_results],
        "hands": [asdict(hand) for hand in all_hands],
    }

    json_path = prefix.with_suffix(".json")
    pair_csv_path = Path(f"{prefix}_pairs.csv")
    summary_csv_path = Path(f"{prefix}_summary.csv")
    matrix_csv_path = Path(f"{prefix}_avg_chips_matrix.csv")

    with json_path.open("w") as f:
        json.dump(output_data, f, indent=2)

    write_csv(pair_csv_path, [asdict(result) for result in pair_results], list(PairResult.__dataclass_fields__))
    write_csv(
        summary_csv_path,
        model_summary,
        ["model", "iteration", "games", "wins", "losses", "ties", "win_rate", "avg_chips", "total_chips"],
    )
    write_matrix(matrix_csv_path, models, pair_results)

    print("\nRound-robin complete.")
    print(f"JSON: {json_path}")
    print(f"Pairs CSV: {pair_csv_path}")
    print(f"Summary CSV: {summary_csv_path}")
    print(f"Avg chips matrix CSV: {matrix_csv_path}")
    print("\nLeaderboard:")
    for rank, row in enumerate(model_summary, start=1):
        print(
            f"{rank}. {row['model']}: win_rate={row['win_rate']:.3f}, "
            f"avg_chips={row['avg_chips']:.2f}, games={row['games']}"
        )


if __name__ == "__main__":
    main()
