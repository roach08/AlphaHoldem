#!/usr/bin/env python3
"""
Main validation script for AlphaHoldem.

Uses the proper evaluation module to test trained models
against various baselines with comprehensive metrics.
"""

import sys
import os
import argparse
import torch
import yaml
import logging
import json
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional

# Add project root to path
project_root = str(Path(__file__).parent.parent)
sys.path.insert(0, project_root)

from alphaholdem.models.network import AlphaHoldemNet
from alphaholdem.evaluation.evaluator import Evaluator
from alphaholdem.evaluation.baselines import create_baseline
from alphaholdem.evaluation.metrics import StatisticalAnalysis
from alphaholdem.environment.hunl_env import HUNLEnvironment


def setup_validation_logger(log_file: str = 'validation.log') -> logging.Logger:
    """Setup validation logger."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger('AlphaHoldemValidator')


def load_config(config_path: str = 'configs/config.yaml') -> Dict[str, Any]:
    """Load configuration."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_model(model_path: str, config: Dict[str, Any], device: str = 'cuda') -> AlphaHoldemNet:
    """Load trained model from checkpoint."""
    model_config = config['model']
    model = AlphaHoldemNet(
        card_channels=model_config['card_channels'],
        action_channels=model_config['action_channels'],
        conv_channels=model_config['conv_channels'],
        num_resnet_blocks=model_config['num_resnet_blocks'],
        fc_hidden_sizes=model_config['fc_hidden_sizes'],
        num_actions=model_config['num_actions'],
        dropout_rate=model_config['dropout_rate']
    )

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        # Standard checkpoint format
        model.load_state_dict(checkpoint['model_state_dict'])
        iterations = checkpoint.get('iteration', 'unknown')
    else:
        # Raw state_dict format (from agent pool)
        model.load_state_dict(checkpoint)
        iterations = 'unknown (agent pool model)'

    model.eval()
    model.to(device)

    return model, checkpoint


def get_available_baselines():
    """Get list of available baseline names for evaluation."""
    return ['random', 'call_station', 'tight_aggressive']


def json_default(value):
    """Convert common numeric/path values for JSON output."""
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def build_results_summary(results):
    """Build a compact summary for quick comparison between validation runs."""
    if not results:
        return {}

    best_result = max(results, key=lambda item: item["mbb_per_hand"])
    worst_result = min(results, key=lambda item: item["mbb_per_hand"])
    return {
        "opponents_evaluated": len(results),
        "mean_win_rate": sum(item["win_rate"] for item in results) / len(results),
        "mean_mbb_per_hand": sum(item["mbb_per_hand"] for item in results) / len(results),
        "best_opponent_result": {
            "opponent": best_result["opponent"],
            "win_rate": best_result["win_rate"],
            "mbb_per_hand": best_result["mbb_per_hand"],
        },
        "worst_opponent_result": {
            "opponent": worst_result["opponent"],
            "win_rate": worst_result["win_rate"],
            "mbb_per_hand": worst_result["mbb_per_hand"],
        },
    }


def save_results_csv(results, output_path):
    """Save baseline-level validation results as CSV."""
    csv_path = Path(output_path).with_suffix(".csv")
    fieldnames = [
        "opponent",
        "games",
        "wins",
        "win_rate",
        "avg_reward",
        "mbb_per_hand",
        "avg_game_length",
        "statistical_significance",
        "p_value",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow({key: result.get(key) for key in fieldnames})
    return csv_path


def main():
    """Main validation function."""
    parser = argparse.ArgumentParser(description='Validate AlphaHoldem model')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--games', type=int, default=100,
                       help='Number of games per baseline')
    parser.add_argument('--output', type=str, default='validation_results.json',
                       help='Output file for results')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')

    args = parser.parse_args()

    # Setup
    logger = setup_validation_logger()
    logger.info("🚀 Starting AlphaHoldem Model Validation")

    # Load configuration
    config = load_config(args.config)
    logger.info(f"📋 Configuration loaded from {args.config}")

    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"🖥️  Using device: {device}")

    # Load model
    if not os.path.exists(args.model):
        logger.error(f"❌ Model file not found: {args.model}")
        return

    model, checkpoint = load_model(args.model, config, device)
    logger.info(f"🧠 Model loaded from {args.model}")

    # Handle different checkpoint formats for logging
    if 'model_state_dict' in checkpoint:
        logger.info(f"📊 Model trained for {checkpoint.get('iteration', 'unknown')} iterations")
        if 'best_loss' in checkpoint:
            logger.info(f"🏆 Best training loss: {checkpoint['best_loss']:.4f}")
    else:
        logger.info(f"📊 Agent pool model (training iterations unknown)")

    # Create evaluator
    evaluator = Evaluator(config, device=device)
    logger.info("🎮 Evaluator created")

    # Get available baselines
    baseline_names = get_available_baselines()
    logger.info(f"🎯 Evaluating against {len(baseline_names)} baseline agents")

    # Use the proper Evaluator to evaluate the model
    logger.info("🎯 Starting comprehensive evaluation...")
    evaluation_results = evaluator.evaluate_model(
        model=model,
        baseline_names=baseline_names,
        num_games=args.games,
        save_results=False
    )

    # Convert results to validation format
    all_results = []

    for baseline_name, baseline_data in evaluation_results.items():
        if 'error' in baseline_data:
            logger.error(f"❌ Error evaluating against {baseline_name}: {baseline_data['error']}")
            continue

        metrics = baseline_data['metrics']
        significance = baseline_data['significance_test']

        # Convert to validation format (ensure JSON serializable)
        results = {
            'opponent': baseline_name.replace('_', ' ').title(),
            'description': f'{baseline_name} baseline agent',
            'games': int(baseline_data['games_played']),
            'wins': int(metrics.win_rate * baseline_data['games_played']),
            'win_rate': float(metrics.win_rate),
            'avg_reward': float(metrics.total_chips_won / baseline_data['games_played']),
            'mbb_per_hand': float(metrics.mbb_per_hand),
            'avg_game_length': float(metrics.total_hands / baseline_data['games_played']),
            'confidence_interval': [float(metrics.confidence_interval_95[0]), float(metrics.confidence_interval_95[1])],
            'statistical_significance': bool(significance['significant']),
            'p_value': float(significance['p_value']) if significance.get('p_value') is not None else None
        }

        all_results.append(results)

        # Log individual results
        logger.info(f"✅ Results vs {results['opponent']}:")
        logger.info(f"   Win Rate: {metrics.win_rate:.1%}")
        logger.info(f"   Avg Reward: {results['avg_reward']:.3f}")
        logger.info(f"   mBB/hand: {metrics.mbb_per_hand:.1f}")
        logger.info(f"   Avg Game Length: {results['avg_game_length']:.1f}")
        logger.info(f"   95% CI: [{metrics.confidence_interval_95[0]:.1f}, {metrics.confidence_interval_95[1]:.1f}]")
        logger.info(f"   Significant: {significance['significant']}")

    # Summary
    logger.info("\n" + "="*50)
    logger.info("📊 VALIDATION SUMMARY")
    logger.info("="*50)
    logger.info(f"Model: {args.model}")
    logger.info(f"Games per opponent: {args.games}")
    logger.info("")

    for result in all_results:
        logger.info(f"{result['opponent']:15} | "
                   f"Win Rate: {result['win_rate']:6.1%} | "
                   f"mBB/hand: {result['mbb_per_hand']:7.1f} | "
                   f"Avg Game Length: {result['avg_game_length']:5.1f}")

    # Save results
    output_data = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'model_path': args.model,
        'config_path': args.config,
        'games_per_opponent': args.games,
        'device': str(device),
        'model_info': {
            'iteration': checkpoint.get('iteration', 'unknown'),
            'best_loss': checkpoint.get('best_loss', 'unknown'),
            'parameters': sum(p.numel() for p in model.parameters())
        },
        'summary': build_results_summary(all_results),
        'results': all_results
    }

    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2, default=json_default)

    csv_path = save_results_csv(all_results, args.output)

    logger.info(f"\n💾 Results saved to: {args.output}")

    logger.info(f"CSV results saved to: {csv_path}")

    # Performance assessment
    logger.info("\n🎯 PERFORMANCE ASSESSMENT:")

    for result in all_results:
        opponent = result['opponent']
        win_rate = result['win_rate']
        mbb_rate = result['mbb_per_hand']

        if win_rate > 0.6:
            assessment = "🟢 EXCELLENT"
        elif win_rate > 0.5:
            assessment = "🟡 GOOD"
        elif win_rate > 0.4:
            assessment = "🟠 FAIR"
        else:
            assessment = "🔴 POOR"

        logger.info(f"vs {opponent:15}: {assessment} ({win_rate:.1%} win rate, {mbb_rate:+.1f} mBB/h)")

    logger.info("\n✅ Validation completed!")


if __name__ == "__main__":
    main()
