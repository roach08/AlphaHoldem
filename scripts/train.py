#!/usr/bin/env python3
"""
Integrated AlphaHoldem Training Script

Uses the proper SelfPlayTrainer class for comprehensive training with:
- Parallel self-play game generation
- K-Best agent pool with ELO ratings
- Trinal-Clip PPO loss function
- Experience buffer management
- Distributed training support
"""

import sys
import os
import argparse
import yaml
import logging
from pathlib import Path
from tqdm import tqdm

import random
import torch

# Add project root to path
project_root = str(Path(__file__).parent.parent)
sys.path.insert(0, project_root)

# Import with proper error handling
try:
    from alphaholdem.training.self_play import SelfPlayTrainer
    from alphaholdem.utils.logging import setup_logger
except ImportError as e:
    print(f"Import error: {e}")
    print("Falling back to basic training...")
    # We'll implement a fallback later if needed
    sys.exit(1)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train AlphaHoldem using integrated self-play system')

    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to configuration file')
    parser.add_argument('--iterations', type=int, default=None,
                        help='Number of training iterations (overrides config file)')
    parser.add_argument('--output-dir', type=str, default='./checkpoints',
                        help='Output directory for checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use for training')
    parser.add_argument('--log-level', type=str, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                        help='Logging level')

    return parser.parse_args()


def update_config_paths(config: dict, output_dir: str):
    """Update configuration paths to use specified output directory."""
    config['paths']['checkpoints_dir'] = output_dir
    config['paths']['models_dir'] = os.path.join(output_dir, 'agent_pool')
    config['paths']['logs_dir'] = os.path.join(output_dir, 'logs')

    # Create directories
    for path in config['paths'].values():
        Path(path).mkdir(parents=True, exist_ok=True)

    return config


def main():
    """Main training function."""
    args = parse_arguments()

    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger('AlphaHoldemTraining')

    logger.info("🚀 Starting AlphaHoldem Integrated Training")
    logger.info(f"📋 Configuration: {args.config}")
    logger.info(f"📁 Output directory: {args.output_dir}")
    logger.info(f"🖥️  Device: {args.device}")

    # Load and update configuration
    try:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)

        config = update_config_paths(config, args.output_dir)

        # Use iterations from config file if not specified in command line
        if args.iterations is None:
            iterations = config.get('training', {}).get('iterations', 1000)
            logger.info(f"🎯 Using iterations from config file: {iterations}")
        else:
            iterations = args.iterations
            config['training']['iterations'] = iterations
            logger.info(f"🎯 Using iterations from command line: {iterations}")

        # Save updated config to output directory
        config_path = os.path.join(args.output_dir, 'config.yaml')
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)

        logger.info(f"📋 Updated configuration saved to: {config_path}")

    except Exception as e:
        logger.error(f"❌ Failed to load configuration: {e}")
        return 1

    # Initialize trainer
    try:
        logger.info("🧠 Initializing SelfPlayTrainer...")
        trainer = SelfPlayTrainer(config_path, device=args.device)

        # Resume from checkpoint if specified
        if args.resume:
            logger.info(f"🔄 Resuming from checkpoint: {args.resume}")
            trainer.load_checkpoint(args.resume)

        logger.info("✅ Trainer initialized successfully")

    except Exception as e:
        logger.error(f"❌ Failed to initialize trainer: {e}")
        return 1

    # Start training
    try:
        logger.info(f"🎯 Starting training for {iterations} iterations...")
        start_time = time.time()

        trainer.train(iterations)

        end_time = time.time()
        training_time = end_time - start_time

        logger.info(f"✅ Training completed successfully!")
        logger.info(f"⏱️  Total training time: {training_time:.1f} seconds")
        logger.info(f"📊 Average time per iteration: {training_time/args.iterations:.2f} seconds")

        # Log final statistics
        pool_stats = trainer.agent_pool.get_pool_statistics()
        if pool_stats['pool_size'] > 0:
            logger.info(f"🏆 Final agent pool statistics:")
            logger.info(f"   Pool size: {pool_stats['pool_size']}")
            logger.info(f"   Average ELO: {pool_stats['average_rating']:.1f}")
            logger.info(f"   Max ELO: {pool_stats['max_rating']:.1f}")
            logger.info(f"   Total games: {pool_stats['total_games']}")

        logger.info(f"📁 Checkpoints saved to: {args.output_dir}")

    except KeyboardInterrupt:
        logger.info("⏹️  Training interrupted by user")
        return 130
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 1

    return 0


if __name__ == "__main__":
    import time
    exit_code = main()
    sys.exit(exit_code)
