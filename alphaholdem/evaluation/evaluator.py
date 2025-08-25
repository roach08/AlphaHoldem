"""
Main evaluation system for AlphaHoldem.

Coordinates evaluation against baselines, manages test games,
and provides comprehensive performance analysis.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
import time
import logging
from pathlib import Path
import json
from tqdm import tqdm

from ..models.network import AlphaHoldemNet
from ..environment.hunl_env import HUNLEnvironment
from .baselines import BaselineAgent, create_baseline
from .metrics import StatisticalAnalysis, GameResult, PokerMetrics
from ..utils.logging import setup_logger


class Evaluator:
    """
    Main evaluation system for AlphaHoldem.
    
    Manages evaluation against various baselines and provides
    comprehensive performance analysis.
    """
    
    def __init__(self, config: Dict[str, Any], device: str = 'cuda'):
        self.config = config
        self.device = device
        
        # Initialize environment
        self.env = HUNLEnvironment(
            starting_chips=config['environment']['starting_chips'],
            big_blind=config['environment']['big_blind'],
            small_blind=config['environment']['small_blind'],
            normalize_rewards=config['environment']['normalize_rewards'],
            reward_scale=config['environment']['reward_scale']
        )
        
        # Statistical analysis
        self.stats_analyzer = StatisticalAnalysis(
            big_blind=config['environment']['big_blind']
        )
        
        # Logging
        self.logger = setup_logger('Evaluator', config['paths']['logs_dir'])
        
        # Results storage
        self.evaluation_results = {}
        
    def evaluate_model(self, model: AlphaHoldemNet, 
                      baseline_names: List[str],
                      num_games: int = 1000,
                      save_results: bool = True) -> Dict[str, Any]:
        """
        Evaluate model against multiple baselines.
        
        Args:
            model: AlphaHoldem model to evaluate
            baseline_names: List of baseline names to evaluate against
            num_games: Number of games to play against each baseline
            save_results: Whether to save results to disk
            
        Returns:
            Comprehensive evaluation results
        """
        self.logger.info(f"Starting evaluation against {len(baseline_names)} baselines")
        self.logger.info(f"Playing {num_games} games against each baseline")
        
        model.eval()
        evaluation_results = {}
        
        for baseline_name in baseline_names:
            self.logger.info(f"Evaluating against {baseline_name}")
            
            try:
                # Create baseline agent
                baseline = create_baseline(baseline_name)
                
                # Play games
                results = self._play_games_against_baseline(
                    model, baseline, num_games
                )
                
                # Calculate metrics
                metrics = self.stats_analyzer.calculate_comprehensive_metrics(results)
                
                # Statistical significance test
                significance_test = self.stats_analyzer.test_statistical_significance(results)
                
                evaluation_results[baseline_name] = {
                    'metrics': metrics,
                    'significance_test': significance_test,
                    'raw_results': results,
                    'games_played': len(results)
                }
                
                self.logger.info(f"Results vs {baseline_name}:")
                self.logger.info(f"  mbb/h: {metrics.mbb_per_hand:.2f} ±{metrics.standard_error:.2f}")
                self.logger.info(f"  Win rate: {metrics.win_rate:.3f}")
                self.logger.info(f"  95% CI: [{metrics.confidence_interval_95[0]:.2f}, {metrics.confidence_interval_95[1]:.2f}]")
                self.logger.info(f"  Significant: {significance_test['significant']}")
                
            except Exception as e:
                self.logger.error(f"Error evaluating against {baseline_name}: {e}")
                evaluation_results[baseline_name] = {
                    'error': str(e),
                    'games_played': 0
                }
        
        # Store results
        self.evaluation_results.update(evaluation_results)
        
        # Save results if requested
        if save_results:
            self._save_evaluation_results(evaluation_results)
        
        return evaluation_results
    
    def _play_games_against_baseline(self, model: AlphaHoldemNet,
                                   baseline: BaselineAgent,
                                   num_games: int) -> List[GameResult]:
        """Play multiple games against a baseline agent."""
        results = []
        
        with torch.no_grad():
            for game_idx in tqdm(range(num_games), desc=f"Playing vs {baseline.name}"):
                # Randomly assign positions
                model_position = np.random.randint(2)
                
                # Play single game
                result = self._play_single_game(model, baseline, model_position)
                results.append(result)
                
                # Reset baseline for next game
                baseline.reset()
        
        return results
    
    def _play_single_game(self, model: AlphaHoldemNet, baseline: BaselineAgent,
                         model_position: int) -> GameResult:
        """Play a single game between model and baseline."""
        # Reset environment
        observation = self.env.reset()
        
        # Game tracking
        start_time = time.time()
        starting_stack = self.env.game.player_stacks[model_position]

        done = False
        step_count = 0
        max_steps = 128  # Prevent infinite games

        while not done and step_count < max_steps:
            current_player = self.env.current_player
            legal_actions = self.env.get_legal_actions()

            if not legal_actions:
                break

            if current_player == model_position:
                # Model's turn - use same approach as working validation script
                card_tensor, action_tensor = observation

                with torch.no_grad():
                    card_batch = torch.FloatTensor(card_tensor).unsqueeze(0).to(self.device)
                    action_batch = torch.FloatTensor(action_tensor).unsqueeze(0).to(self.device)

                    policy_logits, value = model(card_batch, action_batch)

                    # Mask illegal actions
                    masked_logits = policy_logits.clone()
                    for i in range(len(masked_logits[0])):
                        if i not in legal_actions:
                            masked_logits[0][i] = float('-inf')

                    # Sample action
                    action_probs = torch.softmax(masked_logits, dim=-1)
                    action_dist = torch.distributions.Categorical(action_probs)
                    action = action_dist.sample().item()

            else:
                # Baseline's turn
                action = baseline.get_action(observation, legal_actions)

            # Execute action
            observation, reward, done, info = self.env.step(action)
            step_count += 1

        # Calculate result using episode rewards (not stack difference)
        episode_rewards = info.get('episode_rewards', [0, 0])
        chips_won = episode_rewards[model_position]
        game_duration = time.time() - start_time

        # Use hand_count from info (this is the actual number of hands played)
        hands_played = info.get('hand_count', 1)

        # Get final stacks for reference
        final_stacks = info.get('final_stacks', self.env.game.player_stacks)
        final_stack = final_stacks[model_position]

        return GameResult(
            chips_won=chips_won,
            hands_played=hands_played,
            game_duration=game_duration,
            final_stack=final_stack,
            starting_stack=starting_stack,
            big_blind=self.config['environment']['big_blind']
        )
    
    def benchmark_inference_speed(self, model: AlphaHoldemNet,
                                 num_inferences: int = 1000) -> Dict[str, float]:
        """Benchmark model inference speed."""
        self.logger.info(f"Benchmarking inference speed with {num_inferences} inferences")
        
        model.eval()
        
        # Create dummy inputs
        card_tensor = torch.randn(1, 7, 4, 13, device=self.device)
        action_tensor = torch.randn(1, 24, 4, 9, device=self.device)
        action_mask = torch.ones(1, 9, device=self.device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(10):
                _ = model.forward(card_tensor, action_tensor, action_mask)
        
        # Synchronize GPU
        if self.device.startswith('cuda'):
            torch.cuda.synchronize()
        
        # Benchmark
        start_time = time.time()
        
        with torch.no_grad():
            for _ in range(num_inferences):
                _ = model.forward(card_tensor, action_tensor, action_mask)
        
        if self.device.startswith('cuda'):
            torch.cuda.synchronize()
        
        end_time = time.time()
        
        # Calculate metrics
        total_time = end_time - start_time
        avg_time_ms = (total_time / num_inferences) * 1000
        inferences_per_second = num_inferences / total_time
        
        benchmark_results = {
            'total_time_seconds': total_time,
            'average_time_ms': avg_time_ms,
            'inferences_per_second': inferences_per_second,
            'num_inferences': num_inferences,
            'device': self.device
        }
        
        self.logger.info(f"Inference benchmark results:")
        self.logger.info(f"  Average time: {avg_time_ms:.2f} ms")
        self.logger.info(f"  Throughput: {inferences_per_second:.1f} inferences/sec")
        
        return benchmark_results
    
    def generate_evaluation_report(self, evaluation_results: Optional[Dict] = None) -> str:
        """Generate comprehensive evaluation report."""
        if evaluation_results is None:
            evaluation_results = self.evaluation_results
        
        if not evaluation_results:
            return "No evaluation results available."
        
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("AlphaHoldem Evaluation Report")
        report_lines.append("=" * 60)
        report_lines.append("")
        
        # Summary table
        report_lines.append("Performance Summary:")
        report_lines.append("-" * 40)
        report_lines.append(f"{'Baseline':<15} {'mbb/h':<10} {'Win Rate':<10} {'Games':<8} {'Significant'}")
        report_lines.append("-" * 40)
        
        for baseline_name, results in evaluation_results.items():
            if 'error' in results:
                report_lines.append(f"{baseline_name:<15} {'ERROR':<10} {'N/A':<10} {'0':<8} {'N/A'}")
                continue
            
            metrics = results['metrics']
            significance = results['significance_test']['significant']
            
            report_lines.append(
                f"{baseline_name:<15} "
                f"{metrics.mbb_per_hand:>7.2f}   "
                f"{metrics.win_rate:>7.3f}   "
                f"{metrics.games_played:>5d}   "
                f"{'Yes' if significance else 'No'}"
            )
        
        report_lines.append("-" * 40)
        report_lines.append("")
        
        # Detailed results for each baseline
        for baseline_name, results in evaluation_results.items():
            if 'error' in results:
                report_lines.append(f"Error evaluating {baseline_name}: {results['error']}")
                report_lines.append("")
                continue
            
            metrics = results['metrics']
            significance = results['significance_test']
            
            report_lines.append(f"Detailed Results vs {baseline_name}:")
            report_lines.append(f"  Performance:")
            report_lines.append(f"    mbb/h: {metrics.mbb_per_hand:.2f} ±{metrics.standard_error:.2f}")
            report_lines.append(f"    95% CI: [{metrics.confidence_interval_95[0]:.2f}, {metrics.confidence_interval_95[1]:.2f}]")
            report_lines.append(f"    Win Rate: {metrics.win_rate:.3f}")
            report_lines.append(f"    Sharpe Ratio: {metrics.sharpe_ratio:.3f}")
            report_lines.append(f"    Max Drawdown: {metrics.max_drawdown:.2f} mbb")
            report_lines.append(f"  Statistics:")
            report_lines.append(f"    Games Played: {metrics.games_played}")
            report_lines.append(f"    Total Hands: {metrics.total_hands}")
            report_lines.append(f"    Total Chips Won: {metrics.total_chips_won:.0f}")
            report_lines.append(f"    Variance: {metrics.variance:.2f}")
            report_lines.append(f"  Significance Test:")
            report_lines.append(f"    Significant: {significance['significant']}")
            report_lines.append(f"    p-value: {significance['p_value']:.6f}")
            report_lines.append(f"    t-statistic: {significance['t_statistic']:.3f}")
            report_lines.append("")
        
        return "\n".join(report_lines)
    
    def _save_evaluation_results(self, results: Dict[str, Any]):
        """Save evaluation results to disk."""
        timestamp = int(time.time())
        results_file = Path(self.config['paths']['logs_dir']) / f"evaluation_results_{timestamp}.json"
        
        # Convert results to JSON-serializable format
        serializable_results = {}
        for baseline_name, baseline_results in results.items():
            if 'error' in baseline_results:
                serializable_results[baseline_name] = baseline_results
                continue
            
            # Convert metrics and results to dictionaries
            metrics = baseline_results['metrics']
            serializable_results[baseline_name] = {
                'metrics': {
                    'mbb_per_hand': metrics.mbb_per_hand,
                    'win_rate': metrics.win_rate,
                    'total_hands': metrics.total_hands,
                    'total_chips_won': metrics.total_chips_won,
                    'confidence_interval_95': metrics.confidence_interval_95,
                    'standard_error': metrics.standard_error,
                    'variance': metrics.variance,
                    'sharpe_ratio': metrics.sharpe_ratio,
                    'max_drawdown': metrics.max_drawdown,
                    'games_played': metrics.games_played
                },
                'significance_test': baseline_results['significance_test'],
                'games_played': baseline_results['games_played']
            }
        
        # Save to file
        with open(results_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        self.logger.info(f"Evaluation results saved to {results_file}")
        
        # Also save human-readable report
        report_file = Path(self.config['paths']['logs_dir']) / f"evaluation_report_{timestamp}.txt"
        report = self.generate_evaluation_report(results)
        
        with open(report_file, 'w') as f:
            f.write(report)
        
        self.logger.info(f"Evaluation report saved to {report_file}")
