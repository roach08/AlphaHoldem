"""
Metrics tracking and evaluation utilities for AlphaHoldem.

Provides comprehensive metrics collection, analysis, and reporting
for training progress and model performance.
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Any, Tuple
from collections import defaultdict, deque
import time
import json
from dataclasses import dataclass, asdict


@dataclass
class GameResult:
    """Result of a single poker game."""
    player_id: int
    opponent_id: str
    result: float  # 1.0 = win, 0.5 = tie, 0.0 = loss
    chips_won: float
    hands_played: int
    game_duration: float
    final_stacks: List[float]


@dataclass
class TrainingMetrics:
    """Training metrics for a single iteration."""
    iteration: int = 0
    total_loss: Optional[float] = None
    policy_loss: Optional[float] = None
    value_loss: Optional[float] = None
    entropy: Optional[float] = None
    grad_norm: Optional[float] = None
    learning_rate: float = 0.0
    games_played: int = 0
    win_rate: float = 0.0
    average_reward: float = 0.0
    rollout_size: int = 0
    training_time: float = 0.0


class MetricsTracker:
    """
    Comprehensive metrics tracking system for AlphaHoldem training.
    
    Tracks training progress, game performance, and model statistics.
    """
    
    def __init__(self, window_size: int = 1000):
        self.window_size = window_size
        
        # Training metrics
        self.training_history: List[TrainingMetrics] = []
        self.loss_history = deque(maxlen=window_size)
        self.reward_history = deque(maxlen=window_size)
        self.win_rate_history = deque(maxlen=window_size)
        
        # Game results
        self.game_results: List[GameResult] = []
        self.recent_games = deque(maxlen=window_size)
        
        # Performance metrics
        self.performance_stats = defaultdict(list)
        
        # ELO tracking
        self.elo_history = []
        
        # Timing
        self.start_time = time.time()
        self.last_update_time = time.time()
        
    def update_training_metrics(self, metrics: Dict[str, float], iteration: int):
        """Update training metrics."""
        training_metric = TrainingMetrics(
            iteration=iteration,
            total_loss=metrics.get('total_loss'),
            policy_loss=metrics.get('policy_loss'),
            value_loss=metrics.get('value_loss'),
            entropy=metrics.get('entropy'),
            grad_norm=metrics.get('grad_norm'),
            learning_rate=metrics.get('learning_rate', 0.0),
            games_played=metrics.get('games_played', 0),
            win_rate=metrics.get('win_rate', 0.0),
            average_reward=metrics.get('average_reward', 0.0),
            rollout_size=metrics.get('rollout_size', 0),
            training_time=time.time() - self.last_update_time
        )
        
        self.training_history.append(training_metric)
        
        # Update rolling windows
        if metrics.get('total_loss') is not None:
            self.loss_history.append(metrics.get('total_loss'))
        self.reward_history.append(metrics.get('average_reward', 0.0))
        self.win_rate_history.append(metrics.get('win_rate', 0.0))
        
        self.last_update_time = time.time()
    
    def add_game_result(self, result: GameResult):
        """Add a game result."""
        self.game_results.append(result)
        self.recent_games.append(result)
    
    def add_performance_stat(self, name: str, value: float):
        """Add a performance statistic."""
        self.performance_stats[name].append(value)
        
        # Keep only recent values
        if len(self.performance_stats[name]) > self.window_size:
            self.performance_stats[name] = self.performance_stats[name][-self.window_size:]
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get summary of training progress."""
        if not self.training_history:
            return {}
        
        recent_metrics = self.training_history[-min(100, len(self.training_history)):]
        
        recent_losses = [m.total_loss for m in recent_metrics if m.total_loss is not None and np.isfinite(m.total_loss)]

        elapsed_hours = max((time.time() - self.start_time) / 3600, 1e-12)

        return {
            'total_iterations': len(self.training_history),
            'current_loss': recent_losses[-1] if recent_losses else None,
            'average_loss_recent': np.mean(recent_losses) if recent_losses else None,
            'loss_trend': self._calculate_trend(recent_losses) if recent_losses else "stable",
            'current_win_rate': recent_metrics[-1].win_rate if recent_metrics else 0.0,
            'average_win_rate_recent': np.mean([m.win_rate for m in recent_metrics]),
            'total_games_played': sum(m.games_played for m in self.training_history),
            'training_time_hours': elapsed_hours,
            'iterations_per_hour': len(self.training_history) / elapsed_hours
        }
    
    def get_game_performance(self) -> Dict[str, Any]:
        """Get game performance statistics."""
        if not self.recent_games:
            return {}
        
        recent_results = list(self.recent_games)
        
        # Calculate statistics
        win_rate = np.mean([r.result for r in recent_results])
        avg_chips_won = np.mean([r.chips_won for r in recent_results])
        avg_hands_per_game = np.mean([r.hands_played for r in recent_results])
        avg_game_duration = np.mean([r.game_duration for r in recent_results])
        
        # Milli-big-blinds per hand calculation
        total_chips = sum(r.chips_won for r in recent_results)
        total_hands = sum(r.hands_played for r in recent_results)
        mbb_per_hand = (total_chips / total_hands * 1000) if total_hands > 0 else 0.0
        
        return {
            'games_played': len(recent_results),
            'win_rate': win_rate,
            'average_chips_won': avg_chips_won,
            'mbb_per_hand': mbb_per_hand,
            'average_hands_per_game': avg_hands_per_game,
            'average_game_duration': avg_game_duration,
            'total_chips_won': total_chips,
            'total_hands_played': total_hands
        }
    
    def get_performance_stats(self) -> Dict[str, Dict[str, float]]:
        """Get performance statistics summary."""
        stats = {}
        
        for name, values in self.performance_stats.items():
            if values:
                stats[name] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'count': len(values),
                    'recent': values[-1] if values else 0.0
                }
        
        return stats
    
    def get_latest_metrics(self) -> Dict[str, float]:
        """Get the most recent metrics."""
        if not self.training_history:
            return {}
        
        latest = self.training_history[-1]
        return asdict(latest)
    
    def calculate_elo_progression(self, agent_pool_stats: Dict[str, Any]) -> Dict[str, float]:
        """Calculate ELO progression statistics."""
        if 'agents' not in agent_pool_stats:
            return {}
        
        agents = agent_pool_stats['agents']
        if not agents:
            return {}
        
        # Find main agent (most recent)
        main_agent = max(agents, key=lambda x: x['iteration'])
        
        elo_stats = {
            'current_elo': main_agent['rating'],
            'pool_average_elo': agent_pool_stats.get('average_rating', 0.0),
            'elo_rank': sum(1 for agent in agents if agent['rating'] > main_agent['rating']) + 1,
            'total_agents': len(agents)
        }
        
        # Track ELO history
        self.elo_history.append({
            'iteration': len(self.training_history),
            'elo': main_agent['rating'],
            'timestamp': time.time()
        })
        
        return elo_stats
    
    def _calculate_trend(self, values: List[float]) -> str:
        """Calculate trend direction for a list of values."""
        if len(values) < 2:
            return "stable"
        
        # Simple linear regression slope
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]
        
        if slope > 0.01:
            return "increasing"
        elif slope < -0.01:
            return "decreasing"
        else:
            return "stable"
    
    def export_metrics(self, filepath: str):
        """Export all metrics to JSON file."""
        export_data = {
            'training_history': [asdict(m) for m in self.training_history],
            'game_results': [asdict(r) for r in self.game_results],
            'performance_stats': dict(self.performance_stats),
            'elo_history': self.elo_history,
            'summary': {
                'training_summary': self.get_training_summary(),
                'game_performance': self.get_game_performance(),
                'performance_stats': self.get_performance_stats()
            },
            'export_timestamp': time.time()
        }
        
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)

    def state_dict(self) -> Dict[str, Any]:
        """Return a checkpoint-friendly metrics state."""
        return {
            'training_history': [asdict(m) for m in self.training_history],
            'game_results': [asdict(r) for r in self.game_results],
            'performance_stats': dict(self.performance_stats),
            'elo_history': self.elo_history,
            'start_time': self.start_time,
            'last_update_time': self.last_update_time,
        }

    def load_state_dict(self, state: Dict[str, Any]):
        """Restore metrics from a checkpoint-friendly state."""
        self.training_history = [
            TrainingMetrics(**m) for m in state.get('training_history', [])
        ]
        self.game_results = [
            GameResult(**r) for r in state.get('game_results', [])
        ]
        self.recent_games = deque(self.game_results[-self.window_size:], maxlen=self.window_size)
        self.performance_stats = defaultdict(list, state.get('performance_stats', {}))
        self.elo_history = state.get('elo_history', [])
        self.start_time = state.get('start_time', time.time())
        self.last_update_time = state.get('last_update_time', time.time())

        self.loss_history.clear()
        self.reward_history.clear()
        self.win_rate_history.clear()
        for metric in self.training_history[-self.window_size:]:
            if metric.total_loss is not None and np.isfinite(metric.total_loss):
                self.loss_history.append(metric.total_loss)
            self.reward_history.append(metric.average_reward)
            self.win_rate_history.append(metric.win_rate)
    
    def import_metrics(self, filepath: str):
        """Import metrics from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Reconstruct training history
        self.training_history = [
            TrainingMetrics(**m) for m in data.get('training_history', [])
        ]
        
        # Reconstruct game results
        self.game_results = [
            GameResult(**r) for r in data.get('game_results', [])
        ]
        
        # Reconstruct performance stats
        self.performance_stats = defaultdict(list, data.get('performance_stats', {}))
        
        # Reconstruct ELO history
        self.elo_history = data.get('elo_history', [])

        self.loss_history.clear()
        self.reward_history.clear()
        self.win_rate_history.clear()
        for metric in self.training_history[-self.window_size:]:
            if metric.total_loss is not None and np.isfinite(metric.total_loss):
                self.loss_history.append(metric.total_loss)
            self.reward_history.append(metric.average_reward)
            self.win_rate_history.append(metric.win_rate)

    def plot_training_curves(self, filepath: str):
        """Plot iteration-level loss, reward, and win-rate curves."""
        if not self.training_history:
            return

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        iterations = np.array([m.iteration for m in self.training_history])

        def series(name: str):
            values = []
            mask = []
            for metric in self.training_history:
                value = getattr(metric, name)
                valid = value is not None and np.isfinite(value)
                values.append(value if valid else np.nan)
                mask.append(valid)
            return np.array(values, dtype=float), np.array(mask, dtype=bool)

        total_loss, total_mask = series('total_loss')
        policy_loss, policy_mask = series('policy_loss')
        value_loss, value_mask = series('value_loss')
        rewards = np.array([m.average_reward for m in self.training_history], dtype=float)
        win_rates = np.array([m.win_rate for m in self.training_history], dtype=float)

        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

        if total_mask.any():
            axes[0].plot(iterations[total_mask], total_loss[total_mask], label='total_loss')
        if policy_mask.any():
            axes[0].plot(iterations[policy_mask], policy_loss[policy_mask], label='policy_loss')
        if value_mask.any():
            axes[0].plot(iterations[value_mask], value_loss[value_mask], label='value_loss')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(iterations, rewards, label='average_reward', color='tab:green')
        axes[1].set_ylabel('Average Reward')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(iterations, win_rates, label='win_rate', color='tab:orange')
        axes[2].set_ylabel('Win Rate')
        axes[2].set_xlabel('Iteration')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(filepath, dpi=150)
        plt.close(fig)
    
    def reset(self):
        """Reset all metrics."""
        self.training_history.clear()
        self.game_results.clear()
        self.recent_games.clear()
        self.loss_history.clear()
        self.reward_history.clear()
        self.win_rate_history.clear()
        self.performance_stats.clear()
        self.elo_history.clear()
        self.start_time = time.time()
        self.last_update_time = time.time()


class EvaluationMetrics:
    """Specialized metrics for model evaluation."""
    
    def __init__(self):
        self.baseline_results = {}  # Results against different baselines
        self.confidence_intervals = {}
        
    def add_baseline_result(self, baseline_name: str, results: List[GameResult]):
        """Add results against a specific baseline."""
        self.baseline_results[baseline_name] = results
        
        # Calculate confidence interval
        if results:
            win_rates = [r.result for r in results]
            mean_win_rate = np.mean(win_rates)
            std_error = np.std(win_rates) / np.sqrt(len(win_rates))
            
            # 95% confidence interval
            ci_95 = 1.96 * std_error
            
            self.confidence_intervals[baseline_name] = {
                'mean': mean_win_rate,
                'ci_lower': mean_win_rate - ci_95,
                'ci_upper': mean_win_rate + ci_95,
                'std_error': std_error,
                'sample_size': len(results)
            }
    
    def get_evaluation_summary(self) -> Dict[str, Any]:
        """Get comprehensive evaluation summary."""
        summary = {}
        
        for baseline, results in self.baseline_results.items():
            if not results:
                continue
            
            chips_won = [r.chips_won for r in results]
            hands_played = [r.hands_played for r in results]
            
            total_chips = sum(chips_won)
            total_hands = sum(hands_played)
            mbb_per_hand = (total_chips / total_hands * 1000) if total_hands > 0 else 0.0
            
            summary[baseline] = {
                'games_played': len(results),
                'win_rate': np.mean([r.result for r in results]),
                'mbb_per_hand': mbb_per_hand,
                'total_chips_won': total_chips,
                'confidence_interval': self.confidence_intervals.get(baseline, {}),
                'statistical_significance': self._test_significance(results)
            }
        
        return summary
    
    def _test_significance(self, results: List[GameResult]) -> Dict[str, Any]:
        """Test statistical significance of results."""
        if len(results) < 30:
            return {'significant': False, 'reason': 'insufficient_sample_size'}
        
        win_rates = [r.result for r in results]
        mean_win_rate = np.mean(win_rates)
        
        # Test against null hypothesis of 50% win rate
        from scipy import stats
        t_stat, p_value = stats.ttest_1samp(win_rates, 0.5)
        
        return {
            'significant': p_value < 0.05,
            'p_value': p_value,
            't_statistic': t_stat,
            'effect_size': (mean_win_rate - 0.5) / np.std(win_rates)
        }
