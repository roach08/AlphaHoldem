"""
Poker-specific evaluation metrics and statistical analysis.

Implements milli-big-blinds per hand (mbb/h), confidence intervals,
and other poker performance metrics.
"""

import numpy as np
import scipy.stats as stats
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
import math


@dataclass
class GameResult:
    """Result of a single poker game."""
    chips_won: float
    hands_played: int
    game_duration: float
    final_stack: float
    starting_stack: float
    big_blind: int = 100


@dataclass
class PokerMetrics:
    """Comprehensive poker performance metrics."""
    mbb_per_hand: float
    win_rate: float
    total_hands: int
    total_chips_won: float
    confidence_interval_95: Tuple[float, float]
    standard_error: float
    variance: float
    sharpe_ratio: float
    max_drawdown: float
    games_played: int


class StatisticalAnalysis:
    """Statistical analysis tools for poker results."""
    
    def __init__(self, big_blind: int = 100):
        self.big_blind = big_blind
    
    def calculate_mbb_per_hand(self, results: List[GameResult]) -> float:
        """
        Calculate milli-big-blinds per hand.
        
        Args:
            results: List of game results
            
        Returns:
            mbb/h value
        """
        if not results:
            return 0.0
        
        total_chips_won = sum(r.chips_won for r in results)
        total_hands = sum(r.hands_played for r in results)
        
        if total_hands == 0:
            return 0.0
        
        # Convert to milli-big-blinds per hand
        bb_per_hand = total_chips_won / (total_hands * self.big_blind)
        mbb_per_hand = bb_per_hand * 1000
        
        return mbb_per_hand
    
    def calculate_confidence_interval(self, results: List[GameResult], 
                                    confidence_level: float = 0.95) -> Tuple[float, float]:
        """
        Calculate confidence interval for mbb/h.
        
        Args:
            results: List of game results
            confidence_level: Confidence level (default 0.95 for 95% CI)
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        if len(results) < 2:
            return (0.0, 0.0)
        
        # Calculate mbb/h for each game
        mbb_values = []
        for result in results:
            if result.hands_played > 0:
                game_mbb = (result.chips_won / (result.hands_played * self.big_blind)) * 1000
                mbb_values.append(game_mbb)
        
        if not mbb_values:
            return (0.0, 0.0)
        
        # Calculate confidence interval
        mean_mbb = np.mean(mbb_values)
        std_error = stats.sem(mbb_values)  # Standard error of the mean
        
        # t-distribution for small samples, normal for large samples
        if len(mbb_values) < 30:
            t_value = stats.t.ppf((1 + confidence_level) / 2, len(mbb_values) - 1)
            margin_error = t_value * std_error
        else:
            z_value = stats.norm.ppf((1 + confidence_level) / 2)
            margin_error = z_value * std_error
        
        lower_bound = mean_mbb - margin_error
        upper_bound = mean_mbb + margin_error
        
        return (lower_bound, upper_bound)
    
    def calculate_win_rate(self, results: List[GameResult]) -> float:
        """Calculate win rate (fraction of games won)."""
        if not results:
            return 0.0
        
        wins = sum(1 for r in results if r.chips_won > 0)
        return wins / len(results)
    
    def calculate_sharpe_ratio(self, results: List[GameResult]) -> float:
        """
        Calculate Sharpe ratio for risk-adjusted performance.
        
        Args:
            results: List of game results
            
        Returns:
            Sharpe ratio
        """
        if len(results) < 2:
            return 0.0
        
        # Calculate returns (mbb/h for each game)
        returns = []
        for result in results:
            if result.hands_played > 0:
                game_return = (result.chips_won / (result.hands_played * self.big_blind)) * 1000
                returns.append(game_return)
        
        if not returns:
            return 0.0
        
        mean_return = np.mean(returns)
        std_return = np.std(returns, ddof=1)
        
        if std_return == 0:
            return 0.0
        
        # Sharpe ratio (assuming risk-free rate = 0)
        sharpe_ratio = mean_return / std_return
        return sharpe_ratio
    
    def calculate_max_drawdown(self, results: List[GameResult]) -> float:
        """
        Calculate maximum drawdown in mbb.
        
        Args:
            results: List of game results (in chronological order)
            
        Returns:
            Maximum drawdown in mbb
        """
        if not results:
            return 0.0
        
        # Calculate cumulative chips won
        cumulative_chips = 0
        peak_chips = 0
        max_drawdown = 0
        
        for result in results:
            cumulative_chips += result.chips_won
            
            # Update peak
            if cumulative_chips > peak_chips:
                peak_chips = cumulative_chips
            
            # Calculate current drawdown
            current_drawdown = peak_chips - cumulative_chips
            
            # Update max drawdown
            if current_drawdown > max_drawdown:
                max_drawdown = current_drawdown
        
        # Convert to mbb
        max_drawdown_mbb = (max_drawdown / self.big_blind) * 1000
        return max_drawdown_mbb
    
    def calculate_variance(self, results: List[GameResult]) -> float:
        """Calculate variance in mbb/h."""
        if len(results) < 2:
            return 0.0
        
        mbb_values = []
        for result in results:
            if result.hands_played > 0:
                game_mbb = (result.chips_won / (result.hands_played * self.big_blind)) * 1000
                mbb_values.append(game_mbb)
        
        if not mbb_values:
            return 0.0
        
        return np.var(mbb_values, ddof=1)
    
    def test_statistical_significance(self, results: List[GameResult], 
                                    null_hypothesis: float = 0.0) -> Dict[str, Any]:
        """
        Test statistical significance against null hypothesis.
        
        Args:
            results: List of game results
            null_hypothesis: Null hypothesis value for mbb/h (default 0.0)
            
        Returns:
            Dictionary with test results
        """
        if len(results) < 2:
            return {
                'significant': False,
                'p_value': 1.0,
                't_statistic': 0.0,
                'sample_size': len(results),
                'reason': 'insufficient_sample_size'
            }
        
        # Calculate mbb/h for each game
        mbb_values = []
        for result in results:
            if result.hands_played > 0:
                game_mbb = (result.chips_won / (result.hands_played * self.big_blind)) * 1000
                mbb_values.append(game_mbb)
        
        if not mbb_values:
            return {
                'significant': False,
                'p_value': 1.0,
                't_statistic': 0.0,
                'sample_size': 0,
                'reason': 'no_valid_games'
            }
        
        # One-sample t-test
        t_statistic, p_value = stats.ttest_1samp(mbb_values, null_hypothesis)
        
        # Effect size (Cohen's d)
        mean_mbb = np.mean(mbb_values)
        std_mbb = np.std(mbb_values, ddof=1)
        cohens_d = (mean_mbb - null_hypothesis) / std_mbb if std_mbb > 0 else 0.0
        
        return {
            'significant': p_value < 0.05,
            'p_value': p_value,
            't_statistic': t_statistic,
            'cohens_d': cohens_d,
            'sample_size': len(mbb_values),
            'mean_mbb': mean_mbb,
            'std_mbb': std_mbb
        }
    
    def calculate_comprehensive_metrics(self, results: List[GameResult]) -> PokerMetrics:
        """
        Calculate comprehensive poker metrics.
        
        Args:
            results: List of game results
            
        Returns:
            PokerMetrics object with all calculated metrics
        """
        if not results:
            return PokerMetrics(
                mbb_per_hand=0.0,
                win_rate=0.0,
                total_hands=0,
                total_chips_won=0.0,
                confidence_interval_95=(0.0, 0.0),
                standard_error=0.0,
                variance=0.0,
                sharpe_ratio=0.0,
                max_drawdown=0.0,
                games_played=0
            )
        
        # Calculate all metrics
        mbb_per_hand = self.calculate_mbb_per_hand(results)
        win_rate = self.calculate_win_rate(results)
        total_hands = sum(r.hands_played for r in results)
        total_chips_won = sum(r.chips_won for r in results)
        confidence_interval_95 = self.calculate_confidence_interval(results)
        variance = self.calculate_variance(results)
        sharpe_ratio = self.calculate_sharpe_ratio(results)
        max_drawdown = self.calculate_max_drawdown(results)
        
        # Calculate standard error
        if len(results) > 1:
            mbb_values = []
            for result in results:
                if result.hands_played > 0:
                    game_mbb = (result.chips_won / (result.hands_played * self.big_blind)) * 1000
                    mbb_values.append(game_mbb)
            standard_error = stats.sem(mbb_values) if mbb_values else 0.0
        else:
            standard_error = 0.0
        
        return PokerMetrics(
            mbb_per_hand=mbb_per_hand,
            win_rate=win_rate,
            total_hands=total_hands,
            total_chips_won=total_chips_won,
            confidence_interval_95=confidence_interval_95,
            standard_error=standard_error,
            variance=variance,
            sharpe_ratio=sharpe_ratio,
            max_drawdown=max_drawdown,
            games_played=len(results)
        )
    
    def compare_agents(self, results_a: List[GameResult], 
                      results_b: List[GameResult]) -> Dict[str, Any]:
        """
        Compare performance between two agents.
        
        Args:
            results_a: Results for agent A
            results_b: Results for agent B
            
        Returns:
            Comparison statistics
        """
        metrics_a = self.calculate_comprehensive_metrics(results_a)
        metrics_b = self.calculate_comprehensive_metrics(results_b)
        
        # Calculate mbb/h values for statistical test
        mbb_a = []
        for result in results_a:
            if result.hands_played > 0:
                game_mbb = (result.chips_won / (result.hands_played * self.big_blind)) * 1000
                mbb_a.append(game_mbb)
        
        mbb_b = []
        for result in results_b:
            if result.hands_played > 0:
                game_mbb = (result.chips_won / (result.hands_played * self.big_blind)) * 1000
                mbb_b.append(game_mbb)
        
        # Two-sample t-test
        if len(mbb_a) > 1 and len(mbb_b) > 1:
            t_stat, p_value = stats.ttest_ind(mbb_a, mbb_b)
            significant_difference = p_value < 0.05
        else:
            t_stat, p_value = 0.0, 1.0
            significant_difference = False
        
        return {
            'agent_a_metrics': metrics_a,
            'agent_b_metrics': metrics_b,
            'mbb_difference': metrics_a.mbb_per_hand - metrics_b.mbb_per_hand,
            'win_rate_difference': metrics_a.win_rate - metrics_b.win_rate,
            'statistical_test': {
                't_statistic': t_stat,
                'p_value': p_value,
                'significant_difference': significant_difference
            }
        }
