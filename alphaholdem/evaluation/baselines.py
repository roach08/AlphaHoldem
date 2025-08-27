"""
Baseline implementations for AlphaHoldem evaluation.

Provides interfaces to various poker baselines including
Slumbot API, random players, and rule-based agents.
"""

import requests
import json
import numpy as np
import time
from typing import Dict, List, Optional, Any, Tuple
from abc import ABC, abstractmethod
import logging

from ..environment.hunl_env import HUNLEnvironment
from ..environment.betting import ActionType


class BaselineAgent(ABC):
    """Abstract base class for baseline agents."""
    
    def __init__(self, name: str):
        self.name = name
        self.logger = logging.getLogger(f'Baseline_{name}')
    
    @abstractmethod
    def get_action(self, observation: Tuple, legal_actions: List[int]) -> int:
        """Get action given observation and legal actions."""
        pass
    
    @abstractmethod
    def reset(self):
        """Reset agent state for new game."""
        pass


class RandomBaseline(BaselineAgent):
    """Random baseline that selects actions uniformly."""
    
    def __init__(self, seed: Optional[int] = None):
        super().__init__("Random")
        self.rng = np.random.RandomState(seed)
    
    def get_action(self, observation: Tuple, legal_actions: List[int]) -> int:
        """Select random legal action."""
        return self.rng.choice(legal_actions)
    
    def reset(self):
        """Reset (no state to reset for random agent)."""
        pass


class CallStationBaseline(BaselineAgent):
    """Call station that always calls/checks when possible."""
    
    def __init__(self):
        super().__init__("CallStation")
    
    def get_action(self, observation: Tuple, legal_actions: List[int]) -> int:
        """Always call/check if possible, otherwise fold."""
        # Prefer check/call
        if ActionType.CHECK_CALL in legal_actions:
            return ActionType.CHECK_CALL
        
        # If can't call, fold
        if ActionType.FOLD in legal_actions:
            return ActionType.FOLD
        
        # Fallback to first legal action
        return legal_actions[0]
    
    def reset(self):
        """Reset (no state to reset)."""
        pass


class TightAggressiveBaseline(BaselineAgent):
    """Simple tight-aggressive baseline using basic heuristics."""
    
    def __init__(self):
        super().__init__("TightAggressive")
        self.hand_strength = 0.0
    
    def get_action(self, observation: Tuple, legal_actions: List[int]) -> int:
        """Select action based on simple hand strength heuristics."""
        card_tensor, action_tensor = observation
        
        # Simple hand strength estimation (placeholder)
        # In practice, this would use proper hand evaluation
        self.hand_strength = self._estimate_hand_strength(card_tensor)
        
        # Decision logic based on hand strength
        if self.hand_strength > 0.8:  # Very strong hand
            # Bet/raise aggressively
            for action in [ActionType.BET_POT, ActionType.BET_HALF_POT, ActionType.CHECK_CALL]:
                if action in legal_actions:
                    return action
        
        elif self.hand_strength > 0.6:  # Good hand
            # Bet moderately or call
            for action in [ActionType.BET_HALF_POT, ActionType.CHECK_CALL]:
                if action in legal_actions:
                    return action
        
        elif self.hand_strength > 0.4:  # Marginal hand
            # Check/call only
            if ActionType.CHECK_CALL in legal_actions:
                return ActionType.CHECK_CALL
        
        # Weak hand - fold if facing bet, check otherwise
        if ActionType.CHECK_CALL in legal_actions:
            # Check if we can check for free (no bet to call)
            return ActionType.CHECK_CALL
        
        if ActionType.FOLD in legal_actions:
            return ActionType.FOLD
        
        return legal_actions[0]
    
    def _estimate_hand_strength(self, card_tensor) -> float:
        """Estimate hand strength from card tensor (simplified)."""
        # This is a placeholder - would implement proper hand evaluation
        # For now, return random value
        return np.random.random()
    
    def reset(self):
        """Reset hand strength."""
        self.hand_strength = 0.0


def create_baseline(baseline_name: str, **kwargs) -> BaselineAgent:
    """
    Factory function to create baseline agents.
    
    Args:
        baseline_name: Name of baseline to create
        **kwargs: Additional arguments for baseline
        
    Returns:
        Baseline agent instance
    """
    baselines = {
        'random': RandomBaseline,
        'call_station': CallStationBaseline,
        'tight_aggressive': TightAggressiveBaseline,
    }
    
    if baseline_name.lower() not in baselines:
        raise ValueError(f"Unknown baseline: {baseline_name}")
    
    return baselines[baseline_name.lower()](**kwargs)


def get_available_baselines() -> List[str]:
    """Get list of available baseline names."""
    return ['random', 'call_station', 'tight_aggressive']
