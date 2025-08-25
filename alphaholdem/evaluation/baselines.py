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


class SlumbotBaseline(BaselineAgent):
    """
    Slumbot API baseline integration.
    
    Interfaces with the Slumbot poker bot API for evaluation.
    """
    
    def __init__(self, api_url: str = "https://www.slumbot.com/api",
                 timeout: float = 10.0):
        super().__init__("Slumbot")
        self.api_url = api_url
        self.timeout = timeout
        self.session = requests.Session()
        
        # Game state tracking
        self.game_state = {}
        self.action_history = []
        
        # Rate limiting
        self.last_request_time = 0
        self.min_request_interval = 0.1  # 100ms between requests
    
    def get_action(self, observation: Tuple, legal_actions: List[int]) -> int:
        """Get action from Slumbot API."""
        try:
            # Rate limiting
            current_time = time.time()
            time_since_last = current_time - self.last_request_time
            if time_since_last < self.min_request_interval:
                time.sleep(self.min_request_interval - time_since_last)
            
            # Convert observation to Slumbot format
            slumbot_state = self._convert_to_slumbot_format(observation)
            
            # Make API request
            response = self._make_api_request(slumbot_state)
            
            # Convert response to action
            action = self._convert_from_slumbot_format(response, legal_actions)
            
            self.last_request_time = time.time()
            return action
            
        except Exception as e:
            self.logger.error(f"Slumbot API error: {e}")
            # Fallback to random action
            return np.random.choice(legal_actions)
    
    def _convert_to_slumbot_format(self, observation: Tuple) -> Dict[str, Any]:
        """Convert AlphaHoldem observation to Slumbot API format."""
        card_tensor, action_tensor = observation
        
        # This is a simplified conversion - actual implementation would need
        # to properly extract game state from tensors
        slumbot_state = {
            "betting": [],  # Betting history
            "cards": [],    # Community cards
            "hole_cards": [],  # Player's hole cards
            "pot": 0,       # Current pot size
            "stack": 20000, # Player stack
            "opponent_stack": 20000,  # Opponent stack
            "position": "sb"  # Position (small blind or big blind)
        }
        
        return slumbot_state
    
    def _make_api_request(self, game_state: Dict[str, Any]) -> Dict[str, Any]:
        """Make request to Slumbot API."""
        try:
            response = self.session.post(
                f"{self.api_url}/act",
                json=game_state,
                timeout=self.timeout,
                headers={'Content-Type': 'application/json'}
            )
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.RequestException as e:
            self.logger.error(f"API request failed: {e}")
            raise
    
    def _convert_from_slumbot_format(self, response: Dict[str, Any], 
                                   legal_actions: List[int]) -> int:
        """Convert Slumbot response to AlphaHoldem action."""
        # Parse Slumbot response
        action_str = response.get('action', 'c')  # Default to call
        
        # Map Slumbot actions to AlphaHoldem actions
        action_mapping = {
            'f': ActionType.FOLD,
            'c': ActionType.CHECK_CALL,
            'b': ActionType.BET_POT,  # Default bet size
            'r': ActionType.BET_POT   # Default raise size
        }
        
        # Handle bet/raise amounts
        if 'amount' in response:
            amount = response['amount']
            # Map amount to appropriate bet size (simplified)
            if amount <= 0.5:
                mapped_action = ActionType.BET_HALF_POT
            elif amount <= 1.0:
                mapped_action = ActionType.BET_POT
            else:
                mapped_action = ActionType.BET_2_POT
        else:
            mapped_action = action_mapping.get(action_str, ActionType.CHECK_CALL)
        
        # Ensure action is legal
        if mapped_action in legal_actions:
            return mapped_action
        
        # Fallback to legal action
        if ActionType.CHECK_CALL in legal_actions:
            return ActionType.CHECK_CALL
        elif ActionType.FOLD in legal_actions:
            return ActionType.FOLD
        else:
            return legal_actions[0]
    
    def reset(self):
        """Reset game state for new game."""
        self.game_state = {}
        self.action_history = []


class DeepStackBaseline(BaselineAgent):
    """
    DeepStack-style baseline (simplified implementation).
    
    This is a placeholder for a DeepStack-like agent.
    The full implementation would require CFR+ and neural networks.
    """
    
    def __init__(self):
        super().__init__("DeepStack")
        self.logger.warning("DeepStack baseline is a simplified placeholder")
    
    def get_action(self, observation: Tuple, legal_actions: List[int]) -> int:
        """Get action using simplified DeepStack-like logic."""
        # This is a placeholder implementation
        # Real DeepStack would use CFR+ with neural network value functions
        
        # For now, use a more sophisticated heuristic than random
        card_tensor, action_tensor = observation
        
        # Simple strategy: be more aggressive with better position
        # and use some randomization
        
        if np.random.random() < 0.3:  # 30% aggressive play
            aggressive_actions = [
                ActionType.BET_POT, ActionType.BET_HALF_POT, ActionType.BET_THREE_QUARTER_POT
            ]
            for action in aggressive_actions:
                if action in legal_actions:
                    return action
        
        # Default to check/call
        if ActionType.CHECK_CALL in legal_actions:
            return ActionType.CHECK_CALL
        
        if ActionType.FOLD in legal_actions:
            return ActionType.FOLD
        
        return legal_actions[0]
    
    def reset(self):
        """Reset (placeholder)."""
        pass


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
        'slumbot': SlumbotBaseline,
        'deepstack': DeepStackBaseline
    }
    
    if baseline_name.lower() not in baselines:
        raise ValueError(f"Unknown baseline: {baseline_name}")
    
    return baselines[baseline_name.lower()](**kwargs)


def get_available_baselines() -> List[str]:
    """Get list of available baseline names."""
    return ['random', 'call_station', 'tight_aggressive', 'slumbot', 'deepstack']
