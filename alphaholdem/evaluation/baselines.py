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
from ..environment.card_utils import HandEvaluator, HandRank
from ..environment.card_utils import Card, Suit, Rank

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
    
    # def _estimate_hand_strength(self, card_tensor) -> float:
    #     """Estimate hand strength from card tensor (simplified)."""
    #     # This is a placeholder - would implement proper hand evaluation
    #     # For now, return random value
    #     return np.random.random()
    def _estimate_hand_strength(self, card_tensor) -> float:
        """
    Estimate hand strength from card tensor.
    
    Card tensor shape: (6, 4, 13)
    Channels:
    0: Hole cards
    1: Flop cards
    2: Turn card
    3: River card
    4: All public cards
    5: All cards (hole + public)
    
    Returns:
        Hand strength estimate between 0.0 (worst) and 1.0 (best) """
        # Extract hole cards from channel 0
        hole_cards = self._extract_cards_from_channel(card_tensor[0])
        
        # Extract community cards from channel 4 (all public cards)
        community_cards = self._extract_cards_from_channel(card_tensor[4])
        
        if len(hole_cards) != 2:
            return 0.0  # Invalid hole cards
        
        # Pre-flop evaluation (no community cards)
        if len(community_cards) == 0:
            return self._evaluate_preflop_strength(hole_cards)
        
        # Post-flop evaluation (with community cards)
        return self._evaluate_postflop_strength(hole_cards, community_cards)

    def _extract_cards_from_channel(self, channel) -> List[Card]:
        """Extract Card objects from a tensor channel."""
        
        
        cards = []
        for suit in range(4):
            for rank in range(13):
                if channel[suit, rank] > 0:
                    cards.append(Card(Suit(suit), Rank(rank)))
        return cards

    def _evaluate_preflop_strength(self, hole_cards: List[Card]) -> float:
        """
        Evaluate pre-flop hand strength using simplified hand rankings.
        
        Returns strength between 0.0 and 1.0 based on:
        - Pocket pairs (especially high pairs)
        - High cards
        - Suited/connected cards
        """
        card1, card2 = hole_cards
        rank1, rank2 = card1.rank, card2.rank
        
        # Sort ranks in descending order
        high_rank = max(rank1, rank2)
        low_rank = min(rank1, rank2)
        
        is_pair = (rank1 == rank2)
        is_suited = (card1.suit == card2.suit)
        gap = abs(rank1 - rank2)
        
        # Base strength from high card
        base_strength = (high_rank + low_rank) / 24.0  # Normalize to ~0.5 for average cards
        
        # Pocket pairs
        if is_pair:
            # AA = 1.0, KK = 0.95, QQ = 0.90, etc.
            pair_strength = 0.6 + (high_rank / 13.0) * 0.4
            return min(pair_strength, 1.0)
        
        # High cards (suited or connected)
        if high_rank >= 10:  # J or higher
            strength = base_strength + 0.2
            
            if is_suited:
                strength += 0.1
            
            if gap <= 4:  # Connected (potential straight)
                strength += 0.05
            
            return min(strength, 0.85)  # Cap below pairs
        
        # Medium cards
        if high_rank >= 7:  # 9 or higher
            strength = base_strength + 0.1
            
            if is_suited:
                strength += 0.08
            
            if gap <= 3:
                strength += 0.03
            
            return min(strength, 0.6)
        
        # Weak cards
        strength = base_strength
        
        if is_suited:
            strength += 0.05
        
        if gap <= 2:
            strength += 0.02
        
        return min(max(strength, 0.1), 0.4)  # Weak hands: 0.1 - 0.4

    def _evaluate_postflop_strength(self, hole_cards: List[Card], 
                                    community_cards: List[Card]) -> float:
        """
        Evaluate post-flop hand strength using actual hand evaluation.
        
        Returns strength based on:
        - Made hand strength
        - Drawing potential
        """
        
        
        all_cards = hole_cards + community_cards
        
        # Need at least 5 cards to evaluate
        if len(all_cards) < 5:
            # Flop with only 3 community cards - estimate based on draws
            return self._evaluate_drawing_strength(hole_cards, community_cards)
        
        # Evaluate actual hand
        hand_rank, tiebreakers = HandEvaluator.evaluate_hand(all_cards)
        
        # Map hand rank to strength (0.0 - 1.0)
        strength_map = {
            HandRank.HIGH_CARD: 0.2,
            HandRank.PAIR: 0.35,
            HandRank.TWO_PAIR: 0.55,
            HandRank.THREE_OF_A_KIND: 0.65,
            HandRank.STRAIGHT: 0.75,
            HandRank.FLUSH: 0.80,
            HandRank.FULL_HOUSE: 0.88,
            HandRank.FOUR_OF_A_KIND: 0.95,
            HandRank.STRAIGHT_FLUSH: 0.98,
            HandRank.ROYAL_FLUSH: 1.0
        }
        
        base_strength = strength_map.get(hand_rank, 0.2)
        
        # Adjust for kicker strength
        if tiebreakers and hand_rank in [HandRank.HIGH_CARD, HandRank.PAIR]:
            # Add bonus for high kickers
            high_kicker = max(tiebreakers)
            kicker_bonus = (high_kicker / 13.0) * 0.1
            base_strength += kicker_bonus
        
        return min(base_strength, 1.0)

    def _evaluate_drawing_strength(self, hole_cards: List[Card], 
                                community_cards: List[Card]) -> float:
        """
        Evaluate drawing strength when we don't have 5 cards yet.
        
        Checks for:
        - Flush draws (4 of same suit)
        - Straight draws (4 connected cards)
        - Pair potential
        """
        all_cards = hole_cards + community_cards
        
        # Count suits
        suit_counts = {}
        for card in all_cards:
            suit_counts[card.suit] = suit_counts.get(card.suit, 0) + 1
        
        # Count ranks
        rank_counts = {}
        for card in all_cards:
            rank_counts[card.rank] = rank_counts.get(card.rank, 0) + 1
        
        strength = 0.3  # Base strength for having cards
        
        # Flush draw (4 of same suit)
        if max(suit_counts.values()) >= 4:
            strength += 0.2
        
        # Pair or better
        max_rank_count = max(rank_counts.values())
        if max_rank_count == 2:
            strength += 0.15  # Pair
        elif max_rank_count == 3:
            strength += 0.3  # Three of a kind
        elif max_rank_count >= 4:
            strength += 0.5  # Four of a kind
        
        # Check for straight draws (simplified)
        ranks = sorted([card.rank for card in all_cards])
        if len(ranks) >= 4:
            # Check if 4 cards are within 4 ranks of each other
            if ranks[-1] - ranks[-4] <= 4:
                strength += 0.15
        
        # High card bonus
        high_card = max(card.rank for card in hole_cards)
        if high_card >= 10:  # J or higher
            strength += 0.1
        
        return min(strength, 0.85)
    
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
