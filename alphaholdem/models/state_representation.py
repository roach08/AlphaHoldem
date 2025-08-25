"""
State representation system for AlphaHoldem.

Implements the dual tensor system without card abstractions:
- Card tensor: 6×4×13 (channels × suits × ranks)  
- Action tensor: 24×4×9 (max_actions × info_types × bet_types)
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional, Any
from enum import IntEnum

from ..environment.card_utils import Card, Suit, Rank
from ..environment.betting import ActionType
from ..environment.poker_game import GamePhase


class StateEncoder:
    """
    Encodes poker game state into tensor representations for neural network input.
    
    Implements the state representation from the AlphaHoldem paper without
    any card abstractions or domain-specific knowledge.
    """
    
    def __init__(self):
        # Tensor dimensions as per paper
        self.card_tensor_shape = (6, 4, 13)  # channels × suits × ranks
        self.action_tensor_shape = (24, 4, 9)  # max_actions × info_types × bet_types
        
        # Action history tracking
        self.max_actions_per_hand = 24
        self.action_info_types = 4  # player1, player2, cumulative, legal_mask
        self.num_bet_types = 9  # ActionType enum size
    
    def encode_game_state(self, game_state: Dict[str, Any], 
                         player_id: int, hole_cards: List[Card],
                         action_history: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode complete game state into card and action tensors.
        
        Args:
            game_state: Current game state from PokerGame
            player_id: Player perspective (0 or 1)
            hole_cards: Player's private hole cards
            action_history: Complete action history for current hand
            
        Returns:
            Tuple of (card_tensor, action_tensor) as PyTorch tensors
        """
        card_tensor = self._encode_card_tensor(
            hole_cards, 
            game_state.get('community_cards', []),
            game_state.get('phase', GamePhase.PREFLOP)
        )
        
        action_tensor = self._encode_action_tensor(
            action_history,
            game_state.get('current_player', 0),
            game_state.get('pot_size', 0),
            player_id
        )
        
        return torch.FloatTensor(card_tensor), torch.FloatTensor(action_tensor)
    
    def _encode_card_tensor(self, hole_cards: List[Card],
                           community_cards: List[Card],
                           phase: GamePhase) -> np.ndarray:
        """
        Encode cards into 6×4×13 tensor.

        Channels:
        0: Hole cards (2 private cards)
        1: Flop cards (3 community cards)
        2: Turn card (1 community card)
        3: River card (1 community card)
        4: All public cards (community cards)
        5: All cards (hole + community)
        """
        tensor = np.zeros(self.card_tensor_shape, dtype=np.float32)
        
        # Channel 0: Hole cards
        for card in hole_cards:
            tensor[0, card.suit, card.rank] = 1.0
        
        # Channel 1: Flop cards (first 3 community cards)
        if len(community_cards) >= 3:
            for card in community_cards[:3]:
                tensor[1, card.suit, card.rank] = 1.0
        
        # Channel 2: Turn card (4th community card)
        if len(community_cards) >= 4:
            card = community_cards[3]
            tensor[2, card.suit, card.rank] = 1.0
        
        # Channel 3: River card (5th community card)
        if len(community_cards) >= 5:
            card = community_cards[4]
            tensor[3, card.suit, card.rank] = 1.0
        
        # Channel 4: All public cards
        for card in community_cards:
            tensor[4, card.suit, card.rank] = 1.0
        
        # Channel 5: All cards (hole + public)
        all_cards = hole_cards + community_cards
        for card in all_cards:
            tensor[5, card.suit, card.rank] = 1.0
        
        return tensor
    
    def _encode_action_tensor(self, action_history: List[Dict[str, Any]],
                             current_player: int, current_pot: int,
                             observer_player: int) -> np.ndarray:
        """
        Encode action history into 24×4×9 tensor.
        
        Dimensions:
        - 24 channels: Up to 24 actions per hand (6 per round × 4 rounds)
        - 4 info types per channel:
          - Row 0: Player 0's action (one-hot)
          - Row 1: Player 1's action (one-hot)  
          - Row 2: Cumulative information (pot size, etc.)
          - Row 3: Legal action mask for current player
        - 9 bet types: ActionType enum values
        """
        tensor = np.zeros(self.action_tensor_shape, dtype=np.float32)
        
        # Process each action in history
        for i, action_record in enumerate(action_history[-self.max_actions_per_hand:]):
            channel = i
            if channel >= self.max_actions_per_hand:
                break
            
            player = action_record.get('player', 0)
            action_type = action_record.get('action', ActionType.FOLD)
            pot_after = action_record.get('pot_after', 0)
            
            # Row 0/1: Player actions (one-hot encoding)
            if isinstance(action_type, ActionType):
                tensor[channel, player, int(action_type)] = 1.0
            
            # Row 2: Cumulative information
            # Normalize pot size by big blind (assuming 100 BB)
            normalized_pot = min(pot_after / 100.0 / 100.0, 1.0)  # Cap at 1.0
            tensor[channel, 2, :] = normalized_pot
            
            # Add betting round information
            phase = action_record.get('phase', GamePhase.PREFLOP)
            phase_normalized = float(phase) / 4.0
            tensor[channel, 2, 0] = phase_normalized  # Override first position with phase
        
        # Row 3: Legal action mask for current player
        # This would be filled by the environment during actual play
        # For now, we'll leave it as zeros (to be updated by environment)
        
        return tensor
    
    def create_empty_tensors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create empty tensors for initialization."""
        card_tensor = torch.zeros(self.card_tensor_shape, dtype=torch.float32)
        action_tensor = torch.zeros(self.action_tensor_shape, dtype=torch.float32)
        return card_tensor, action_tensor
    
    def batch_encode_states(self, game_states: List[Dict[str, Any]], 
                           player_ids: List[int],
                           hole_cards_list: List[List[Card]],
                           action_histories: List[List[Dict[str, Any]]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Batch encode multiple game states for efficient processing.
        
        Args:
            game_states: List of game states
            player_ids: List of player perspectives
            hole_cards_list: List of hole cards for each state
            action_histories: List of action histories
            
        Returns:
            Tuple of batched (card_tensors, action_tensors)
        """
        batch_size = len(game_states)
        
        # Initialize batch tensors
        card_batch = torch.zeros((batch_size,) + self.card_tensor_shape, dtype=torch.float32)
        action_batch = torch.zeros((batch_size,) + self.action_tensor_shape, dtype=torch.float32)
        
        # Encode each state
        for i in range(batch_size):
            card_tensor, action_tensor = self.encode_game_state(
                game_states[i],
                player_ids[i], 
                hole_cards_list[i],
                action_histories[i]
            )
            card_batch[i] = card_tensor
            action_batch[i] = action_tensor
        
        return card_batch, action_batch
    
    def get_tensor_shapes(self) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        """Get the shapes of card and action tensors."""
        return self.card_tensor_shape, self.action_tensor_shape
    
    def validate_tensors(self, card_tensor: torch.Tensor, 
                        action_tensor: torch.Tensor) -> bool:
        """Validate tensor shapes and content."""
        # Check shapes
        if card_tensor.shape[-3:] != self.card_tensor_shape:
            return False
        if action_tensor.shape[-3:] != self.action_tensor_shape:
            return False
        
        # Check value ranges
        if torch.any(card_tensor < 0) or torch.any(card_tensor > 1):
            return False
        if torch.any(action_tensor < 0) or torch.any(action_tensor > 1):
            return False
        
        # Check sparsity (cards should be mostly zeros)
        card_density = torch.mean(card_tensor).item()
        if card_density > 0.5:  # Too dense for card representation
            return False
        
        return True


class StateNormalizer:
    """Normalizes state tensors for stable training."""
    
    def __init__(self):
        self.card_mean = 0.0
        self.card_std = 1.0
        self.action_mean = 0.0
        self.action_std = 1.0
        
    def fit(self, card_tensors: torch.Tensor, action_tensors: torch.Tensor):
        """Compute normalization statistics from data."""
        self.card_mean = torch.mean(card_tensors).item()
        self.card_std = torch.std(card_tensors).item() + 1e-8
        
        self.action_mean = torch.mean(action_tensors).item()
        self.action_std = torch.std(action_tensors).item() + 1e-8
    
    def normalize(self, card_tensor: torch.Tensor, 
                  action_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply normalization to tensors."""
        normalized_cards = (card_tensor - self.card_mean) / self.card_std
        normalized_actions = (action_tensor - self.action_mean) / self.action_std
        
        return normalized_cards, normalized_actions
    
    def denormalize(self, card_tensor: torch.Tensor,
                   action_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reverse normalization."""
        denorm_cards = card_tensor * self.card_std + self.card_mean
        denorm_actions = action_tensor * self.action_std + self.action_mean
        
        return denorm_cards, denorm_actions
