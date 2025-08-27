"""
HUNL Environment for Reinforcement Learning.
Provides gym-like interface for the poker game.
"""

import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import gymnasium as gym
from gymnasium import spaces

from .poker_game import PokerGame, GamePhase
from .betting import ActionType
from .card_utils import Card, Suit, Rank


class HUNLEnvironment:
    """
    Heads-Up No-Limit Texas Hold'em environment for RL training.

    Provides a gym-like interface with proper state representation
    as described in the AlphaHoldem paper.
    """

    def __init__(self, starting_chips: int = 20000, big_blind: int = 100,
                 small_blind: int = 50, normalize_rewards: bool = True,
                 reward_scale: float = 0.01, reward_shaping: bool = False,
                 intermediate_rewards: bool = False, discipline_rewards: bool = False,
                 seed: Optional[int] = None):

        self.starting_chips = starting_chips
        self.big_blind = big_blind
        self.small_blind = small_blind
        self.normalize_rewards = normalize_rewards
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping
        self.intermediate_rewards = intermediate_rewards
        self.discipline_rewards = discipline_rewards

        # Initialize poker game
        self.game = PokerGame(starting_chips, big_blind, small_blind, seed)

        # Action space: 9 discrete actions as per paper
        self.action_space = spaces.Discrete(len(ActionType))

        # Observation space: Card tensor (6×4×13) + Action tensor (24×4×9)
        self.card_tensor_shape = (6, 4, 13)  # channels × suits × ranks
        self.action_tensor_shape = (24, 4, 9)  # max_actions × info_types × bet_types

        # Current game state
        self.current_player = 0
        self.hand_count = 0
        self.episode_rewards = [0, 0]
        self.stacks_at_hand_start = self.game.player_stacks.copy()

        # State representation tracking
        self.action_history_tensor = np.zeros(self.action_tensor_shape, dtype=np.float32)
        self.action_count = 0

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Reset environment and start new hand.

        Returns:
            Tuple of (card_tensor, action_tensor) for current player
        """
        # Reset game state
        self.game = PokerGame(self.starting_chips, self.big_blind, self.small_blind)
        self.episode_rewards = [0, 0]
        self.hand_count = 0

        # Start new hand
        self._start_new_hand()

        return self._get_observation()

    def step(self, action: int) -> Tuple[Tuple[np.ndarray, np.ndarray], float, bool, Dict]:
        """
        Execute action and return next state.

        Args:
            action: Action index (0-8 corresponding to ActionType)

        Returns:
            Tuple of (observation, reward, done, info)
        """
        if self.game.hand_complete:
            raise ValueError("Hand is complete, call reset() to start new hand")

        action_type = ActionType(action)

        # Validate action
        legal_actions = self.game.get_legal_actions(self.current_player)
        if action_type not in legal_actions:
            # Invalid action - return properly scaled negative reward and end episode
            # Scale illegal action penalty to match the same scaling as poker rewards
            if self.reward_shaping:
                # When reward shaping is enabled, penalty is proportional to current pot
                # A penalty of -1.0 on this scale is significant (equivalent to losing the pot)
                illegal_penalty = -1.0
            else:
                # When reward shaping is disabled, use big blind normalization like poker rewards
                # Penalty equivalent to losing 5 big blinds, a significant loss
                raw_penalty = -5.0 * self.big_blind
                illegal_penalty = raw_penalty / self.big_blind  # = -5.0

            # Clamp to same range as poker rewards [-10, 10]
            illegal_penalty = max(-10.0, min(-0.1, illegal_penalty))

            # Apply final scaling if normalization is enabled (same as poker rewards)
            if self.normalize_rewards:
                illegal_penalty *= self.reward_scale

            reward = illegal_penalty
            done = True
            info = {'invalid_action': True, 'legal_actions': legal_actions}
            return self._get_observation(), reward, done, info

        player_who_acted = self.current_player
        stacks_before_action = self.game.player_stacks.copy()

        # Apply action
        game_state = self.game.apply_action(player_who_acted, action_type)

        # Update action tensor
        self._update_action_tensor(player_who_acted, action_type, game_state)

        # --- Reward Calculation: Sparse + Optional Intermediate Shaping ---
        reward = 0.0

        # Main sparse reward at hand completion
        if self.game.hand_complete:
            # Calculate raw reward (chips won/lost this hand)
            stacks_after_hand = self.game.player_stacks
            raw_reward = stacks_after_hand[player_who_acted] - self.stacks_at_hand_start[player_who_acted]

            # Apply proper reward normalization to keep rewards in reasonable range
            if self.reward_shaping:
                # Normalize by pot size to reduce variance
                pot_size = max(game_state.get('pot_size', self.big_blind), self.big_blind)
                sparse_reward = raw_reward / pot_size
            else:
                # Normalize by big blind to keep rewards in reasonable range
                sparse_reward = raw_reward / self.big_blind

            # Clamp reward to reasonable range [-10, 10] before further scaling
            sparse_reward = max(-10.0, min(10.0, sparse_reward))
            reward += sparse_reward

            # Track total winnings for the episode (always use raw reward for tracking)
            self.episode_rewards[player_who_acted] += raw_reward

        # --- Intermediate Reward Shaping (applied after main reward normalization) ---
        # 1. Pre-flop discipline rewards
        if self.discipline_rewards:
            intermediate_reward = self._calculate_discipline_reward(player_who_acted, action_type)
            reward += intermediate_reward

        # 2. Pot-winning rewards
        if self.intermediate_rewards:
            intermediate_reward = self._calculate_intermediate_reward(player_who_acted, action_type, game_state)
            reward += intermediate_reward

        # Apply final scaling for training stability
        if self.normalize_rewards:
            reward *= self.reward_scale

        # --- Hand/Game Completion Check ---
        done = False
        info = {}

        if self.game.hand_complete:
            if not self.game.can_continue_game():
                done = True
                info['game_over'] = True
                info['final_stacks'] = self.game.player_stacks.copy()
            else:
                self._start_new_hand()
        else:
            # Update current player to the next player
            self.current_player = self.game.current_player

        info.update({
            'hand_count': self.hand_count,
            'phase': self.game.phase,
            'pot_size': game_state['pot_size'],
            'player_stacks': game_state['player_stacks'],
            'episode_rewards': self.episode_rewards.copy()
        })

        return self._get_observation(), reward, done, info

    def _calculate_intermediate_reward(self, player_id: int, action_type, game_state: Dict) -> float:
        """
        Calculate small intermediate rewards for good poker decisions.
        These are much smaller than the main sparse reward to avoid overwhelming it.
        """
        intermediate_reward = 0.0

        # Get current game information
        pot_size = game_state.get('pot_size', 0)
        player_stack = game_state.get('player_stacks', [0, 0])[player_id]

        # Small reward scale (normalized relative to big blind, much smaller than main rewards)
        reward_scale = 0.01  # Reduced from 0.1 to prevent overwhelming main reward

        # Reward for winning pot without showdown (good aggressive play)
        if self.game.hand_complete and not hasattr(self.game, 'went_to_showdown'):
            # Check if this player won the pot by opponent folding
            winner = self._get_hand_winner()
            if winner == player_id and pot_size > self.big_blind:
                intermediate_reward += reward_scale * 0.5  # Small bonus for winning without showdown

        # Reward for good fold decisions (avoiding big losses)
        if action_type.value == 0:  # FOLD
            # If pot is large relative to blinds, folding might be good
            if pot_size > 3 * self.big_blind:
                intermediate_reward += reward_scale * 0.2  # Small bonus for disciplined fold

        # Reward for value betting (betting with likely strong hands)
        if action_type.value in [3, 4, 5, 6]:  # BET_QUARTER, BET_HALF, BET_POT, BET_ALL_IN
            # Simple heuristic: reward betting when we have cards
            # (In real implementation, you'd want hand strength evaluation)
            if hasattr(self.game, 'players') and len(self.game.players[player_id].hole_cards) == 2:
                intermediate_reward += reward_scale * 0.1  # Small bonus for betting

        # Penalty for very aggressive play with small stacks (stack preservation)
        if action_type.value == 6 and player_stack < 5 * self.big_blind:  # ALL_IN with short stack
            intermediate_reward -= reward_scale * 0.1  # Small penalty for risky all-in

        return intermediate_reward

    def _get_hand_winner(self) -> Optional[int]:
        """Helper to determine who won the current hand."""
        if not self.game.hand_complete:
            return None

        # Simple check: if one player has more chips than they started with, they won
        for player_id in range(2):
            if self.game.player_stacks[player_id] > self.stacks_at_hand_start[player_id]:
                return player_id
        return None


    def _calculate_discipline_reward(self, player_id: int, action_type) -> float:
        """
        Calculates a small reward or penalty based on pre-flop actions
        to encourage folding weak hands and playing strong hands.
        """
        # This logic only applies pre-flop
        if self.game.phase != GamePhase.PRE_FLOP:
            return 0.0

        hole_cards = self.game.players[player_id].hole_cards
        if len(hole_cards) != 2:
            return 0.0

        # Get ranks of the two hole cards
        rank1, rank2 = sorted([card.rank.value for card in hole_cards], reverse=True)

        # Define "junk" hands (e.g., unsuited, unconnected, low cards)
        # This is a simplified heuristic. A more advanced system would use hand-strength charts.
        is_junk = False
        if rank1 < Rank.NINE and rank2 < Rank.SEVEN:  # e.g., 8-6 or worse
            is_junk = True
        if rank1 < Rank.JACK and rank2 < Rank.FIVE and rank1 - rank2 > 2: # e.g., J-4, 10-3
            is_junk = True
        if hole_cards[0].suit != hole_cards[1].suit and rank1 - rank2 > 4: # Off-suit, big gap
            is_junk = True

        reward = 0.0
        reward_scale = 0.005  # Much smaller to not overpower the main reward (reduced from 0.05)

        # If the hand is junk, reward folding and penalize playing
        if is_junk:
            if action_type.value == 0:  # FOLD
                reward += reward_scale
            elif action_type.value > 1: # Any action other than FOLD or CHECK
                reward -= reward_scale
        # If the hand is strong (e.g., a pair), penalize folding
        else:
            if rank1 == rank2 and rank1 > Rank.EIGHT: # Pair of 9s or better
                if action_type.value == 0: # FOLD
                    reward -= reward_scale * 2 # Heavier penalty for folding a premium hand

        return reward

    def _start_new_hand(self):
        """Start a new poker hand."""
        self.game.start_new_hand()
        self.stacks_at_hand_start = self.game.player_stacks.copy()
        self.current_player = self.game.current_player
        self.hand_count += 1

        # Reset action tensor for new hand
        self.action_history_tensor = np.zeros(self.action_tensor_shape, dtype=np.float32)
        self.action_count = 0

    def _get_observation(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get current observation as (card_tensor, action_tensor).

        Returns:
            Tuple of card tensor and action tensor
        """
        card_tensor = self._create_card_tensor()
        action_tensor = self.action_history_tensor.copy()

        return card_tensor, action_tensor

    def _create_card_tensor(self) -> np.ndarray:
        """
        Create card tensor representation (6×4×13).

        Channels:
        0: Hole cards
        1: Flop cards
        2: Turn card
        3: River card
        4: All public cards
        5: All cards (hole + public)
        """
        tensor = np.zeros(self.card_tensor_shape, dtype=np.float32)

        # Get current player's private state
        private_state = self.game.get_private_state(self.current_player)
        hole_cards = private_state['hole_cards']
        community_cards = private_state['community_cards']

        # Channel 0: Hole cards
        for card in hole_cards:
            tensor[0, card.suit, card.rank] = 1.0

        # Channel 1: Flop cards (first 3 community cards)
        if len(community_cards) >= 3:
            for card in community_cards[:3]:
                tensor[1, card.suit, card.rank] = 1.0

        # Channel 2: Turn card
        if len(community_cards) >= 4:
            card = community_cards[3]
            tensor[2, card.suit, card.rank] = 1.0

        # Channel 3: River card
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

    def _update_action_tensor(self, player_id: int, action_type: ActionType, game_state: Dict):
        """Update action tensor with new action."""
        if self.action_count >= 24:  # Max actions per hand
            return

        channel = self.action_count

        # Row 0: Player 0's action (one-hot)
        # Row 1: Player 1's action (one-hot)
        # Row 2: Cumulative bet amounts (normalized)
        # Row 3: Legal action mask

        if player_id == 0:
            self.action_history_tensor[channel, 0, action_type] = 1.0
        else:
            self.action_history_tensor[channel, 1, action_type] = 1.0

        # Row 2: Cumulative pot size (normalized by big blind)
        pot_normalized = game_state['pot_size'] / self.big_blind
        self.action_history_tensor[channel, 2, :] = min(pot_normalized / 100.0, 1.0)  # Cap at 1.0

        # Row 3: Legal actions for current player (after this action)
        if not self.game.hand_complete:
            legal_actions = self.game.get_legal_actions(self.game.current_player)
            for legal_action in legal_actions:
                self.action_history_tensor[channel, 3, legal_action] = 1.0

        self.action_count += 1



    def get_legal_actions(self) -> List[int]:
        """Get legal actions for current player as action indices."""
        if self.game.hand_complete:
            return []

        legal_action_types = self.game.get_legal_actions(self.current_player)
        return [int(action_type) for action_type in legal_action_types]

    def get_action_mask(self) -> np.ndarray:
        """Get binary mask for legal actions."""
        mask = np.zeros(len(ActionType), dtype=np.float32)
        legal_actions = self.get_legal_actions()
        for action in legal_actions:
            mask[action] = 1.0
        return mask

    def render(self, mode: str = 'human') -> Optional[str]:
        """Render current game state."""
        if mode == 'human':
            state = self.game.get_private_state(self.current_player)

            print(f"\n=== Hand {self.hand_count} ===")
            print(f"Phase: {GamePhase(state['phase']).name}")
            print(f"Pot: {state['pot_size']}")
            print(f"Stacks: P0={state['player_stacks'][0]}, P1={state['player_stacks'][1]}")
            print(f"Current Player: {self.current_player}")

            if state['hole_cards']:
                print(f"Hole Cards: {[str(card) for card in state['hole_cards']]}")

            if state['community_cards']:
                print(f"Community: {[str(card) for card in state['community_cards']]}")

            if not self.game.hand_complete:
                legal_actions = self.get_legal_actions()
                print(f"Legal Actions: {[ActionType(a).name for a in legal_actions]}")

            if state['hand_complete']:
                print(f"Winner: {state['winner']}")

            print("-" * 40)

        return None
