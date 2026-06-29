"""
PokerKit-backed HUNL environment for AlphaHoldem training.

This module preserves the original AlphaHoldem environment interface while
delegating poker rules, betting, all-in runouts, showdown, and chip movement to
PokerKit.
"""

from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from pokerkit import Automation, NoLimitTexasHoldem

from .betting import ActionType
from .card_utils import Card, Rank, Suit
from .poker_game import GamePhase


AUTOMATIONS: tuple[Automation, ...] = tuple(Automation)
POT_FRACTIONS: dict[ActionType, float] = {
    ActionType.BET_HALF_POT: 0.5,
    ActionType.BET_THREE_QUARTER_POT: 0.75,
    ActionType.BET_POT: 1.0,
    ActionType.BET_1_5_POT: 1.5,
    ActionType.BET_2_POT: 2.0,
    ActionType.BET_3_POT: 3.0,
}


class PokerKitGameView:
    """Compatibility view for legacy training code that reads env.game."""

    def __init__(self, env: "HUNLEnvironment") -> None:
        self._env = env

    @property
    def player_stacks(self) -> List[int]:
        return self._env._player_stacks()

    @property
    def current_player(self) -> int:
        return self._env.current_player

    @property
    def hand_complete(self) -> bool:
        return self._env._is_terminal()

    @property
    def phase(self) -> GamePhase:
        return self._env._phase()

    @property
    def winner(self) -> Optional[int]:
        return self._env._winner()

    def get_game_state(self) -> Dict[str, Any]:
        return self._env._game_state()

    def get_private_state(self, player_id: int) -> Dict[str, Any]:
        state = self.get_game_state()
        state["hole_cards"] = self._env._hole_cards(player_id)
        state["legal_actions"] = self._env.get_legal_actions()
        return state

    def get_legal_actions(self, player_id: int) -> List[ActionType]:
        if player_id != self._env.current_player:
            return []
        return [ActionType(action) for action in self._env.get_legal_actions()]

    def can_continue_game(self) -> bool:
        return all(stack >= self._env.small_blind for stack in self.player_stacks)


class HUNLEnvironment:
    """
    Heads-Up No-Limit Texas Hold'em environment for RL training.

    The public API matches the original implementation:
    - reset() -> (card_tensor, action_tensor)
    - step(action) -> ((card_tensor, action_tensor), reward, done, info)
    - get_legal_actions() -> list[int]
    - get_action_mask() -> np.ndarray
    """

    def __init__(
        self,
        starting_chips: int = 20000,
        big_blind: int = 100,
        small_blind: int = 50,
        normalize_rewards: bool = True,
        reward_scale: float = 0.01,
        reward_shaping: bool = False,
        intermediate_rewards: bool = False,
        discipline_rewards: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        self.starting_chips = starting_chips
        self.big_blind = big_blind
        self.small_blind = small_blind
        self.normalize_rewards = normalize_rewards
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping
        self.intermediate_rewards = intermediate_rewards
        self.discipline_rewards = discipline_rewards
        self.seed = seed

        self.action_space = spaces.Discrete(len(ActionType))
        self.card_tensor_shape = (6, 4, 13)
        self.action_tensor_shape = (24, 4, 9)
        self.observation_space = spaces.Tuple(
            (
                spaces.Box(0, 1, shape=self.card_tensor_shape, dtype=np.float32),
                spaces.Box(0, 1, shape=self.action_tensor_shape, dtype=np.float32),
            )
        )

        self.state: Any | None = None
        self.game = PokerKitGameView(self)
        self.current_player = 0
        self.hand_count = 0
        self.episode_rewards = [0.0, 0.0]
        self.stacks_at_hand_start = [starting_chips, starting_chips]
        self.action_history_tensor = np.zeros(self.action_tensor_shape, dtype=np.float32)
        self.action_count = 0
        self._last_actor = 0
        self._last_terminal_state: Dict[str, Any] | None = None

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        """Reset to a fresh hand and return AlphaHoldem tensors."""
        if self.seed is not None:
            random.seed(self.seed + self.hand_count)

        self.state = NoLimitTexasHoldem.create_state(
            AUTOMATIONS,
            False,
            {-1: 0},
            (self.small_blind, self.big_blind),
            self.big_blind,
            (self.starting_chips, self.starting_chips),
            2,
        )
        self.current_player = self._actor_or_last()
        self._last_actor = self.current_player
        self.hand_count += 1
        self.episode_rewards = [0.0, 0.0]
        self.stacks_at_hand_start = self._player_stacks()
        self.action_history_tensor = np.zeros(self.action_tensor_shape, dtype=np.float32)
        self.action_count = 0
        self._last_terminal_state = None
        return self._get_observation()

    def step(self, action: int) -> Tuple[Tuple[np.ndarray, np.ndarray], float, bool, Dict[str, Any]]:
        """Apply one discrete action through PokerKit."""
        self._require_state()
        if self._is_terminal():
            raise ValueError("Hand is complete, call reset() to start new hand")

        legal_actions = self.get_legal_actions()
        if action not in legal_actions:
            reward = self._invalid_action_penalty()
            info = {"invalid_action": True, "legal_actions": legal_actions}
            return self._get_observation(), reward, True, info

        action_type = ActionType(action)
        player_who_acted = self.current_player
        self._last_actor = player_who_acted

        self._apply_action(action_type)
        game_state = self._game_state()
        self._update_action_tensor(player_who_acted, action_type, game_state)

        done = self._is_terminal()
        reward = self._calculate_reward(player_who_acted, action_type, game_state, done)

        if done:
            self._last_terminal_state = game_state
            final_stacks = game_state["player_stacks"]
            info = {
                "game_over": True,
                "final_stacks": final_stacks,
                "payoffs": tuple(float(x) for x in self.state.payoffs),
            }
            self.current_player = player_who_acted
        else:
            self.current_player = self._actor_or_last()
            info = {}

        info.update(
            {
                "hand_count": self.hand_count,
                "phase": game_state["phase"],
                "pot_size": game_state["pot_size"],
                "player_stacks": game_state["player_stacks"],
                "episode_rewards": self.episode_rewards.copy(),
            }
        )
        return self._get_observation(), reward, done, info

    def get_legal_actions(self) -> List[int]:
        """Get legal actions for the current PokerKit actor."""
        self._require_state()
        if self._is_terminal():
            return []

        legal: List[int] = []
        if self.state.can_fold():
            legal.append(int(ActionType.FOLD))
        if self.state.can_check_or_call():
            legal.append(int(ActionType.CHECK_CALL))

        min_to = self.state.min_completion_betting_or_raising_to_amount
        max_to = self.state.max_completion_betting_or_raising_to_amount
        if min_to is not None and max_to is not None:
            for action_type in POT_FRACTIONS:
                amount = self._bet_to_amount(action_type)
                if amount is not None and self.state.can_complete_bet_or_raise_to(amount):
                    legal.append(int(action_type))
            if self.state.can_complete_bet_or_raise_to(int(max_to)):
                legal.append(int(ActionType.ALL_IN))

        return legal

    def get_action_mask(self) -> np.ndarray:
        """Get a binary mask for legal actions."""
        mask = np.zeros(len(ActionType), dtype=np.float32)
        for action in self.get_legal_actions():
            mask[action] = 1.0
        return mask

    def render(self, mode: str = "human") -> Optional[str]:
        """Render the current hand state."""
        state = self._game_state()
        output = (
            f"\n=== Hand {self.hand_count} ===\n"
            f"Phase: {GamePhase(state['phase']).name}\n"
            f"Pot: {state['pot_size']}\n"
            f"Stacks: P0={state['player_stacks'][0]}, P1={state['player_stacks'][1]}\n"
            f"Current Player: {self.current_player}\n"
            f"Hole Cards: {[str(card) for card in self._hole_cards(self.current_player)]}\n"
            f"Community: {[str(card) for card in state['community_cards']]}\n"
            f"Legal Actions: {[ActionType(a).name for a in self.get_legal_actions()]}\n"
            + "-" * 40
        )
        if mode == "human":
            print(output)
            return None
        return output

    def _apply_action(self, action_type: ActionType) -> None:
        if action_type == ActionType.FOLD:
            self.state.fold()
        elif action_type == ActionType.CHECK_CALL:
            self.state.check_or_call()
        elif action_type == ActionType.ALL_IN:
            amount = int(self.state.max_completion_betting_or_raising_to_amount)
            self.state.complete_bet_or_raise_to(amount)
        else:
            amount = self._bet_to_amount(action_type)
            if amount is None:
                raise ValueError(f"Action {action_type.name} cannot map to a bet amount")
            self.state.complete_bet_or_raise_to(amount)

    def _bet_to_amount(self, action_type: ActionType) -> Optional[int]:
        if action_type not in POT_FRACTIONS:
            return None
        min_to = self.state.min_completion_betting_or_raising_to_amount
        max_to = self.state.max_completion_betting_or_raising_to_amount
        actor = self._actor_or_last()
        if min_to is None or max_to is None or actor is None:
            return None

        current_bet = int(self.state.bets[actor])
        target_additional = round(int(self.state.total_pot_amount) * POT_FRACTIONS[action_type])
        target = current_bet + max(self.big_blind, target_additional)
        return int(min(max(target, int(min_to)), int(max_to)))

    def _calculate_reward(
        self,
        player_id: int,
        action_type: ActionType,
        game_state: Dict[str, Any],
        done: bool,
    ) -> float:
        reward = 0.0
        if done:
            raw_reward = game_state["player_stacks"][player_id] - self.stacks_at_hand_start[player_id]
            if self.reward_shaping:
                pot_size = max(game_state.get("pot_size", self.big_blind), self.big_blind)
                sparse_reward = raw_reward / pot_size
            else:
                sparse_reward = raw_reward / self.big_blind
            reward += max(-10.0, min(10.0, sparse_reward))
            self.episode_rewards[player_id] += raw_reward

        if self.discipline_rewards:
            reward += self._calculate_discipline_reward(player_id, action_type)
        if self.intermediate_rewards:
            reward += self._calculate_intermediate_reward(player_id, action_type, game_state)
        if self.normalize_rewards:
            reward *= self.reward_scale
        return float(reward)

    def _invalid_action_penalty(self) -> float:
        if self.reward_shaping:
            penalty = -1.0
        else:
            penalty = -5.0
        penalty = max(-10.0, min(-0.1, penalty))
        if self.normalize_rewards:
            penalty *= self.reward_scale
        return float(penalty)

    def _calculate_intermediate_reward(
        self, player_id: int, action_type: ActionType, game_state: Dict[str, Any]
    ) -> float:
        reward = 0.0
        pot_size = game_state.get("pot_size", 0)
        player_stack = game_state.get("player_stacks", [0, 0])[player_id]
        reward_scale = 0.01

        if self._is_terminal() and self._winner() == player_id and pot_size > self.big_blind:
            reward += reward_scale * 0.5
        if action_type == ActionType.FOLD and pot_size > 3 * self.big_blind:
            reward += reward_scale * 0.2
        if action_type in {
            ActionType.BET_THREE_QUARTER_POT,
            ActionType.BET_POT,
            ActionType.BET_1_5_POT,
            ActionType.BET_2_POT,
        }:
            if len(self._hole_cards(player_id)) == 2:
                reward += reward_scale * 0.1
        if action_type == ActionType.ALL_IN and player_stack < 5 * self.big_blind:
            reward -= reward_scale * 0.1
        return reward

    def _calculate_discipline_reward(self, player_id: int, action_type: ActionType) -> float:
        if self._phase() != GamePhase.PREFLOP:
            return 0.0

        hole_cards = self._hole_cards(player_id)
        if len(hole_cards) != 2:
            return 0.0

        rank1, rank2 = sorted([card.rank.value for card in hole_cards], reverse=True)
        is_junk = False
        if rank1 < Rank.NINE and rank2 < Rank.SEVEN:
            is_junk = True
        if rank1 < Rank.JACK and rank2 < Rank.FIVE and rank1 - rank2 > 2:
            is_junk = True
        if hole_cards[0].suit != hole_cards[1].suit and rank1 - rank2 > 4:
            is_junk = True

        reward = 0.0
        reward_scale = 0.005
        if is_junk:
            if action_type == ActionType.FOLD:
                reward += reward_scale
            elif action_type > ActionType.CHECK_CALL:
                reward -= reward_scale
        elif rank1 == rank2 and rank1 > Rank.EIGHT and action_type == ActionType.FOLD:
            reward -= reward_scale * 2
        return reward

    def _get_observation(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._create_card_tensor(), self.action_history_tensor.copy()

    def _create_card_tensor(self) -> np.ndarray:
        tensor = np.zeros(self.card_tensor_shape, dtype=np.float32)
        player_id = self.current_player if self.current_player is not None else self._last_actor
        hole_cards = self._hole_cards(player_id)
        community_cards = self._community_cards()

        for card in hole_cards:
            tensor[0, card.suit, card.rank] = 1.0
        if len(community_cards) >= 3:
            for card in community_cards[:3]:
                tensor[1, card.suit, card.rank] = 1.0
        if len(community_cards) >= 4:
            card = community_cards[3]
            tensor[2, card.suit, card.rank] = 1.0
        if len(community_cards) >= 5:
            card = community_cards[4]
            tensor[3, card.suit, card.rank] = 1.0
        for card in community_cards:
            tensor[4, card.suit, card.rank] = 1.0
        for card in hole_cards + community_cards:
            tensor[5, card.suit, card.rank] = 1.0
        return tensor

    def _update_action_tensor(
        self, player_id: int, action_type: ActionType, game_state: Dict[str, Any]
    ) -> None:
        if self.action_count >= self.action_tensor_shape[0]:
            return

        channel = self.action_count
        player_row = 0 if player_id == 0 else 1
        self.action_history_tensor[channel, player_row, int(action_type)] = 1.0
        pot_normalized = game_state["pot_size"] / self.big_blind
        self.action_history_tensor[channel, 2, :] = min(pot_normalized / 100.0, 1.0)

        if not self._is_terminal():
            for legal_action in self.get_legal_actions():
                self.action_history_tensor[channel, 3, legal_action] = 1.0

        self.action_count += 1

    def _game_state(self) -> Dict[str, Any]:
        self._require_state()
        return {
            "phase": self._phase(),
            "player_stacks": self._player_stacks(),
            "community_cards": self._community_cards(),
            "pot_size": int(self.state.total_pot_amount),
            "current_player": self._actor_or_last(),
            "dealer_button": 1,
            "hand_complete": self._is_terminal(),
            "winner": self._winner(),
            "showdown_occurred": self._is_terminal() and len(self._community_cards()) >= 5,
            "action_history": [],
        }

    def _player_stacks(self) -> List[int]:
        self._require_state()
        return [int(stack) for stack in self.state.stacks]

    def _hole_cards(self, player_id: int) -> List[Card]:
        self._require_state()
        return [self._parse_card(card) for card in self.state.hole_cards[player_id]]

    def _community_cards(self) -> List[Card]:
        self._require_state()
        return [self._parse_card(card) for board in self.state.board_cards for card in board]

    def _winner(self) -> Optional[int]:
        if not self._is_terminal():
            return None
        stacks = self._player_stacks()
        deltas = [
            stacks[player_id] - self.stacks_at_hand_start[player_id]
            for player_id in range(2)
        ]
        if deltas[0] == deltas[1]:
            return None
        return 0 if deltas[0] > deltas[1] else 1

    def _phase(self) -> GamePhase:
        if self._is_terminal():
            return GamePhase.COMPLETE
        street = self.state.street_index
        if street == 0:
            return GamePhase.PREFLOP
        if street == 1:
            return GamePhase.FLOP
        if street == 2:
            return GamePhase.TURN
        if street == 3:
            return GamePhase.RIVER
        return GamePhase.COMPLETE

    def _actor_or_last(self) -> int:
        actor = self.state.actor_index
        return self._last_actor if actor is None else int(actor)

    def _is_terminal(self) -> bool:
        self._require_state()
        return not bool(self.state.status)

    def _require_state(self) -> None:
        if self.state is None:
            raise RuntimeError("Environment has not been reset.")

    @staticmethod
    def _parse_card(card: Any) -> Card:
        text = str(card)
        match = re.search(r"\(([2-9TJQKA10]+)([shdcSHDC])\)", text)
        if match:
            rank_text, suit_text = match.groups()
        else:
            compact = text.strip()
            rank_text, suit_text = compact[:-1], compact[-1]

        rank_text = rank_text.upper()
        suit_text = suit_text.upper()
        rank_map = {
            "2": Rank.TWO,
            "3": Rank.THREE,
            "4": Rank.FOUR,
            "5": Rank.FIVE,
            "6": Rank.SIX,
            "7": Rank.SEVEN,
            "8": Rank.EIGHT,
            "9": Rank.NINE,
            "T": Rank.TEN,
            "10": Rank.TEN,
            "J": Rank.JACK,
            "Q": Rank.QUEEN,
            "K": Rank.KING,
            "A": Rank.ACE,
        }
        suit_map = {
            "S": Suit.SPADES,
            "H": Suit.HEARTS,
            "D": Suit.DIAMONDS,
            "C": Suit.CLUBS,
        }
        return Card(suit_map[suit_text], rank_map[rank_text])
