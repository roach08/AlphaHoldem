"""
Core poker game logic for Heads-Up No-Limit Texas Hold'em.
Manages game state, betting rounds, and hand progression.
"""

from typing import List, Dict, Optional, Tuple, Any
from enum import IntEnum
import numpy as np

from .card_utils import Card, Deck, HandEvaluator
from .betting import BettingRound, ActionType, PotManager


class GamePhase(IntEnum):
    """Poker game phases."""
    PREFLOP = 0
    FLOP = 1
    TURN = 2
    RIVER = 3
    SHOWDOWN = 4
    COMPLETE = 5


class PokerGame:
    """
    Heads-Up No-Limit Texas Hold'em game implementation.
    Manages complete game state and progression.
    """
    
    def __init__(self, starting_chips: int = 20000, big_blind: int = 100, 
                 small_blind: int = 50, seed: Optional[int] = None):
        self.starting_chips = starting_chips
        self.big_blind = big_blind
        self.small_blind = small_blind
        
        # Game state
        self.player_stacks = [starting_chips, starting_chips]
        self.player_hole_cards: List[List[Card]] = [[], []]
        self.community_cards: List[Card] = []
        self.deck = Deck(seed)
        self.pot_manager = PotManager()
        
        # Current hand state
        self.phase = GamePhase.COMPLETE
        self.current_player = 0
        self.dealer_button = 0  # 0 or 1
        self.betting_round: Optional[BettingRound] = None
        self.hand_complete = True
        self.winner: Optional[int] = None
        self.showdown_occurred = False
        
        # Action history for current hand
        self.action_history: List[Dict[str, Any]] = []
        
    def start_new_hand(self) -> Dict[str, Any]:
        """Start a new poker hand."""
        if not self.can_continue_game():
            raise ValueError("Game cannot continue - player has insufficient chips")
        
        # Reset hand state
        self.phase = GamePhase.PREFLOP
        self.player_hole_cards = [[], []]
        self.community_cards = []
        self.deck.reset()
        self.pot_manager.reset()
        self.action_history = []
        self.hand_complete = False
        self.winner = None
        self.showdown_occurred = False
        
        # Rotate dealer button
        self.dealer_button = 1 - self.dealer_button
        
        # Deal hole cards
        for _ in range(2):
            for player in range(2):
                self.player_hole_cards[player].append(self.deck.deal())
        
        # Post blinds
        small_blind_player = self.dealer_button  # In heads-up, dealer posts small blind
        big_blind_player = 1 - self.dealer_button
        
        # Initialize betting round with blinds
        player_bets = [0, 0]
        player_bets[small_blind_player] = min(self.small_blind, self.player_stacks[small_blind_player])
        player_bets[big_blind_player] = min(self.big_blind, self.player_stacks[big_blind_player])
        
        # Deduct blinds from stacks
        self.player_stacks[small_blind_player] -= player_bets[small_blind_player]
        self.player_stacks[big_blind_player] -= player_bets[big_blind_player]
        
        # Start betting round (small blind acts first preflop)
        self.betting_round = BettingRound(0, self.player_stacks, player_bets, self.big_blind)
        self.current_player = small_blind_player
        
        return self.get_game_state()
    
    def get_legal_actions(self, player_id: int) -> List[ActionType]:
        """Get legal actions for specified player."""
        if self.hand_complete or player_id != self.current_player:
            return []
        
        if self.betting_round is None:
            return []
            
        return self.betting_round.get_legal_actions(player_id)
    
    def apply_action(self, player_id: int, action_type: ActionType) -> Dict[str, Any]:
        """Apply player action and return updated game state."""
        if self.hand_complete:
            raise ValueError("Hand is complete")
        
        if player_id != self.current_player:
            raise ValueError(f"Not player {player_id}'s turn")
        
        if self.betting_round is None:
            raise ValueError("No active betting round")
        
        # Record action in history
        action_record = {
            'player': player_id,
            'action': action_type,
            'phase': self.phase,
            'pot_before': self.pot_manager.get_total_pot() + sum(self.betting_round.player_bets)
        }
        
        # Handle fold
        if action_type == ActionType.FOLD:
            self.winner = 1 - player_id
            self.hand_complete = True
            self.phase = GamePhase.COMPLETE
            
            # Award pot to winner
            total_pot = self.pot_manager.get_total_pot() + sum(self.betting_round.player_bets)
            self.player_stacks[self.winner] += total_pot
            
            action_record['pot_after'] = 0
            self.action_history.append(action_record)
            
            return self.get_game_state()
        
        # Apply action to betting round
        betting_complete = self.betting_round.apply_action(action_type, player_id)
        
        action_record['pot_after'] = self.pot_manager.get_total_pot() + sum(self.betting_round.player_bets)
        self.action_history.append(action_record)
        
        if betting_complete:
            # Add bets to pot
            self.pot_manager.add_bets(self.betting_round.player_bets, self.betting_round.player_stacks)
            self.player_stacks = self.betting_round.player_stacks.copy()
            
            # Move to next phase
            self._advance_to_next_phase()
        else:
            # Update current player
            self.current_player = self.betting_round.current_player
        
        return self.get_game_state()
    
    def _advance_to_next_phase(self):
        """Advance game to next phase."""
        if self.phase == GamePhase.PREFLOP:
            # Deal flop
            self.deck.deal()  # Burn card
            self.community_cards.extend(self.deck.deal_multiple(3))
            self.phase = GamePhase.FLOP
            
        elif self.phase == GamePhase.FLOP:
            # Deal turn
            self.deck.deal()  # Burn card
            self.community_cards.append(self.deck.deal())
            self.phase = GamePhase.TURN
            
        elif self.phase == GamePhase.TURN:
            # Deal river
            self.deck.deal()  # Burn card
            self.community_cards.append(self.deck.deal())
            self.phase = GamePhase.RIVER
            
        elif self.phase == GamePhase.RIVER:
            # Go to showdown
            self.phase = GamePhase.SHOWDOWN
            self._resolve_showdown()
            return
        
        # Check if anyone is all-in (no more betting)
        if all(stack == 0 for stack in self.player_stacks):
            # Both all-in, deal remaining cards and go to showdown
            while len(self.community_cards) < 5:
                if self.phase != GamePhase.RIVER:
                    self._advance_to_next_phase()
                else:
                    break
            return
        
        # Start new betting round (out of position acts first post-flop)
        out_of_position = 1 - self.dealer_button
        self.betting_round = BettingRound(
            self.pot_manager.get_total_pot(), 
            self.player_stacks, 
            [0, 0], 
            self.big_blind
        )
        self.current_player = out_of_position
    
    def _resolve_showdown(self):
        """Resolve showdown and determine winner."""
        self.showdown_occurred = True
        
        # Evaluate hands
        hand1 = self.player_hole_cards[0] + self.community_cards
        hand2 = self.player_hole_cards[1] + self.community_cards
        
        result = HandEvaluator.compare_hands(hand1, hand2)
        
        if result > 0:
            winners = [0]
        elif result < 0:
            winners = [1]
        else:
            winners = [0, 1]  # Tie
        
        # Distribute winnings
        winnings = self.pot_manager.distribute_winnings(winners)
        for player, amount in winnings.items():
            self.player_stacks[player] += amount
        
        if len(winners) == 1:
            self.winner = winners[0]
        else:
            self.winner = None  # Tie
        
        self.hand_complete = True
        self.phase = GamePhase.COMPLETE
    
    def get_game_state(self) -> Dict[str, Any]:
        """Get current game state."""
        return {
            'phase': self.phase,
            'player_stacks': self.player_stacks.copy(),
            'community_cards': self.community_cards.copy(),
            'pot_size': self.pot_manager.get_total_pot() + (
                sum(self.betting_round.player_bets) if self.betting_round else 0
            ),
            'current_player': self.current_player,
            'dealer_button': self.dealer_button,
            'hand_complete': self.hand_complete,
            'winner': self.winner,
            'showdown_occurred': self.showdown_occurred,
            'action_history': self.action_history.copy()
        }
    
    def get_private_state(self, player_id: int) -> Dict[str, Any]:
        """Get game state from player's perspective (with hole cards)."""
        state = self.get_game_state()
        state['hole_cards'] = self.player_hole_cards[player_id].copy()
        state['legal_actions'] = self.get_legal_actions(player_id)
        return state
    
    def can_continue_game(self) -> bool:
        """Check if game can continue (both players have chips for blinds)."""
        return all(stack >= self.small_blind for stack in self.player_stacks)
    
    def get_hand_result(self, player_id: int) -> int:
        """Get hand result for player (chips won/lost)."""
        if not self.hand_complete:
            return 0
        
        # Calculate chips won/lost this hand
        starting_stack = self.starting_chips  # This should track per-hand starting stack
        current_stack = self.player_stacks[player_id]
        
        # For now, return simple win/loss (should be enhanced for actual chip tracking)
        if self.winner == player_id:
            return 1
        elif self.winner is None:
            return 0  # Tie
        else:
            return -1
