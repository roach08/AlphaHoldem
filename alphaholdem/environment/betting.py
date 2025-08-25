"""
Betting logic for HUNL poker.
Handles betting rounds, action validation, and pot management.
"""

from enum import IntEnum
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass


class ActionType(IntEnum):
    """Poker action types."""
    FOLD = 0
    CHECK_CALL = 1
    BET_HALF_POT = 2
    BET_THREE_QUARTER_POT = 3
    BET_POT = 4
    BET_1_5_POT = 5
    BET_2_POT = 6
    BET_3_POT = 7
    ALL_IN = 8


@dataclass
class Action:
    """Represents a poker action."""
    action_type: ActionType
    amount: int
    player_id: int


class BettingRound:
    """Manages a single betting round in poker."""
    
    def __init__(self, pot_size: int, player_stacks: List[int], 
                 player_bets: List[int], big_blind: int = 100):
        self.pot_size = pot_size
        self.player_stacks = player_stacks.copy()
        self.player_bets = player_bets.copy()  # Amount each player has bet this round
        self.big_blind = big_blind
        self.actions_history: List[Action] = []
        self.is_complete = False
        self.current_player = 0
        self.last_aggressor = -1  # Player who last raised/bet
        
    def get_legal_actions(self, player_id: int) -> List[ActionType]:
        """Get legal actions for the current player."""
        legal_actions = []
        
        # Can always fold (except when can check)
        max_bet = max(self.player_bets)
        player_bet = self.player_bets[player_id]
        to_call = max_bet - player_bet
        
        # Fold (unless can check for free)
        if to_call > 0:
            legal_actions.append(ActionType.FOLD)
        
        # Check/Call
        legal_actions.append(ActionType.CHECK_CALL)
        
        # Betting/Raising actions
        if self.player_stacks[player_id] > to_call:  # Has chips left after calling
            remaining_after_call = self.player_stacks[player_id] - to_call
            current_pot = self.pot_size + sum(self.player_bets)
            
            # Calculate bet sizes
            bet_amounts = self._calculate_bet_amounts(current_pot, remaining_after_call)
            
            for action_type in [ActionType.BET_HALF_POT, ActionType.BET_THREE_QUARTER_POT,
                              ActionType.BET_POT, ActionType.BET_1_5_POT, 
                              ActionType.BET_2_POT, ActionType.BET_3_POT]:
                if bet_amounts[action_type] <= remaining_after_call:
                    legal_actions.append(action_type)
            
            # All-in is always legal if player has chips
            legal_actions.append(ActionType.ALL_IN)
        
        return legal_actions
    
    def _calculate_bet_amounts(self, pot_size: int, available_chips: int) -> Dict[ActionType, int]:
        """Calculate actual bet amounts for each action type."""
        bet_amounts = {}
        
        bet_amounts[ActionType.BET_HALF_POT] = min(pot_size // 2, available_chips)
        bet_amounts[ActionType.BET_THREE_QUARTER_POT] = min(pot_size * 3 // 4, available_chips)
        bet_amounts[ActionType.BET_POT] = min(pot_size, available_chips)
        bet_amounts[ActionType.BET_1_5_POT] = min(pot_size * 3 // 2, available_chips)
        bet_amounts[ActionType.BET_2_POT] = min(pot_size * 2, available_chips)
        bet_amounts[ActionType.BET_3_POT] = min(pot_size * 3, available_chips)
        
        return bet_amounts
    
    def apply_action(self, action_type: ActionType, player_id: int) -> bool:
        """
        Apply an action and return whether the betting round is complete.
        
        Returns:
            True if betting round is complete, False otherwise
        """
        if action_type not in self.get_legal_actions(player_id):
            raise ValueError(f"Illegal action {action_type} for player {player_id}")
        
        max_bet = max(self.player_bets)
        player_bet = self.player_bets[player_id]
        to_call = max_bet - player_bet
        
        if action_type == ActionType.FOLD:
            # Player folds - betting round ends
            action = Action(action_type, 0, player_id)
            self.actions_history.append(action)
            self.is_complete = True
            return True
            
        elif action_type == ActionType.CHECK_CALL:
            # Check or call
            call_amount = min(to_call, self.player_stacks[player_id])
            self.player_bets[player_id] += call_amount
            self.player_stacks[player_id] -= call_amount
            
            action = Action(action_type, call_amount, player_id)
            self.actions_history.append(action)
            
            # Check if betting is complete
            if self._is_betting_complete():
                self.is_complete = True
                return True
                
        else:
            # Betting/Raising action
            current_pot = self.pot_size + sum(self.player_bets)
            remaining_after_call = self.player_stacks[player_id] - to_call
            
            if action_type == ActionType.ALL_IN:
                bet_amount = remaining_after_call
            else:
                bet_amounts = self._calculate_bet_amounts(current_pot, remaining_after_call)
                bet_amount = bet_amounts[action_type]
            
            # Apply the bet
            total_amount = to_call + bet_amount
            self.player_bets[player_id] += total_amount
            self.player_stacks[player_id] -= total_amount
            self.last_aggressor = player_id
            
            action = Action(action_type, total_amount, player_id)
            self.actions_history.append(action)
        
        # Move to next player
        self.current_player = 1 - self.current_player
        return False
    
    def _is_betting_complete(self) -> bool:
        """Check if betting round is complete."""
        # If all players have equal bets and someone has acted
        if len(self.actions_history) == 0:
            return False
            
        max_bet = max(self.player_bets)
        
        # All players must have equal bets (or be all-in)
        for i, (bet, stack) in enumerate(zip(self.player_bets, self.player_stacks)):
            if bet != max_bet and stack > 0:  # Player hasn't matched bet and has chips
                return False
        
        # At least one action must have occurred
        if len(self.actions_history) == 0:
            return False
            
        # If there was a bet/raise, the other player must have responded
        if self.last_aggressor != -1:
            # Check if non-aggressor has acted since the last aggression
            last_action = self.actions_history[-1]
            if last_action.player_id == self.last_aggressor:
                return False
        
        return True
    
    def get_pot_contribution(self) -> List[int]:
        """Get how much each player contributed to the pot this round."""
        return self.player_bets.copy()
    
    def get_total_pot(self) -> int:
        """Get total pot size including this round's bets."""
        return self.pot_size + sum(self.player_bets)


class PotManager:
    """Manages pot and side pots for all-in situations."""
    
    def __init__(self):
        self.main_pot = 0
        self.side_pots: List[Dict] = []  # Each side pot has 'amount' and 'eligible_players'
    
    def add_bets(self, player_bets: List[int], player_stacks: List[int]):
        """Add bets to appropriate pots, handling all-in situations."""
        # For HUNL, side pots are simpler since only 2 players
        total_bets = sum(player_bets)
        
        # Check if anyone is all-in
        all_in_players = [i for i, stack in enumerate(player_stacks) if stack == 0]
        
        if not all_in_players:
            # No all-ins, add everything to main pot
            self.main_pot += total_bets
        else:
            # Handle all-in situation
            min_bet = min(player_bets)
            self.main_pot += min_bet * len(player_bets)
            
            # Remaining goes to side pot (only the non-all-in player can win this)
            remaining = total_bets - min_bet * len(player_bets)
            if remaining > 0:
                non_all_in_players = [i for i in range(len(player_stacks)) if i not in all_in_players]
                self.side_pots.append({
                    'amount': remaining,
                    'eligible_players': non_all_in_players
                })
    
    def get_total_pot(self) -> int:
        """Get total pot size."""
        return self.main_pot + sum(pot['amount'] for pot in self.side_pots)
    
    def distribute_winnings(self, winners: List[int]) -> Dict[int, int]:
        """Distribute pot to winners, handling side pots."""
        winnings = {player: 0 for player in range(2)}  # HUNL has 2 players
        
        # Distribute main pot
        if winners:
            main_pot_share = self.main_pot // len(winners)
            for winner in winners:
                winnings[winner] += main_pot_share
        
        # Distribute side pots
        for side_pot in self.side_pots:
            eligible_winners = [w for w in winners if w in side_pot['eligible_players']]
            if eligible_winners:
                side_pot_share = side_pot['amount'] // len(eligible_winners)
                for winner in eligible_winners:
                    winnings[winner] += side_pot_share

        return winnings

    def reset(self):
        """Reset pot manager for new hand."""
        self.main_pot = 0
        self.side_pots = []
