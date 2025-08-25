"""
Card utilities for poker game implementation.
Handles card representation, deck management, and hand evaluation.
"""

import random
from enum import IntEnum
from typing import List, Tuple, Optional
import numpy as np


class Suit(IntEnum):
    """Card suits enumeration."""
    SPADES = 0
    HEARTS = 1
    DIAMONDS = 2
    CLUBS = 3


class Rank(IntEnum):
    """Card ranks enumeration (2=0, 3=1, ..., A=12)."""
    TWO = 0
    THREE = 1
    FOUR = 2
    FIVE = 3
    SIX = 4
    SEVEN = 5
    EIGHT = 6
    NINE = 7
    TEN = 8
    JACK = 9
    QUEEN = 10
    KING = 11
    ACE = 12


class HandRank(IntEnum):
    """Poker hand rankings."""
    HIGH_CARD = 0
    PAIR = 1
    TWO_PAIR = 2
    THREE_OF_A_KIND = 3
    STRAIGHT = 4
    FLUSH = 5
    FULL_HOUSE = 6
    FOUR_OF_A_KIND = 7
    STRAIGHT_FLUSH = 8
    ROYAL_FLUSH = 9


class Card:
    """Represents a playing card."""
    
    def __init__(self, suit: Suit, rank: Rank):
        self.suit = suit
        self.rank = rank
    
    def __str__(self) -> str:
        rank_str = "23456789TJQKA"[self.rank]
        suit_str = "SHDC"[self.suit]
        return f"{rank_str}{suit_str}"
    
    def __repr__(self) -> str:
        return f"Card({self.suit}, {self.rank})"
    
    def __eq__(self, other) -> bool:
        return isinstance(other, Card) and self.suit == other.suit and self.rank == other.rank
    
    def __hash__(self) -> int:
        return hash((self.suit, self.rank))
    
    def to_index(self) -> int:
        """Convert card to unique index (0-51)."""
        return self.suit * 13 + self.rank


class Deck:
    """Standard 52-card deck."""

    def __init__(self, seed: Optional[int] = None):
        self.cards = []
        self.reset()
        random.shuffle(self.cards)


    def reset(self):
        """Reset deck to full 52 cards."""
        self.cards = []
        for suit in Suit:
            for rank in Rank:
                self.cards.append(Card(suit, rank))
        self.shuffle()

    def shuffle(self):
        """Shuffle the deck."""
        random.shuffle(self.cards)
    
    def deal(self) -> Card:
        """Deal one card from the deck."""
        if not self.cards:
            raise ValueError("Cannot deal from empty deck")
        return self.cards.pop()
    
    def deal_multiple(self, count: int) -> List[Card]:
        """Deal multiple cards from the deck."""
        return [self.deal() for _ in range(count)]
    
    def cards_remaining(self) -> int:
        """Number of cards remaining in deck."""
        return len(self.cards)


class HandEvaluator:
    """Evaluates poker hands and determines winners."""
    
    @staticmethod
    def evaluate_hand(cards: List[Card]) -> Tuple[HandRank, List[int]]:
        """
        Evaluate a poker hand (5-7 cards) and return rank and tiebreakers.
        
        Args:
            cards: List of 5-7 cards to evaluate
            
        Returns:
            Tuple of (hand_rank, tiebreaker_values)
        """
        if len(cards) < 5:
            raise ValueError("Need at least 5 cards to evaluate hand")
        
        # For 6-7 cards, find the best 5-card hand
        if len(cards) > 5:
            best_rank = HandRank.HIGH_CARD
            best_tiebreakers = []
            
            from itertools import combinations
            for combo in combinations(cards, 5):
                rank, tiebreakers = HandEvaluator._evaluate_five_cards(list(combo))
                if rank > best_rank or (rank == best_rank and tiebreakers > best_tiebreakers):
                    best_rank = rank
                    best_tiebreakers = tiebreakers
            
            return best_rank, best_tiebreakers
        else:
            return HandEvaluator._evaluate_five_cards(cards)
    
    @staticmethod
    def _evaluate_five_cards(cards: List[Card]) -> Tuple[HandRank, List[int]]:
        """Evaluate exactly 5 cards."""
        ranks = [card.rank for card in cards]
        suits = [card.suit for card in cards]
        
        # Count ranks
        rank_counts = {}
        for rank in ranks:
            rank_counts[rank] = rank_counts.get(rank, 0) + 1
        
        # Sort by count, then by rank (descending)
        sorted_counts = sorted(rank_counts.items(), key=lambda x: (x[1], x[0]), reverse=True)
        counts = [count for _, count in sorted_counts]
        sorted_ranks = [rank for rank, _ in sorted_counts]
        
        # Check for flush
        is_flush = len(set(suits)) == 1
        
        # Check for straight
        is_straight = False
        straight_high = 0
        
        # Regular straight check
        sorted_unique_ranks = sorted(set(ranks), reverse=True)
        if len(sorted_unique_ranks) == 5:
            if sorted_unique_ranks[0] - sorted_unique_ranks[4] == 4:
                is_straight = True
                straight_high = sorted_unique_ranks[0]
            # Check for A-2-3-4-5 straight (wheel)
            elif sorted_unique_ranks == [12, 3, 2, 1, 0]:  # A, 4, 3, 2, 2
                is_straight = True
                straight_high = 3  # 5-high straight
        
        # Determine hand rank and tiebreakers
        if is_straight and is_flush:
            if straight_high == 12:  # A-K-Q-J-T
                return HandRank.ROYAL_FLUSH, [straight_high]
            else:
                return HandRank.STRAIGHT_FLUSH, [straight_high]
        elif counts == [4, 1]:
            return HandRank.FOUR_OF_A_KIND, [sorted_ranks[0], sorted_ranks[1]]
        elif counts == [3, 2]:
            return HandRank.FULL_HOUSE, [sorted_ranks[0], sorted_ranks[1]]
        elif is_flush:
            return HandRank.FLUSH, sorted(ranks, reverse=True)
        elif is_straight:
            return HandRank.STRAIGHT, [straight_high]
        elif counts == [3, 1, 1]:
            return HandRank.THREE_OF_A_KIND, [sorted_ranks[0]] + sorted(sorted_ranks[1:], reverse=True)
        elif counts == [2, 2, 1]:
            pairs = sorted([rank for rank, count in rank_counts.items() if count == 2], reverse=True)
            kicker = [rank for rank, count in rank_counts.items() if count == 1][0]
            return HandRank.TWO_PAIR, pairs + [kicker]
        elif counts == [2, 1, 1, 1]:
            pair_rank = [rank for rank, count in rank_counts.items() if count == 2][0]
            kickers = sorted([rank for rank, count in rank_counts.items() if count == 1], reverse=True)
            return HandRank.PAIR, [pair_rank] + kickers
        else:
            return HandRank.HIGH_CARD, sorted(ranks, reverse=True)
    
    @staticmethod
    def compare_hands(hand1: List[Card], hand2: List[Card]) -> int:
        """
        Compare two hands and return winner.
        
        Returns:
            1 if hand1 wins, -1 if hand2 wins, 0 if tie
        """
        rank1, tiebreakers1 = HandEvaluator.evaluate_hand(hand1)
        rank2, tiebreakers2 = HandEvaluator.evaluate_hand(hand2)
        
        if rank1 > rank2:
            return 1
        elif rank1 < rank2:
            return -1
        else:
            # Same rank, compare tiebreakers
            for t1, t2 in zip(tiebreakers1, tiebreakers2):
                if t1 > t2:
                    return 1
                elif t1 < t2:
                    return -1
            return 0  # Exact tie
