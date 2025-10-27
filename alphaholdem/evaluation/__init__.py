"""
Evaluation module for AlphaHoldem.

Implements evaluation against baselines, performance metrics,
and statistical analysis of results.
"""

from .evaluator import Evaluator
from .baselines import  RandomBaseline #SlumbotBaseline,
from .metrics import PokerMetrics, StatisticalAnalysis

__all__ = [
    "Evaluator",
    #"SlumbotBaseline",
    "RandomBaseline", 
    "PokerMetrics",
    "StatisticalAnalysis",
]
