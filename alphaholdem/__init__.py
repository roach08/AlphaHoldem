"""
AlphaHoldem: High-Performance AI for Heads-Up No-Limit Texas Hold'em

This package implements the AlphaHoldem system from the AAAI-22 paper,
featuring end-to-end reinforcement learning for poker without CFR or abstractions.
"""

__version__ = "1.0.0"
__author__ = "AlphaHoldem Team"

from .environment import HUNLEnvironment
from .models import AlphaHoldemNet
from .evaluation import Evaluator

# Import training components with graceful fallback
try:
    from .training import TrinaClipPPO, SelfPlayTrainer
    TRAINING_AVAILABLE = True
except ImportError as e:
    # Create dummy classes for environments without MPI
    class TrinaClipPPO:
        def __init__(self, *args, **kwargs):
            raise ImportError(f"TrinaClipPPO not available: {e}")

    class SelfPlayTrainer:
        def __init__(self, *args, **kwargs):
            raise ImportError(f"SelfPlayTrainer not available: {e}")

    TRAINING_AVAILABLE = False

__all__ = [
    "HUNLEnvironment",
    "AlphaHoldemNet",
    "TrinaClipPPO",
    "SelfPlayTrainer",
    "Evaluator",
    "TRAINING_AVAILABLE",
]
