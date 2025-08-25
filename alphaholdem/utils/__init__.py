"""
Utility modules for AlphaHoldem.

Provides logging, metrics tracking, distributed training support,
and other helper functions.
"""

from .logging import setup_logger
from .metrics import MetricsTracker
from .memory import MemoryManager

# Import distributed components with graceful fallback
try:
    from .distributed import DistributedTrainer, setup_distributed
    DISTRIBUTED_AVAILABLE = True
except ImportError as e:
    # Create dummy classes for single GPU training
    class DistributedTrainer:
        def __init__(self, *args, **kwargs):
            raise ImportError(f"Distributed training not available: {e}")

    def setup_distributed(*args, **kwargs):
        raise ImportError(f"Distributed training not available: {e}")

    DISTRIBUTED_AVAILABLE = False

__all__ = [
    "setup_logger",
    "MetricsTracker",
    "DistributedTrainer",
    "setup_distributed",
    "MemoryManager",
    "DISTRIBUTED_AVAILABLE",
]
