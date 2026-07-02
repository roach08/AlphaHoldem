"""
Training module for AlphaHoldem.

Implements the training algorithms including:
- Trinal-Clip PPO loss
- Self-play training system
- K-Best agent pool management
"""

from .ppo_loss import TrinaClipPPO
from .agent_pool import AgentPool
from .experience_buffer import ExperienceBuffer, OnPolicyRolloutBuffer

# Import SelfPlayTrainer with graceful fallback for MPI issues
try:
    from .self_play import SelfPlayTrainer
    SELF_PLAY_AVAILABLE = True
except ImportError as e:
    # Create dummy class for single GPU training without MPI
    class SelfPlayTrainer:
        def __init__(self, *args, **kwargs):
            raise ImportError(f"SelfPlayTrainer not available: {e}")

    SELF_PLAY_AVAILABLE = False

__all__ = [
    "TrinaClipPPO",
    "SelfPlayTrainer",
    "AgentPool",
    "ExperienceBuffer",
    "OnPolicyRolloutBuffer",
    "SELF_PLAY_AVAILABLE",
]
