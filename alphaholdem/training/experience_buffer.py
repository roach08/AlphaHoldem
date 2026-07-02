"""
On-policy rollout utilities for AlphaHoldem PPO training.

This module intentionally does not store transitions across iterations. It
builds a tensor batch from the current main-agent rollout, then the trainer
discards that batch after PPO updates.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from .ppo_loss import GAECalculator


@dataclass
class Experience:
    """Single on-policy experience tuple for training."""

    card_tensor: torch.Tensor
    action_tensor: torch.Tensor
    action: int
    reward: float
    value: float
    log_prob: float
    advantage: float
    return_value: float
    done: bool
    chips_placed_player: float
    chips_placed_opponent: float
    action_mask: Optional[torch.Tensor] = None


class OnPolicyRolloutBuffer:
    """Build current-iteration PPO rollout batches without replay."""

    def __init__(self, gae_calculator: GAECalculator, device: str = "cuda"):
        self.gae_calculator = gae_calculator
        self.device = device

    def build_episode_experiences(
        self,
        card_tensors: List[torch.Tensor],
        action_tensors: List[torch.Tensor],
        actions: List[int],
        rewards: List[float],
        values: List[float],
        log_probs: List[float],
        dones: List[bool],
        chips_placed_player: List[float],
        chips_placed_opponent: List[float],
        action_masks: Optional[List[torch.Tensor]] = None,
    ) -> List[Experience]:
        """Create GAE-annotated experiences for one completed episode."""
        episode_length = len(actions)
        if episode_length == 0:
            return []

        if not dones or not dones[-1]:
            raise ValueError("On-policy PPO rollout episodes must end at a terminal state.")

        rewards_t = torch.tensor(rewards, dtype=torch.float32)
        values_t = torch.tensor(values, dtype=torch.float32)
        dones_t = torch.tensor(dones, dtype=torch.float32)
        next_values_t = torch.cat((values_t[1:], torch.tensor([0.0], dtype=torch.float32)))

        advantages_t, returns_t = self.gae_calculator.compute_gae(
            rewards=rewards_t.unsqueeze(0),
            values=values_t.unsqueeze(0),
            dones=dones_t.unsqueeze(0),
            next_values=next_values_t.unsqueeze(0),
        )

        advantages = advantages_t.squeeze(0).tolist()
        returns = returns_t.squeeze(0).tolist()

        experiences = []
        for i in range(episode_length):
            experiences.append(
                Experience(
                    card_tensor=card_tensors[i],
                    action_tensor=action_tensors[i],
                    action=actions[i],
                    reward=rewards[i],
                    value=values[i],
                    log_prob=log_probs[i],
                    advantage=advantages[i],
                    return_value=returns[i],
                    done=dones[i],
                    chips_placed_player=chips_placed_player[i],
                    chips_placed_opponent=chips_placed_opponent[i],
                    action_mask=action_masks[i] if action_masks else None,
                )
            )

        return experiences

    def build_batch(self, experiences: List[Experience]) -> Dict[str, torch.Tensor]:
        """Convert rollout experiences to tensors on the trainer device."""
        if not experiences:
            return {}

        batch_size = len(experiences)
        first_exp = experiences[0]
        card_shape = first_exp.card_tensor.shape
        action_shape = first_exp.action_tensor.shape

        card_tensors = torch.zeros((batch_size,) + card_shape, device=self.device)
        action_tensors = torch.zeros((batch_size,) + action_shape, device=self.device)
        actions = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        rewards = torch.zeros(batch_size, device=self.device)
        values = torch.zeros(batch_size, device=self.device)
        log_probs = torch.zeros(batch_size, device=self.device)
        advantages = torch.zeros(batch_size, device=self.device)
        returns = torch.zeros(batch_size, device=self.device)
        dones = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        chips_player = torch.zeros(batch_size, device=self.device)
        chips_opponent = torch.zeros(batch_size, device=self.device)

        has_masks = first_exp.action_mask is not None
        if has_masks:
            mask_shape = first_exp.action_mask.shape
            action_masks = torch.zeros((batch_size,) + mask_shape, device=self.device)
        else:
            action_masks = None

        for i, exp in enumerate(experiences):
            card_tensors[i] = exp.card_tensor.to(self.device)
            action_tensors[i] = exp.action_tensor.to(self.device)
            actions[i] = exp.action
            rewards[i] = exp.reward
            values[i] = exp.value
            log_probs[i] = exp.log_prob
            advantages[i] = exp.advantage
            returns[i] = exp.return_value
            dones[i] = exp.done
            chips_player[i] = exp.chips_placed_player
            chips_opponent[i] = exp.chips_placed_opponent

            if has_masks and exp.action_mask is not None:
                action_masks[i] = exp.action_mask.to(self.device)

        batch = {
            "card_tensors": card_tensors,
            "action_tensors": action_tensors,
            "actions": actions,
            "rewards": rewards,
            "values": values,
            "log_probs": log_probs,
            "advantages": advantages,
            "returns": returns,
            "dones": dones,
            "chips_placed_player": chips_player,
            "chips_placed_opponent": chips_opponent,
        }

        if action_masks is not None:
            batch["action_masks"] = action_masks

        return batch


# Backward-compatible import alias for older callers. It is on-policy only.
ExperienceBuffer = OnPolicyRolloutBuffer
