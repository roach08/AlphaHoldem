"""
Experience Buffer for AlphaHoldem Training.

Manages storage and sampling of experience data for PPO training.
Handles the large-scale data collection from self-play games.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import deque
import random
from dataclasses import dataclass
from .ppo_loss import GAECalculator


@dataclass
class Experience:
    """Single experience tuple for training."""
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


class ExperienceBuffer:
    """
    Experience buffer for storing and sampling training data.

    Manages the replay buffer for off-policy PPO training with
    efficient memory usage and sampling strategies.
    """

    def __init__(self,
                 gae_calculator: GAECalculator,
                 max_size: int = 10000000,  # 1B experiences
                 batch_size: int = 1024,
                 sequence_length: int = 128,
                 device: str = 'cuda'):

        self.gae_calculator = gae_calculator
        self.batch_size = batch_size
        self.max_size = max_size

        self.sequence_length = sequence_length
        self.device = device

        # Storage buffers
        self.experiences = deque(maxlen=max_size)
        self.current_size = 0
        self.last_trajectory_size = 0

        # Batch storage for efficient sampling
        self._batch_cache = {}
        self._cache_valid = False

        # Statistics
        self.total_added = 0
        self.total_sampled = 0

    def add_experience(self, experience: Experience):
        """Add single experience to buffer."""
        self.experiences.append(experience)
        self.current_size = len(self.experiences)
        self.total_added += 1
        self._cache_valid = False

    def add_batch_experiences(self, experiences: List[Experience]):
        """Add batch of experiences efficiently."""
        for exp in experiences:
            self.experiences.append(exp)

        self.current_size = len(self.experiences)
        self.total_added += len(experiences)
        self.last_trajectory_size = len(experiences)
        self._cache_valid = False

    def add_episode_data(self,
                        card_tensors: List[torch.Tensor],
                        action_tensors: List[torch.Tensor],
                        actions: List[int],
                        rewards: List[float],
                        values: List[float],
                        log_probs: List[float],
                        dones: List[bool],
                        chips_placed_player: List[float],
                        chips_placed_opponent: List[float],
                        action_masks: Optional[List[torch.Tensor]] = None):
        """
        Add complete episode data to buffer, using the GAE calculator.
        """
        episode_length = len(actions)
        if episode_length == 0:
            return

        # Convert lists to tensors for GAE calculation
        rewards_t = torch.tensor(rewards, dtype=torch.float32)
        values_t = torch.tensor(values, dtype=torch.float32)
        dones_t = torch.tensor(dones, dtype=torch.float32)

        # The next value for the last state is 0, as the episode is done
        next_values_t = torch.cat((values_t[1:], torch.tensor([0.0], dtype=torch.float32)))

        # Reshape for GAE calculator (batch_size=1)
        rewards_t = rewards_t.unsqueeze(0)
        values_t = values_t.unsqueeze(0)
        dones_t = dones_t.unsqueeze(0)
        next_values_t = next_values_t.unsqueeze(0)

        # Compute advantages and returns using the centralized GAE calculator
        advantages_t, returns_t = self.gae_calculator.compute_gae(
            rewards=rewards_t,
            values=values_t,
            dones=dones_t,
            next_values=next_values_t
        )

        # Squeeze back to 1D and convert to lists
        advantages = advantages_t.squeeze(0).tolist()
        returns = returns_t.squeeze(0).tolist()

        # Create experiences
        experiences = []
        for i in range(episode_length):
            exp = Experience(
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
                action_mask=action_masks[i] if action_masks else None
            )
            experiences.append(exp)

        self.add_batch_experiences(experiences)


    def sample_batch(self) -> Dict[str, torch.Tensor]:
        """
        Sample a batch using a hybrid on-policy/off-policy strategy.

        Returns:
            Dictionary containing batched tensors
        """
        sample_size = min(self.current_size, self.batch_size)
        if sample_size == 0:
            raise ValueError("No experiences to sample.")

        on_policy_size = sample_size // 2
        off_policy_size = sample_size - on_policy_size

        sampled_experiences = []

        # 1. On-policy sampling from the most recent trajectory
        if self.last_trajectory_size > 0:
            on_policy_experiences = list(self.experiences)[-self.last_trajectory_size:]
            sampled_experiences.extend(random.sample(on_policy_experiences, min(on_policy_size, len(on_policy_experiences))))

        # 2. Off-policy sampling from the rest of the buffer
        if self.current_size > self.last_trajectory_size and off_policy_size > 0:
            off_policy_experiences = list(self.experiences)[:-self.last_trajectory_size]
            sampled_experiences.extend(random.sample(off_policy_experiences, min(off_policy_size, len(off_policy_experiences))))

        # Fill if necessary (e.g., if on-policy was smaller than half the batch)
        fill_size = sample_size - len(sampled_experiences)
        if fill_size > 0:
            sampled_experiences.extend(random.sample(list(self.experiences), fill_size))

        # Convert to tensors
        batch = self._experiences_to_tensors(sampled_experiences)
        self.total_sampled += len(sampled_experiences)

        return batch
    

    def sample_sequences(self, num_sequences: int) -> Dict[str, torch.Tensor]:
        """
        Sample sequences of experiences for RNN training.

        Args:
            num_sequences: Number of sequences to sample

        Returns:
            Dictionary containing batched sequence tensors
        """
        if self.current_size < num_sequences * self.sequence_length:
            raise ValueError("Not enough experiences for sequence sampling")

        sequences = []
        for _ in range(num_sequences):
            # Sample random starting point
            start_idx = random.randint(0, self.current_size - self.sequence_length)
            sequence = list(self.experiences)[start_idx:start_idx + self.sequence_length]
            sequences.extend(sequence)


    def _experiences_to_tensors(self, experiences: List[Experience]) -> Dict[str, torch.Tensor]:
        """Convert list of experiences to tensor dictionary."""
        batch_size = len(experiences)

        # Get tensor shapes from first experience
        first_exp = experiences[0]
        card_shape = first_exp.card_tensor.shape
        action_shape = first_exp.action_tensor.shape

        # Initialize tensors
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

        # Handle action masks
        has_masks = experiences[0].action_mask is not None
        if has_masks:
            mask_shape = experiences[0].action_mask.shape
            action_masks = torch.zeros((batch_size,) + mask_shape, device=self.device)
        else:
            action_masks = None

        # Fill tensors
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
            'card_tensors': card_tensors,
            'action_tensors': action_tensors,
            'actions': actions,
            'rewards': rewards,
            'values': values,
            'log_probs': log_probs,
            'advantages': advantages,
            'returns': returns,
            'dones': dones,
            'chips_placed_player': chips_player,
            'chips_placed_opponent': chips_opponent
        }

        if action_masks is not None:
            batch['action_masks'] = action_masks

        return batch



    def clear(self):
        """Clear all experiences from buffer."""
        self.experiences.clear()
        self.current_size = 0
        self._cache_valid = False

    def get_statistics(self) -> Dict[str, Any]:
        """Get buffer statistics."""
        if self.current_size == 0:
            return {
                'size': 0,
                'capacity': self.max_size,
                'utilization': 0.0,
                'total_added': self.total_added,
                'total_sampled': self.total_sampled
            }

        # Sample some experiences for statistics
        sample_size = min(1000, self.current_size)
        sample_experiences = random.sample(list(self.experiences), sample_size)

        rewards = [exp.reward for exp in sample_experiences]
        values = [exp.value for exp in sample_experiences]
        advantages = [exp.advantage for exp in sample_experiences]

        return {
            'size': self.current_size,
            'capacity': self.max_size,
            'utilization': self.current_size / self.max_size,
            'total_added': self.total_added,
            'total_sampled': self.total_sampled,
            'reward_mean': np.mean(rewards),
            'reward_std': np.std(rewards),
            'value_mean': np.mean(values),
            'value_std': np.std(values),
            'advantage_mean': np.mean(advantages),
            'advantage_std': np.std(advantages)
        }

    def save_buffer(self, filepath: str):
        """Save buffer to disk."""
        data = {
            'experiences': list(self.experiences),
            'current_size': self.current_size,
            'total_added': self.total_added,
            'total_sampled': self.total_sampled
        }
        torch.save(data, filepath)

    def load_buffer(self, filepath: str):
        """Load buffer from disk."""
        data = torch.load(filepath)
        self.experiences = deque(data['experiences'], maxlen=self.max_size)
        self.current_size = data['current_size']
        self.total_added = data['total_added']
        self.total_sampled = data['total_sampled']
        self._cache_valid = False


