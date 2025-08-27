"""
Trinal-Clip PPO Loss Implementation.

Implements the custom PPO loss function from the AlphaHoldem paper:
- Policy loss with triple clipping (L_tcp)
- Value loss with dynamic clipping (L_tcv)  
- Enhanced stability for poker training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import numpy as np


class TrinaClipPPO:
    """
    Trinal-Clip PPO implementation for AlphaHoldem.
    
    Implements the enhanced PPO loss from Equations (3) and (4) in the paper:
    - L_tcp: Policy loss with triple clipping
    - L_tcv: Value loss with dynamic clipping based on chip amounts
    """
    
    def __init__(self,
                 epsilon: float = 0.2,           # Standard PPO clip parameter
                 delta1: float = 3.0,            # Additional clip for negative advantage
                 value_loss_coef: float = 1.0,   # Value loss coefficient
                 entropy_coef: float = 0.01,     # Entropy bonus coefficient
                 max_grad_norm: float = 0.5,     # Gradient clipping
                 normalize_advantages: bool = False,  # FIXED: Paper doesn't use advantage normalization
                 reward_scale: float = 1.0):     # Reward scaling factor for dynamic clipping

        self.epsilon = epsilon
        self.delta1 = delta1
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.normalize_advantages = normalize_advantages
        self.reward_scale = reward_scale
        
    def compute_loss(self, 
                    policy_logits: torch.Tensor,
                    values: torch.Tensor,
                    actions: torch.Tensor,
                    old_log_probs: torch.Tensor,
                    advantages: torch.Tensor,
                    returns: torch.Tensor,
                    chips_placed_player: torch.Tensor,
                    chips_placed_opponent: torch.Tensor,
                    action_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Compute Trinal-Clip PPO loss.
        
        Args:
            policy_logits: Current policy logits (batch_size, num_actions)
            values: Current value estimates (batch_size,)
            actions: Actions taken (batch_size,)
            old_log_probs: Log probabilities from old policy (batch_size,)
            advantages: Advantage estimates (batch_size,)
            returns: Discounted returns (batch_size,)
            chips_placed_player: Chips placed by current player (batch_size,)
            chips_placed_opponent: Chips placed by opponent (batch_size,)
            action_mask: Legal action mask (batch_size, num_actions)
            
        Returns:
            Dictionary containing loss components
        """
        batch_size = policy_logits.size(0)
        
        # Apply action mask if provided (use safer masking)
        if action_mask is not None:
            # action_mask should be 1 for legal actions, 0 for illegal
            # Add large negative value to illegal actions instead of 1e9
            masked_logits = policy_logits + (action_mask - 1) * 1e6  # Reduced from 1e9
        else:
            masked_logits = policy_logits
        
        # Compute current log probabilities
        log_probs = F.log_softmax(masked_logits, dim=-1)
        current_log_probs = log_probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        
        # Compute probability ratio
        ratio = torch.exp(current_log_probs - old_log_probs)

        # FIXED: Remove advantage normalization as per paper specification
        # The paper's advantage function should maintain its absolute scale
        if self.normalize_advantages and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # === Policy Loss (L_tcp) - Equation (3) ===
        policy_loss = self._compute_trinal_clip_policy_loss(ratio, advantages)

        # === Value Loss (L_tcv) - Equation (4) ===
        # FIXED: Implement correct Trinal-Clip value loss with dynamic clipping
        value_loss = self._compute_trinal_clip_value_loss(values, returns, chips_placed_player, chips_placed_opponent)
        
        # === Entropy Loss ===
        probs = F.softmax(masked_logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1).mean()
        
        # === Total Loss ===
        total_loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy

        # Safety clamp to prevent extreme losses
        total_loss = torch.clamp(total_loss, -1000.0, 1000.0)
        
        # Additional metrics
        with torch.no_grad():
            # Clipping statistics
            clipped_ratio = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon)
            clip_fraction = torch.mean((torch.abs(ratio - clipped_ratio) > 1e-6).float())
            
            # KL divergence approximation
            kl_div = torch.mean(old_log_probs - current_log_probs)
            
            # Value prediction accuracy
            value_error = torch.mean(torch.abs(values - returns))
        
        # Enhanced logging for debugging
        advantage_stats = {
            'advantage_mean': torch.mean(advantages),
            'advantage_std': torch.std(advantages),
            'advantage_min': torch.min(advantages),
            'advantage_max': torch.max(advantages)
        }

        clipping_stats = {
            'delta2_mean': torch.mean(chips_placed_player * self.reward_scale),
            'delta3_mean': torch.mean(chips_placed_opponent * self.reward_scale),
            'returns_mean': torch.mean(returns),
            'returns_std': torch.std(returns)
        }

        # Anomaly detection for extreme values
        anomalies = {}
        if torch.abs(torch.mean(advantages)) > 100.0:
            anomalies['extreme_advantages'] = True
        if torch.mean(returns) > 1000.0 or torch.mean(returns) < -1000.0:
            anomalies['extreme_returns'] = True
        if value_loss > 1000.0:
            anomalies['extreme_value_loss'] = True
        if policy_loss > 100.0:
            anomalies['extreme_policy_loss'] = True

        return {
            'total_loss': total_loss,
            'policy_loss': policy_loss,
            'value_loss': value_loss,
            'entropy': entropy,
            'clip_fraction': clip_fraction,
            'kl_divergence': kl_div,
            'value_error': value_error,
            'ratio_mean': torch.mean(ratio),
            **advantage_stats,
            **clipping_stats,
            **anomalies
        }
    
    def _compute_trinal_clip_policy_loss(self, ratio: torch.Tensor, 
                                        advantages: torch.Tensor) -> torch.Tensor:
        """
        Compute policy loss with triple clipping (Equation 3).
        
        L_tcp = E[min(r_t * A_t, clip(r_t, 1-ε, 1+ε) * A_t, δ1 * A_t)]
        where the third term only applies when A_t < 0.
        """
        # Standard PPO clipping
        clipped_ratio = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon)
        
        # Compute policy objectives
        obj1 = ratio * advantages
        obj2 = clipped_ratio * advantages
        
        # Third objective: Apply additional clipping for negative advantages (δ1 = 3)
        # This term is only active when advantages are negative
        # neg_adv_mask = advantages < 0
        # obj3 = torch.full_like(obj1, float('inf'))  # Initialize with infinity
        # obj3[neg_adv_mask] = (self.delta1 * advantages)[neg_adv_mask]

        # The ratio should be clipped between the standard PPO clip and δ1
        clipped_ratio_trinal = torch.clamp(ratio, clipped_ratio, torch.full_like(ratio, self.delta1))
        obj3 = clipped_ratio_trinal * advantages

        # Take minimum of the three objectives
        policy_objective = torch.min(torch.min(obj1, obj2), obj3)
        
        # Return negative for minimization
        return -torch.mean(policy_objective)


    def _compute_trinal_clip_value_loss(self, values: torch.Tensor, returns: torch.Tensor,
                                       chips_placed_player: torch.Tensor,
                                       chips_placed_opponent: torch.Tensor) -> torch.Tensor:
        """
        Compute value loss with dynamic clipping (Equation 4).

        L_tcv = E[(clip(R^γ_t, -δ2, δ3) - V_θ(st))^2]
        where δ2 = chips_placed_player, δ3 = chips_placed_opponent
        """
        # Apply reward scaling to clipping bounds if needed
        delta2 = chips_placed_player * self.reward_scale  # Lower bound (negative)
        delta3 = chips_placed_opponent * self.reward_scale  # Upper bound (positive)

        # Clamp extreme values to prevent training instability
        # Max clipping bounds based on typical poker game ranges
        # max_clip_value = 200.0 * self.reward_scale  # 200 big blinds equivalent
        # delta2 = torch.clamp(delta2, min=0.1 * self.reward_scale, max=max_clip_value)
        # delta3 = torch.clamp(delta3, min=0.1 * self.reward_scale, max=max_clip_value)

        # Apply dynamic clipping to returns: clip(R^γ_t, -δ2, δ3)
        clipped_returns = torch.clamp(returns, -delta2, delta3)

        # Compute MSE loss between values and clipped returns
        value_loss = F.mse_loss(values.squeeze(-1), clipped_returns)

        return value_loss

    def update_parameters(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                         loss_dict: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Update model parameters with gradient clipping.
        
        Args:
            model: Neural network model
            optimizer: Optimizer
            loss_dict: Dictionary containing loss components
            
        Returns:
            Dictionary with gradient statistics
        """
        # Backward pass
        optimizer.zero_grad()
        loss_dict['total_loss'].backward()
        
        # Gradient clipping
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), self.max_grad_norm
        )
        
        # Optimizer step
        optimizer.step()
        
        # Compute gradient statistics
        grad_stats = {
            'grad_norm': grad_norm.item(),
            'grad_norm_clipped': min(grad_norm.item(), self.max_grad_norm)
        }
        
        return grad_stats


class GAECalculator:
    """
    Generalized Advantage Estimation (GAE) calculator.
    Used to compute advantages for PPO training.
    """
    
    def __init__(self, gamma: float = 0.999, gae_lambda: float = 0.95):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
    
    def compute_gae(self, rewards: torch.Tensor, values: torch.Tensor,
                   dones: torch.Tensor, next_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute GAE advantages and returns.
        
        Args:
            rewards: Rewards (batch_size, seq_len)
            values: Value estimates (batch_size, seq_len)
            dones: Done flags (batch_size, seq_len)
            next_values: Next state values (batch_size, seq_len)
            
        Returns:
            Tuple of (advantages, returns)
        """
        batch_size, seq_len = rewards.shape
        
        advantages = torch.zeros_like(rewards)
        returns = torch.zeros_like(rewards)
        
        # Compute advantages using GAE
        gae = 0
        for t in reversed(range(seq_len)):
            # The next value is from the passed-in next_values tensor
            next_value = next_values[:, t]

            # TD error
            delta = rewards[:, t] + self.gamma * next_value * (1 - dones[:, t]) - values[:, t]
            
            # GAE
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[:, t]) * gae
            advantages[:, t] = gae
        
        # Compute returns
        returns = advantages + values
        
        return advantages, returns
    
    def compute_simple_returns(self, rewards: torch.Tensor, 
                              dones: torch.Tensor) -> torch.Tensor:
        """
        Compute simple discounted returns without GAE.
        
        Args:
            rewards: Rewards (batch_size, seq_len)
            dones: Done flags (batch_size, seq_len)
            
        Returns:
            Discounted returns
        """
        batch_size, seq_len = rewards.shape
        returns = torch.zeros_like(rewards)
        
        for t in reversed(range(seq_len)):
            if t == seq_len - 1:
                returns[:, t] = rewards[:, t]
            else:
                returns[:, t] = rewards[:, t] + self.gamma * returns[:, t + 1] * (1 - dones[:, t])
        
        return returns

