"""
AlphaHoldem Neural Network Architecture.

Implements the complete pseudo-Siamese network from the AAAI-22 paper:
- Separate ConvNet streams for card and action tensors
- Fusion network with fully connected layers
- Actor-critic outputs (policy and value)
- ~8.6M parameters total
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Any, Optional
import numpy as np

from .components import CardConvNet, ActionConvNet, FusionNetwork
from .state_representation import StateEncoder


class AlphaHoldemNet(nn.Module):
    """
    Complete AlphaHoldem neural network architecture.
    
    Implements the pseudo-Siamese design with:
    - Card ConvNet: Processes 6×4×13 card tensor
    - Action ConvNet: Processes 24×4×9 action tensor  
    - Fusion Network: Combines features and produces outputs
    
    Target: ~8.6M parameters (1.8M ConvNets + 6.8M FCN)
    """
    
    def __init__(self,
                 card_channels: int = 6,
                 action_channels: int = 24,
                 conv_channels: int = 64,
                 num_resnet_blocks: int = 3,
                 fc_hidden_sizes: list = [1024, 512],
                 num_actions: int = 9,
                 dropout_rate: float = 0.1,
                 use_attention: bool = False,
                 verbose: bool = True):
        super(AlphaHoldemNet, self).__init__()
        
        self.card_channels = card_channels
        self.action_channels = action_channels
        self.conv_channels = conv_channels
        self.num_actions = num_actions
        self.use_attention = use_attention
        
        # Card processing stream
        self.card_convnet = CardConvNet(
            input_channels=card_channels,
            conv_channels=conv_channels,
            num_resnet_blocks=num_resnet_blocks
        )
        
        # Action processing stream  
        self.action_convnet = ActionConvNet(
            input_channels=action_channels,
            conv_channels=conv_channels,
            num_resnet_blocks=num_resnet_blocks
        )
        
        # Get feature dimensions
        card_feature_dim = self.card_convnet.get_output_size()
        action_feature_dim = self.action_convnet.get_output_size()
        
        # Fusion network
        self.fusion_network = FusionNetwork(
            card_feature_dim=card_feature_dim,
            action_feature_dim=action_feature_dim,
            hidden_sizes=fc_hidden_sizes,
            num_actions=num_actions,
            dropout_rate=dropout_rate
        )
        
        # Optional attention mechanism
        if use_attention:
            from .components import AttentionModule
            self.card_attention = AttentionModule(card_feature_dim)
            self.action_attention = AttentionModule(action_feature_dim)
        
        # State encoder for preprocessing
        self.state_encoder = StateEncoder()
        
        # Initialize weights
        self._initialize_weights()
        
        # Calculate and verify parameter count
        self.total_params = self.count_parameters()
        if verbose:
            print(f"AlphaHoldem Network initialized with {self.total_params:,} parameters")
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier/He initialization."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, card_tensor: torch.Tensor, 
                action_tensor: torch.Tensor,
                action_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the network.
        
        Args:
            card_tensor: Card representation (batch_size, 7, 4, 13)
            action_tensor: Action representation (batch_size, 24, 4, 9)
            action_mask: Legal action mask (batch_size, 9) - optional
            
        Returns:
            Tuple of (policy_logits, value)
        """
        # Process card tensor through card ConvNet
        card_features = self.card_convnet(card_tensor)
        
        # Process action tensor through action ConvNet
        action_features = self.action_convnet(action_tensor)
        
        # Apply attention if enabled
        if self.use_attention:
            # Reshape for attention (add sequence dimension)
            card_features_seq = card_features.unsqueeze(1)  # (batch, 1, features)
            action_features_seq = action_features.unsqueeze(1)
            
            card_features = self.card_attention(card_features_seq).squeeze(1)
            action_features = self.action_attention(action_features_seq).squeeze(1)
        
        # Fuse features and generate outputs
        policy_logits, value = self.fusion_network(card_features, action_features)
        
        # Apply action mask if provided
        if action_mask is not None:
            # Mask invalid actions with large negative values
            masked_logits = policy_logits + (action_mask - 1) * 1e9
            return masked_logits, value
        
        return policy_logits, value
    
    def get_policy_and_value(self, card_tensor: torch.Tensor,
                            action_tensor: torch.Tensor,
                            action_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get policy probabilities and value estimate.
        
        Args:
            card_tensor: Card representation
            action_tensor: Action representation  
            action_mask: Legal action mask
            
        Returns:
            Tuple of (policy_probs, value)
        """
        policy_logits, value = self.forward(card_tensor, action_tensor, action_mask)
        policy_probs = F.softmax(policy_logits, dim=-1)
        return policy_probs, value
    
    def act(self, card_tensor: torch.Tensor, action_tensor: torch.Tensor,
            action_mask: Optional[torch.Tensor] = None, 
            deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Select action based on current policy.
        
        Args:
            card_tensor: Card representation
            action_tensor: Action representation
            action_mask: Legal action mask
            deterministic: If True, select best action; if False, sample
            
        Returns:
            Tuple of (action, log_prob, value)
        """
        with torch.no_grad():
            policy_logits, value = self.forward(card_tensor, action_tensor, action_mask)
            policy_probs = F.softmax(policy_logits, dim=-1)
            
            if deterministic:
                action = torch.argmax(policy_probs, dim=-1)
            else:
                action = torch.multinomial(policy_probs, 1).squeeze(-1)
            
            log_prob = F.log_softmax(policy_logits, dim=-1).gather(1, action.unsqueeze(-1)).squeeze(-1)
            
        return action, log_prob, value.squeeze(-1)
    
    def evaluate_actions(self, card_tensor: torch.Tensor, action_tensor: torch.Tensor,
                        actions: torch.Tensor, action_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate given actions under current policy.
        
        Args:
            card_tensor: Card representation
            action_tensor: Action representation
            actions: Actions to evaluate
            action_mask: Legal action mask
            
        Returns:
            Tuple of (log_probs, values, entropy)
        """
        policy_logits, values = self.forward(card_tensor, action_tensor, action_mask)
        
        log_probs = F.log_softmax(policy_logits, dim=-1)
        action_log_probs = log_probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        
        # Calculate entropy
        probs = F.softmax(policy_logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1)
        
        return action_log_probs, values.squeeze(-1), entropy
    
    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_parameter_breakdown(self) -> Dict[str, int]:
        """Get parameter count breakdown by component."""
        breakdown = {}
        
        breakdown['card_convnet'] = sum(p.numel() for p in self.card_convnet.parameters() if p.requires_grad)
        breakdown['action_convnet'] = sum(p.numel() for p in self.action_convnet.parameters() if p.requires_grad)
        breakdown['fusion_network'] = sum(p.numel() for p in self.fusion_network.parameters() if p.requires_grad)
        
        if self.use_attention:
            breakdown['attention'] = sum(p.numel() for p in self.card_attention.parameters() if p.requires_grad)
            breakdown['attention'] += sum(p.numel() for p in self.action_attention.parameters() if p.requires_grad)
        
        breakdown['total'] = sum(breakdown.values())
        
        return breakdown
    
    def save_checkpoint(self, filepath: str, optimizer_state: Optional[Dict] = None,
                       epoch: int = 0, loss: float = 0.0):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'model_config': {
                'card_channels': self.card_channels,
                'action_channels': self.action_channels,
                'conv_channels': self.conv_channels,
                'num_actions': self.num_actions,
                'use_attention': self.use_attention
            },
            'epoch': epoch,
            'loss': loss,
            'total_params': self.total_params
        }
        
        if optimizer_state is not None:
            checkpoint['optimizer_state_dict'] = optimizer_state
        
        torch.save(checkpoint, filepath)
    
    @classmethod
    def load_checkpoint(cls, filepath: str, device: str = 'cpu') -> Tuple['AlphaHoldemNet', Dict]:
        """Load model from checkpoint."""
        checkpoint = torch.load(filepath, map_location=device)
        
        # Create model with saved config
        model = cls(**checkpoint['model_config'])
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return model, checkpoint
    
    def get_inference_time(self, batch_size: int = 1, device: str = 'cuda') -> float:
        """Measure inference time for performance benchmarking."""
        if device == 'cuda' and torch.cuda.is_available():
            self.cuda()
        
        # Create dummy inputs
        card_tensor = torch.randn(batch_size, 7, 4, 13, device=device)
        action_tensor = torch.randn(batch_size, 24, 4, 9, device=device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(10):
                _ = self.forward(card_tensor, action_tensor)
        
        # Measure time
        if device == 'cuda':
            torch.cuda.synchronize()
        
        import time
        start_time = time.time()
        
        with torch.no_grad():
            for _ in range(100):
                _ = self.forward(card_tensor, action_tensor)
        
        if device == 'cuda':
            torch.cuda.synchronize()
        
        end_time = time.time()
        avg_time = (end_time - start_time) / 100
        
        return avg_time * 1000  # Return in milliseconds
