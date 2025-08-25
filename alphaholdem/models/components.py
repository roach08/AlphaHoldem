"""
Neural network components for AlphaHoldem architecture.

Implements the building blocks of the pseudo-Siamese network:
- Card ConvNet stream
- Action ConvNet stream  
- Fusion network
- ResNet blocks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List
import math


class ResNetBlock(nn.Module):
    """ResNet block for ConvNet streams."""
    
    def __init__(self, channels: int, kernel_size: int = 3, padding: int = 1):
        super(ResNetBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(channels, channels, kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm2d(channels)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        out += residual
        out = F.relu(out)
        
        return out


class CardConvNet(nn.Module):
    """
    ConvNet stream for processing card tensor (6×4×13).
    
    Processes card information without domain-specific abstractions.
    Uses ResNet blocks for better gradient flow.
    """
    
    def __init__(self, input_channels: int = 7, conv_channels: int = 64, 
                 num_resnet_blocks: int = 3, kernel_size: int = 3):
        super(CardConvNet, self).__init__()
        
        self.input_channels = input_channels
        self.conv_channels = conv_channels
        
        # Initial convolution
        self.initial_conv = nn.Conv2d(
            input_channels, conv_channels, 
            kernel_size=kernel_size, padding=kernel_size//2
        )
        self.initial_bn = nn.BatchNorm2d(conv_channels)
        
        # ResNet blocks
        self.resnet_blocks = nn.ModuleList([
            ResNetBlock(conv_channels, kernel_size, kernel_size//2)
            for _ in range(num_resnet_blocks)
        ])
        
        # Calculate output size after convolutions
        # Input: 6×4×13, after conv operations: conv_channels×4×13
        self.output_size = conv_channels * 4 * 13
        
        # Final processing
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.final_conv = nn.Conv2d(conv_channels, conv_channels, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through card ConvNet.
        
        Args:
            x: Card tensor of shape (batch_size, 7, 4, 13)
            
        Returns:
            Feature tensor of shape (batch_size, feature_dim)
        """
        # Initial convolution
        x = F.relu(self.initial_bn(self.initial_conv(x)))
        
        # ResNet blocks
        for block in self.resnet_blocks:
            x = block(x)
        
        # Global average pooling + final conv
        pooled = self.global_pool(x)  # (batch_size, conv_channels, 1, 1)
        pooled = self.final_conv(pooled)
        
        # Flatten for fusion
        flattened = x.view(x.size(0), -1)  # (batch_size, conv_channels * 4 * 13)
        pooled_flat = pooled.view(pooled.size(0), -1)  # (batch_size, conv_channels)
        
        # Combine spatial and global features
        combined = torch.cat([flattened, pooled_flat], dim=1)
        
        return combined
    
    def get_output_size(self) -> int:
        """Get the output feature dimension."""
        return self.output_size + self.conv_channels


class ActionConvNet(nn.Module):
    """
    ConvNet stream for processing action tensor (24×4×9).
    
    Processes betting history and action sequences.
    """
    
    def __init__(self, input_channels: int = 24, conv_channels: int = 64,
                 num_resnet_blocks: int = 3, kernel_size: int = 3):
        super(ActionConvNet, self).__init__()
        
        self.input_channels = input_channels
        self.conv_channels = conv_channels
        
        # Initial convolution
        self.initial_conv = nn.Conv2d(
            input_channels, conv_channels,
            kernel_size=kernel_size, padding=kernel_size//2
        )
        self.initial_bn = nn.BatchNorm2d(conv_channels)
        
        # ResNet blocks
        self.resnet_blocks = nn.ModuleList([
            ResNetBlock(conv_channels, kernel_size, kernel_size//2)
            for _ in range(num_resnet_blocks)
        ])
        
        # Calculate output size after convolutions
        # Input: 24×4×9, after conv operations: conv_channels×4×9
        self.output_size = conv_channels * 4 * 9
        
        # Temporal processing for action sequences
        self.temporal_conv = nn.Conv1d(conv_channels * 4, conv_channels, 3, padding=1)
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.final_conv = nn.Conv2d(conv_channels, conv_channels, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through action ConvNet.
        
        Args:
            x: Action tensor of shape (batch_size, 24, 4, 9)
            
        Returns:
            Feature tensor of shape (batch_size, feature_dim)
        """
        batch_size = x.size(0)
        
        # Initial convolution
        x = F.relu(self.initial_bn(self.initial_conv(x)))
        
        # ResNet blocks
        for block in self.resnet_blocks:
            x = block(x)
        
        # Global average pooling + final conv
        pooled = self.global_pool(x)  # (batch_size, conv_channels, 1, 1)
        pooled = self.final_conv(pooled)
        
        # Temporal processing along action sequence dimension
        # Reshape for 1D conv: (batch_size, channels*height, width)
        temporal_input = x.view(batch_size, self.conv_channels * 4, 9)
        temporal_features = F.relu(self.temporal_conv(temporal_input))
        temporal_pooled = F.adaptive_avg_pool1d(temporal_features, 1).squeeze(-1)
        
        # Flatten spatial features
        flattened = x.view(batch_size, -1)  # (batch_size, conv_channels * 4 * 9)
        pooled_flat = pooled.view(batch_size, -1)  # (batch_size, conv_channels)
        
        # Combine all features
        combined = torch.cat([flattened, pooled_flat, temporal_pooled], dim=1)
        
        return combined
    
    def get_output_size(self) -> int:
        """Get the output feature dimension."""
        return self.output_size + self.conv_channels + self.conv_channels


class FusionNetwork(nn.Module):
    """
    Fusion network that combines card and action features.
    
    Implements the fully connected layers that process combined features
    and produce policy and value outputs.
    """
    
    def __init__(self, card_feature_dim: int, action_feature_dim: int,
                 hidden_sizes: List[int] = [1024, 512], num_actions: int = 9,
                 dropout_rate: float = 0.1):
        super(FusionNetwork, self).__init__()
        
        self.card_feature_dim = card_feature_dim
        self.action_feature_dim = action_feature_dim
        self.total_input_dim = card_feature_dim + action_feature_dim
        
        # Build fully connected layers
        layers = []
        input_dim = self.total_input_dim
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(input_dim, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.LayerNorm(hidden_size)  # LayerNorm works with batch size 1
            ])
            input_dim = hidden_size
        
        self.fc_layers = nn.Sequential(*layers)
        
        # Output heads
        self.policy_head = nn.Linear(input_dim, num_actions)
        self.value_head = nn.Linear(input_dim, 1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, card_features: torch.Tensor, 
                action_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through fusion network.
        
        Args:
            card_features: Features from card ConvNet
            action_features: Features from action ConvNet
            
        Returns:
            Tuple of (policy_logits, value)
        """
        # Concatenate features
        combined_features = torch.cat([card_features, action_features], dim=1)
        
        # Process through FC layers
        hidden = self.fc_layers(combined_features)
        
        # Generate outputs
        policy_logits = self.policy_head(hidden)
        value = self.value_head(hidden)
        
        return policy_logits, value
    
    def get_total_parameters(self) -> int:
        """Get total number of parameters in fusion network."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class AttentionModule(nn.Module):
    """
    Optional attention module for enhanced feature processing.
    Can be used to focus on important cards or actions.
    """
    
    def __init__(self, feature_dim: int, num_heads: int = 8):
        super(AttentionModule, self).__init__()
        
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        
        assert feature_dim % num_heads == 0, "feature_dim must be divisible by num_heads"
        
        self.query = nn.Linear(feature_dim, feature_dim)
        self.key = nn.Linear(feature_dim, feature_dim)
        self.value = nn.Linear(feature_dim, feature_dim)
        
        self.output_proj = nn.Linear(feature_dim, feature_dim)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply multi-head attention.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, feature_dim)
            
        Returns:
            Attended features of same shape
        """
        batch_size, seq_len, _ = x.size()
        
        # Generate Q, K, V
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        attended = torch.matmul(attention_weights, V)
        
        # Concatenate heads and project
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.feature_dim
        )
        output = self.output_proj(attended)
        
        return output + x  # Residual connection
