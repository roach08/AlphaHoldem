"""
Simplified Training Infrastructure for AlphaHoldem.

Provides single-GPU training support without MPI dependencies.
"""

import torch
import os
from typing import Dict, List, Optional, Any, Callable
import logging
import time
import numpy as np


def setup_device(device: str = 'cuda') -> str:
    """
    Setup training device.

    Args:
        device: Device to use ('cuda' or 'cpu')

    Returns:
        Actual device string
    """
    if device == 'cuda' and torch.cuda.is_available():
        return 'cuda'
    else:
        return 'cpu'


def setup_distributed(rank: int = 0, world_size: int = 1, backend: str = 'nccl'):
    """
    Dummy setup_distributed function for compatibility.

    Since we're not using distributed training, this is a no-op.
    """
    pass


class DistributedTrainer:
    """
    Distributed training coordinator for AlphaHoldem.
    
    Manages multi-GPU training with DDP and coordinates
    parallel self-play across multiple processes.
    """
    
    def __init__(self, model: torch.nn.Module, config: Dict[str, Any],
                 rank: int = 0, world_size: int = 1):
        self.model = model
        self.config = config
        self.rank = rank
        self.world_size = world_size
        self.device = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'
        
        # Move model to device and wrap with DDP
        self.model = self.model.to(self.device)
        if world_size > 1:
            self.model = DDP(self.model, device_ids=[rank])
        
        # No MPI - single process training
        self.mpi_comm = None
        self.mpi_rank = 0
        self.mpi_size = 1
        
        # Setup logging
        self.logger = logging.getLogger(f'DistributedTrainer_rank_{rank}')
        
        # Performance monitoring
        self.timing_stats = {}
        self.memory_stats = {}
        
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Perform single distributed training step.
        
        Args:
            batch: Training batch
            
        Returns:
            Training statistics
        """
        start_time = time.time()
        
        # Move batch to device
        batch = {k: v.to(self.device) if torch.is_tensor(v) else v 
                for k, v in batch.items()}
        
        # Forward pass
        policy_logits, values = self.model(
            batch['card_tensors'],
            batch['action_tensors'], 
            batch.get('action_masks')
        )
        
        # Compute loss (this would use your PPO loss)
        loss = self._compute_loss(policy_logits, values, batch)
        
        # Backward pass
        loss.backward()
        
        # Gradient synchronization happens automatically with DDP
        
        # Gradient clipping
        if self.world_size > 1:
            # For DDP, clip gradients on the module
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.module.parameters(), 
                self.config['training'].get('max_grad_norm', 0.5)
            )
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config['training'].get('max_grad_norm', 0.5)
            )
        
        # Update timing
        self.timing_stats['train_step'] = time.time() - start_time
        
        return {
            'loss': loss.item(),
            'grad_norm': grad_norm.item(),
            'step_time': self.timing_stats['train_step']
        }
    
    def _compute_loss(self, policy_logits: torch.Tensor, values: torch.Tensor,
                     batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute training loss (placeholder - use actual PPO loss)."""
        # This is a simplified loss - replace with actual TrinaClipPPO
        policy_loss = torch.nn.functional.cross_entropy(
            policy_logits, batch['actions']
        )
        value_loss = torch.nn.functional.mse_loss(
            values.squeeze(), batch['returns']
        )
        return policy_loss + value_loss
    
    def coordinate_self_play(self, num_games_per_process: int) -> List[Dict[str, Any]]:
        """
        Generate self-play games (single process, no MPI).

        Args:
            num_games_per_process: Number of games to generate

        Returns:
            Generated game data
        """
        start_time = time.time()

        # Generate games locally (no MPI coordination needed)
        local_games = self._generate_local_games(num_games_per_process)

        self.timing_stats['self_play_coordination'] = time.time() - start_time

        return local_games
    
    def _generate_local_games(self, num_games: int) -> List[Dict[str, Any]]:
        """Generate games locally (placeholder implementation)."""
        # This would use your SelfPlayWorker
        games = []
        for i in range(num_games):
            # Placeholder game data
            game = {
                'game_id': f'rank_{self.mpi_rank}_game_{i}',
                'result': np.random.choice([0, 1]),
                'steps': np.random.randint(10, 100),
                'experiences': []  # Would contain actual experience data
            }
            games.append(game)
        
        return games
    
    def all_reduce_metrics(self, metrics: Dict[str, float]) -> Dict[str, float]:
        """
        All-reduce metrics across all processes.
        
        Args:
            metrics: Local metrics dictionary
            
        Returns:
            Averaged metrics across all processes
        """
        if self.world_size == 1:
            return metrics
        
        # Convert to tensors
        metric_tensors = {}
        for key, value in metrics.items():
            tensor = torch.tensor(value, device=self.device)
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            metric_tensors[key] = (tensor / self.world_size).item()
        
        return metric_tensors
    
    def broadcast_model_state(self, src_rank: int = 0):
        """
        Broadcast model state from source rank to all other ranks.
        
        Args:
            src_rank: Source rank to broadcast from
        """
        if self.world_size == 1:
            return
        
        # Get model parameters
        if self.world_size > 1:
            model_params = self.model.module.state_dict()
        else:
            model_params = self.model.state_dict()
        
        # Broadcast each parameter
        for param_tensor in model_params.values():
            dist.broadcast(param_tensor, src=src_rank)
    
    def save_distributed_checkpoint(self, filepath: str, optimizer_state: Optional[Dict] = None,
                                  additional_data: Optional[Dict] = None):
        """
        Save checkpoint from rank 0 only.
        
        Args:
            filepath: Path to save checkpoint
            optimizer_state: Optimizer state dictionary
            additional_data: Additional data to save
        """
        if self.rank != 0:
            return
        
        checkpoint = {
            'model_state_dict': self.model.module.state_dict() if self.world_size > 1 else self.model.state_dict(),
            'rank': self.rank,
            'world_size': self.world_size,
            'timing_stats': self.timing_stats,
            'memory_stats': self.memory_stats
        }
        
        if optimizer_state is not None:
            checkpoint['optimizer_state_dict'] = optimizer_state
        
        if additional_data is not None:
            checkpoint.update(additional_data)
        
        torch.save(checkpoint, filepath)
        self.logger.info(f"Saved distributed checkpoint: {filepath}")
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage statistics."""
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated(self.device) / 1024**3  # GB
            memory_reserved = torch.cuda.memory_reserved(self.device) / 1024**3   # GB
            max_memory = torch.cuda.max_memory_allocated(self.device) / 1024**3   # GB
            
            self.memory_stats = {
                'allocated_gb': memory_allocated,
                'reserved_gb': memory_reserved,
                'max_allocated_gb': max_memory,
                'device': self.device
            }
        else:
            import psutil
            process = psutil.Process()
            memory_info = process.memory_info()
            
            self.memory_stats = {
                'rss_gb': memory_info.rss / 1024**3,
                'vms_gb': memory_info.vms / 1024**3,
                'device': 'cpu'
            }
        
        return self.memory_stats
    
    def optimize_memory_usage(self):
        """Optimize memory usage for training."""
        if torch.cuda.is_available():
            # Clear cache
            torch.cuda.empty_cache()
            
            # Set memory fraction if needed
            if hasattr(torch.cuda, 'set_per_process_memory_fraction'):
                # Reserve some memory for other processes
                memory_fraction = 0.9  # Use 90% of available memory
                torch.cuda.set_per_process_memory_fraction(memory_fraction, self.device)
        
        # Enable gradient checkpointing for memory efficiency
        if hasattr(self.model, 'gradient_checkpointing_enable'):
            self.model.gradient_checkpointing_enable()
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get comprehensive performance statistics."""
        stats = {
            'rank': self.rank,
            'world_size': self.world_size,
            'device': self.device,
            'timing_stats': self.timing_stats,
            'memory_stats': self.get_memory_usage()
        }
        
        if MPI_AVAILABLE:
            stats.update({
                'mpi_rank': self.mpi_rank,
                'mpi_size': self.mpi_size
            })
        
        return stats


def run_distributed_training(rank: int, world_size: int, train_fn: Callable,
                            config: Dict[str, Any], *args, **kwargs):
    """
    Run distributed training function.
    
    Args:
        rank: Process rank
        world_size: Total number of processes  
        train_fn: Training function to run
        config: Configuration dictionary
        *args, **kwargs: Additional arguments for train_fn
    """
    try:
        # Setup distributed environment
        setup_distributed(rank, world_size, config['hardware']['distributed_backend'])
        
        # Run training function
        train_fn(rank, world_size, config, *args, **kwargs)
        
    except Exception as e:
        logging.error(f"Error in distributed training rank {rank}: {e}")
        raise
    finally:
        # Cleanup
        cleanup_distributed()


def launch_distributed_training(train_fn: Callable, config: Dict[str, Any],
                               *args, **kwargs):
    """
    Launch distributed training across multiple GPUs.
    
    Args:
        train_fn: Training function to run
        config: Configuration dictionary
        *args, **kwargs: Additional arguments for train_fn
    """
    world_size = config['hardware']['num_gpus']
    
    if world_size == 1:
        # Single GPU training
        train_fn(0, 1, config, *args, **kwargs)
    else:
        # Multi-GPU training
        mp.spawn(
            run_distributed_training,
            args=(world_size, train_fn, config, *args),
            nprocs=world_size,
            join=True
        )
