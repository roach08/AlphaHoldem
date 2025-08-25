"""
Memory management utilities for AlphaHoldem training.

Provides efficient memory usage monitoring and optimization
for large-scale training with limited GPU memory.
"""

import torch
import psutil
import gc
import numpy as np
from typing import Dict, List, Optional, Any, Callable
import logging
from contextlib import contextmanager
import threading
import time


class MemoryManager:
    """
    Memory management system for efficient training.
    
    Monitors memory usage, implements memory optimization strategies,
    and provides utilities for handling large datasets.
    """
    
    def __init__(self, device: str = 'cuda', max_memory_fraction: float = 0.9):
        self.device = device
        self.max_memory_fraction = max_memory_fraction
        self.logger = logging.getLogger('MemoryManager')
        
        # Memory tracking
        self.peak_memory = 0
        self.memory_history = []
        
        # Optimization settings
        self.gradient_checkpointing = False
        self.mixed_precision = False
        
        # Initialize memory settings
        self._setup_memory_settings()
    
    def _setup_memory_settings(self):
        """Setup initial memory configuration."""
        if self.device.startswith('cuda') and torch.cuda.is_available():
            # Set memory fraction
            device_id = int(self.device.split(':')[1]) if ':' in self.device else 0
            
            # Clear cache
            torch.cuda.empty_cache()
            
            # Get total memory
            total_memory = torch.cuda.get_device_properties(device_id).total_memory
            self.logger.info(f"GPU {device_id} total memory: {total_memory / 1024**3:.2f} GB")
            
            # Set memory fraction if available
            if hasattr(torch.cuda, 'set_per_process_memory_fraction'):
                torch.cuda.set_per_process_memory_fraction(
                    self.max_memory_fraction, device_id
                )
                self.logger.info(f"Set memory fraction to {self.max_memory_fraction}")
    
    def get_memory_stats(self) -> Dict[str, float]:
        """Get current memory usage statistics."""
        stats = {}
        
        if self.device.startswith('cuda') and torch.cuda.is_available():
            device_id = int(self.device.split(':')[1]) if ':' in self.device else 0
            
            # GPU memory
            allocated = torch.cuda.memory_allocated(device_id)
            reserved = torch.cuda.memory_reserved(device_id)
            max_allocated = torch.cuda.max_memory_allocated(device_id)
            total_memory = torch.cuda.get_device_properties(device_id).total_memory
            
            stats.update({
                'gpu_allocated_gb': allocated / 1024**3,
                'gpu_reserved_gb': reserved / 1024**3,
                'gpu_max_allocated_gb': max_allocated / 1024**3,
                'gpu_total_gb': total_memory / 1024**3,
                'gpu_utilization': allocated / total_memory,
                'gpu_reserved_utilization': reserved / total_memory
            })
            
            # Update peak memory
            self.peak_memory = max(self.peak_memory, allocated)
        
        # System memory
        process = psutil.Process()
        memory_info = process.memory_info()
        virtual_memory = psutil.virtual_memory()
        
        stats.update({
            'system_rss_gb': memory_info.rss / 1024**3,
            'system_vms_gb': memory_info.vms / 1024**3,
            'system_available_gb': virtual_memory.available / 1024**3,
            'system_total_gb': virtual_memory.total / 1024**3,
            'system_utilization': virtual_memory.percent / 100.0
        })
        
        # Store in history
        stats['timestamp'] = time.time()
        self.memory_history.append(stats)
        
        # Keep only recent history
        if len(self.memory_history) > 1000:
            self.memory_history = self.memory_history[-1000:]
        
        return stats
    
    def optimize_memory(self, aggressive: bool = False):
        """
        Optimize memory usage.
        
        Args:
            aggressive: Whether to use aggressive optimization
        """
        self.logger.info("Optimizing memory usage...")
        
        # Clear Python garbage
        gc.collect()
        
        if self.device.startswith('cuda') and torch.cuda.is_available():
            # Clear CUDA cache
            torch.cuda.empty_cache()
            
            if aggressive:
                # Force garbage collection multiple times
                for _ in range(3):
                    gc.collect()
                    torch.cuda.empty_cache()
                    time.sleep(0.1)
        
        # Log memory stats after optimization
        stats = self.get_memory_stats()
        if self.device.startswith('cuda'):
            self.logger.info(f"Memory after optimization: "
                           f"{stats['gpu_allocated_gb']:.2f}GB allocated, "
                           f"{stats['gpu_reserved_gb']:.2f}GB reserved")
    
    def enable_gradient_checkpointing(self, model: torch.nn.Module):
        """Enable gradient checkpointing for memory efficiency."""
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
            self.gradient_checkpointing = True
            self.logger.info("Gradient checkpointing enabled")
        else:
            self.logger.warning("Model does not support gradient checkpointing")
    
    def enable_mixed_precision(self) -> torch.cuda.amp.GradScaler:
        """
        Enable mixed precision training.
        
        Returns:
            GradScaler for mixed precision training
        """
        if self.device.startswith('cuda') and torch.cuda.is_available():
            scaler = torch.cuda.amp.GradScaler()
            self.mixed_precision = True
            self.logger.info("Mixed precision training enabled")
            return scaler
        else:
            self.logger.warning("Mixed precision not available on CPU")
            return None
    
    @contextmanager
    def memory_efficient_forward(self, model: torch.nn.Module):
        """Context manager for memory-efficient forward pass."""
        original_training = model.training
        
        try:
            # Use eval mode for inference to save memory
            if not original_training:
                model.eval()
            
            with torch.no_grad():
                yield model
        finally:
            # Restore original training mode
            model.train(original_training)
    
    def chunk_batch(self, batch: Dict[str, torch.Tensor], 
                   chunk_size: int) -> List[Dict[str, torch.Tensor]]:
        """
        Split batch into smaller chunks for memory efficiency.
        
        Args:
            batch: Input batch dictionary
            chunk_size: Size of each chunk
            
        Returns:
            List of batch chunks
        """
        batch_size = next(iter(batch.values())).size(0)
        chunks = []
        
        for i in range(0, batch_size, chunk_size):
            chunk = {}
            for key, tensor in batch.items():
                chunk[key] = tensor[i:i + chunk_size]
            chunks.append(chunk)
        
        return chunks
    
    def process_batch_in_chunks(self, batch: Dict[str, torch.Tensor],
                               process_fn: Callable, chunk_size: int,
                               accumulate_gradients: bool = True) -> Any:
        """
        Process batch in chunks to save memory.
        
        Args:
            batch: Input batch
            process_fn: Function to process each chunk
            chunk_size: Size of each chunk
            accumulate_gradients: Whether to accumulate gradients
            
        Returns:
            Combined results from all chunks
        """
        chunks = self.chunk_batch(batch, chunk_size)
        results = []
        
        for i, chunk in enumerate(chunks):
            # Process chunk
            if accumulate_gradients and i < len(chunks) - 1:
                # Don't sync gradients until the last chunk
                with torch.no_grad():
                    result = process_fn(chunk)
            else:
                result = process_fn(chunk)
            
            results.append(result)
            
            # Clear intermediate results to save memory
            if i < len(chunks) - 1:
                del result
                self.optimize_memory()
        
        return results
    
    def monitor_memory_usage(self, interval: float = 1.0) -> threading.Thread:
        """
        Start background memory monitoring.
        
        Args:
            interval: Monitoring interval in seconds
            
        Returns:
            Monitoring thread
        """
        def monitor():
            while True:
                stats = self.get_memory_stats()
                
                # Check for memory issues
                if self.device.startswith('cuda'):
                    if stats['gpu_utilization'] > 0.95:
                        self.logger.warning(f"High GPU memory usage: "
                                          f"{stats['gpu_utilization']:.1%}")
                
                if stats['system_utilization'] > 0.9:
                    self.logger.warning(f"High system memory usage: "
                                      f"{stats['system_utilization']:.1%}")
                
                time.sleep(interval)
        
        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        return thread
    
    def get_memory_recommendations(self) -> List[str]:
        """Get memory optimization recommendations."""
        recommendations = []
        stats = self.get_memory_stats()
        
        if self.device.startswith('cuda'):
            gpu_util = stats.get('gpu_utilization', 0)
            
            if gpu_util > 0.9:
                recommendations.append("Consider reducing batch size")
                recommendations.append("Enable gradient checkpointing")
                recommendations.append("Use mixed precision training")
            
            if not self.gradient_checkpointing:
                recommendations.append("Enable gradient checkpointing for memory savings")
            
            if not self.mixed_precision:
                recommendations.append("Enable mixed precision training")
        
        system_util = stats.get('system_utilization', 0)
        if system_util > 0.8:
            recommendations.append("Consider reducing number of worker processes")
            recommendations.append("Reduce experience buffer size")
        
        return recommendations
    
    def create_memory_efficient_dataloader(self, dataset, batch_size: int,
                                         **kwargs) -> torch.utils.data.DataLoader:
        """Create memory-efficient dataloader."""
        # Optimize dataloader settings for memory efficiency
        optimized_kwargs = {
            'batch_size': batch_size,
            'pin_memory': self.device.startswith('cuda'),
            'num_workers': min(4, psutil.cpu_count()),  # Limit workers
            'persistent_workers': True,
            'prefetch_factor': 2,
            **kwargs
        }
        
        return torch.utils.data.DataLoader(dataset, **optimized_kwargs)
    
    def save_memory_profile(self, filepath: str):
        """Save memory usage profile to file."""
        profile_data = {
            'device': self.device,
            'peak_memory_gb': self.peak_memory / 1024**3 if self.peak_memory else 0,
            'memory_history': self.memory_history[-100:],  # Last 100 entries
            'settings': {
                'max_memory_fraction': self.max_memory_fraction,
                'gradient_checkpointing': self.gradient_checkpointing,
                'mixed_precision': self.mixed_precision
            },
            'recommendations': self.get_memory_recommendations()
        }
        
        import json
        with open(filepath, 'w') as f:
            json.dump(profile_data, f, indent=2, default=str)
        
        self.logger.info(f"Memory profile saved to {filepath}")


@contextmanager
def memory_efficient_context(memory_manager: MemoryManager):
    """Context manager for memory-efficient operations."""
    try:
        # Optimize memory before operation
        memory_manager.optimize_memory()
        yield
    finally:
        # Clean up after operation
        memory_manager.optimize_memory(aggressive=True)
