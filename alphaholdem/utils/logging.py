"""
Logging utilities for AlphaHoldem training.

Provides structured logging with support for distributed training,
tensorboard integration, and performance monitoring.
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any
import time
import json
from datetime import datetime

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None


def setup_logger(name: str, log_dir: str, level: int = logging.INFO,
                rank: int = 0, console_output: bool = True) -> logging.Logger:
    """
    Setup structured logger for training.
    
    Args:
        name: Logger name
        log_dir: Directory to save log files
        level: Logging level
        rank: Process rank (for distributed training)
        console_output: Whether to output to console
        
    Returns:
        Configured logger
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create log directory
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    # File handler
    log_file = log_path / f"{name}_rank_{rank}.log"
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    
    # Console handler (only for rank 0 to avoid spam)
    if console_output and rank == 0:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        logger.addHandler(console_handler)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(formatter)
    if console_output and rank == 0:
        console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    
    return logger


class TrainingLogger:
    """
    Comprehensive training logger with multiple backends.
    
    Supports file logging, tensorboard, and wandb integration.
    """
    
    def __init__(self, 
                 name: str,
                 log_dir: str,
                 use_tensorboard: bool = True,
                 use_wandb: bool = False,
                 wandb_project: Optional[str] = None,
                 rank: int = 0):
        
        self.name = name
        self.log_dir = Path(log_dir)
        self.rank = rank
        
        # Setup basic logger
        self.logger = setup_logger(name, str(self.log_dir), rank=rank)
        
        # Tensorboard writer
        self.tensorboard_writer = None
        if use_tensorboard and TENSORBOARD_AVAILABLE and rank == 0:
            tb_dir = self.log_dir / "tensorboard"
            tb_dir.mkdir(parents=True, exist_ok=True)
            self.tensorboard_writer = SummaryWriter(str(tb_dir))
            self.logger.info(f"Tensorboard logging enabled: {tb_dir}")
        
        # Wandb integration
        self.use_wandb = use_wandb and WANDB_AVAILABLE and rank == 0
        if self.use_wandb:
            wandb.init(
                project=wandb_project or "alphaholdem",
                name=f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                dir=str(self.log_dir)
            )
            self.logger.info("Wandb logging enabled")
        
        # Metrics storage
        self.metrics_history = []
        self.step_count = 0
        
    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """
        Log metrics to all configured backends.
        
        Args:
            metrics: Dictionary of metrics to log
            step: Training step (uses internal counter if None)
        """
        if step is None:
            step = self.step_count
            self.step_count += 1
        
        # Add timestamp
        metrics_with_time = {
            'timestamp': time.time(),
            'step': step,
            **metrics
        }
        
        # Store in history
        self.metrics_history.append(metrics_with_time)
        
        # Log to file
        self.logger.info(f"Step {step}: {json.dumps(metrics, indent=2)}")
        
        # Log to tensorboard
        if self.tensorboard_writer is not None:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.tensorboard_writer.add_scalar(key, value, step)
        
        # Log to wandb
        if self.use_wandb:
            wandb.log(metrics, step=step)
    
    def log_histogram(self, name: str, values, step: Optional[int] = None):
        """Log histogram data."""
        if step is None:
            step = self.step_count
        
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.add_histogram(name, values, step)
        
        if self.use_wandb:
            wandb.log({name: wandb.Histogram(values)}, step=step)
    
    def log_image(self, name: str, image, step: Optional[int] = None):
        """Log image data."""
        if step is None:
            step = self.step_count
        
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.add_image(name, image, step)
        
        if self.use_wandb:
            wandb.log({name: wandb.Image(image)}, step=step)
    
    def log_text(self, name: str, text: str, step: Optional[int] = None):
        """Log text data."""
        if step is None:
            step = self.step_count
        
        self.logger.info(f"{name}: {text}")
        
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.add_text(name, text, step)
        
        if self.use_wandb:
            wandb.log({name: text}, step=step)
    
    def log_hyperparameters(self, hparams: Dict[str, Any]):
        """Log hyperparameters."""
        self.logger.info(f"Hyperparameters: {json.dumps(hparams, indent=2)}")
        
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.add_hparams(hparams, {})
        
        if self.use_wandb:
            wandb.config.update(hparams)
    
    def save_metrics_history(self, filename: str = "metrics_history.json"):
        """Save metrics history to file."""
        filepath = self.log_dir / filename
        with open(filepath, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)
        
        self.logger.info(f"Saved metrics history: {filepath}")
    
    def close(self):
        """Close all logging backends."""
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.close()
        
        if self.use_wandb:
            wandb.finish()
        
        # Save final metrics
        self.save_metrics_history()


class PerformanceMonitor:
    """Monitor training performance and resource usage."""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.start_times = {}
        self.durations = {}
        
    def start_timer(self, name: str):
        """Start timing an operation."""
        self.start_times[name] = time.time()
    
    def end_timer(self, name: str) -> float:
        """End timing and return duration."""
        if name not in self.start_times:
            self.logger.warning(f"Timer {name} was not started")
            return 0.0
        
        duration = time.time() - self.start_times[name]
        self.durations[name] = duration
        del self.start_times[name]
        
        return duration
    
    def log_performance(self, step: int):
        """Log performance statistics."""
        if not self.durations:
            return
        
        perf_stats = {
            f"perf/{name}": duration 
            for name, duration in self.durations.items()
        }
        
        self.logger.info(f"Performance stats at step {step}: {perf_stats}")
        
        # Clear durations after logging
        self.durations.clear()
    
    def context_timer(self, name: str):
        """Context manager for timing operations."""
        return TimerContext(self, name)


class TimerContext:
    """Context manager for timing operations."""
    
    def __init__(self, monitor: PerformanceMonitor, name: str):
        self.monitor = monitor
        self.name = name
    
    def __enter__(self):
        self.monitor.start_timer(self.name)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = self.monitor.end_timer(self.name)
        return False  # Don't suppress exceptions


class MetricsAggregator:
    """Aggregate metrics across multiple processes/iterations."""
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.metrics_buffer = {}
        
    def add_metrics(self, metrics: Dict[str, float]):
        """Add metrics to the aggregator."""
        for key, value in metrics.items():
            if key not in self.metrics_buffer:
                self.metrics_buffer[key] = []
            
            self.metrics_buffer[key].append(value)
            
            # Keep only recent values
            if len(self.metrics_buffer[key]) > self.window_size:
                self.metrics_buffer[key] = self.metrics_buffer[key][-self.window_size:]
    
    def get_aggregated_metrics(self) -> Dict[str, Dict[str, float]]:
        """Get aggregated statistics for all metrics."""
        aggregated = {}
        
        for key, values in self.metrics_buffer.items():
            if not values:
                continue
                
            import numpy as np
            aggregated[key] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'count': len(values)
            }
        
        return aggregated
    
    def reset(self):
        """Reset all metrics buffers."""
        self.metrics_buffer.clear()
