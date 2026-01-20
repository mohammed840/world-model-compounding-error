"""
Structured logging utilities for experiment tracking.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union


class Logger:
    """
    A structured logger that writes metrics to JSON Lines format.
    
    Each log entry is a single JSON object on its own line, enabling
    efficient appending and streaming reads.
    
    Attributes:
        log_dir: Directory where log files are stored.
        metrics_file: Path to the metrics.jsonl file.
    """
    
    def __init__(self, log_dir: Union[str, Path], experiment_name: Optional[str] = None):
        """
        Initialize the logger.
        
        Args:
            log_dir: Directory to store log files.
            experiment_name: Optional name for the experiment (used in metadata).
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics_file = self.log_dir / "metrics.jsonl"
        self.experiment_name = experiment_name
        self._step = 0
        
        # Create subdirectories
        (self.log_dir / "checkpoints").mkdir(exist_ok=True)
        (self.log_dir / "plots").mkdir(exist_ok=True)
        (self.log_dir / "rollouts").mkdir(exist_ok=True)
    
    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """
        Log a dictionary of metrics.
        
        Args:
            metrics: Dictionary of metric names to values.
            step: Optional step number. If None, auto-increments.
        """
        if step is None:
            step = self._step
            self._step += 1
        else:
            self._step = step + 1
        
        entry = {
            "step": step,
            "timestamp": datetime.now().isoformat(),
            **metrics
        }
        
        with open(self.metrics_file, "a") as f:
            f.write(json.dumps(entry) + "\n")
    
    def log_config(self, config: Dict[str, Any]) -> None:
        """
        Save configuration to config.json.
        
        Args:
            config: Configuration dictionary to save.
        """
        save_config(config, self.log_dir / "config.json")
    
    def get_checkpoint_path(self, name: str) -> Path:
        """Get path for a checkpoint file."""
        return self.log_dir / "checkpoints" / name
    
    def get_plot_path(self, name: str) -> Path:
        """Get path for a plot file."""
        return self.log_dir / "plots" / name
    
    def get_rollout_path(self, name: str) -> Path:
        """Get path for a rollout file."""
        return self.log_dir / "rollouts" / name
    
    def read_metrics(self) -> list:
        """
        Read all logged metrics.
        
        Returns:
            List of metric dictionaries.
        """
        if not self.metrics_file.exists():
            return []
        
        metrics = []
        with open(self.metrics_file, "r") as f:
            for line in f:
                if line.strip():
                    metrics.append(json.loads(line))
        return metrics


def save_config(config: Dict[str, Any], path: Union[str, Path]) -> None:
    """
    Save configuration dictionary to JSON file.
    
    Args:
        config: Configuration dictionary.
        path: Path to save the config file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert non-serializable types
    def convert(obj):
        if isinstance(obj, Path):
            return str(obj)
        elif hasattr(obj, "__dict__"):
            return obj.__dict__
        return str(obj)
    
    with open(path, "w") as f:
        json.dump(config, f, indent=2, default=convert)


def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load configuration dictionary from JSON file.
    
    Args:
        path: Path to the config file.
    
    Returns:
        Configuration dictionary.
    """
    with open(path, "r") as f:
        return json.load(f)


def create_run_dir(base_dir: Union[str, Path], tag: str) -> Path:
    """
    Create a timestamped run directory.
    
    Args:
        base_dir: Base directory for runs.
        tag: Tag to append to the directory name.
    
    Returns:
        Path to the created run directory.
    """
    base_dir = Path(base_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_dir / f"{timestamp}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir
