"""
Replay buffer for storing and sampling environment transitions.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np


@dataclass
class Transition:
    """A single environment transition."""
    obs: np.ndarray
    action: np.ndarray
    reward: float
    next_obs: np.ndarray
    done: bool


class ReplayBuffer:
    """
    Experience replay buffer for storing environment transitions.
    
    Stores tuples of (s_t, a_t, r_t, s_{t+1}, done_t) as contiguous arrays
    for efficient sampling and serialization.
    
    Attributes:
        capacity: Maximum number of transitions to store.
        obs_dim: Dimension of observations.
        act_dim: Dimension of actions.
    """
    
    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        act_dim: int,
        seed: Optional[int] = None
    ):
        """
        Initialize the replay buffer.
        
        Args:
            capacity: Maximum number of transitions.
            obs_dim: Observation dimension.
            act_dim: Action dimension.
            seed: Optional random seed for sampling.
        """
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        
        # Pre-allocate arrays (float32 for efficiency)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.bool_)
        
        # Episode tracking for trajectory access
        self.episode_starts = []  # Indices where episodes start
        
        self._ptr = 0
        self._size = 0
        self._episode_start_ptr = 0
        
        self.rng = np.random.default_rng(seed)
    
    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        new_episode: bool = False
    ) -> None:
        """
        Add a transition to the buffer.
        
        Args:
            obs: Current observation.
            action: Action taken.
            reward: Reward received.
            next_obs: Next observation.
            done: Whether episode terminated.
            new_episode: Whether this is the start of a new episode.
        """
        if new_episode or self._size == 0:
            self.episode_starts.append(self._ptr)
            self._episode_start_ptr = self._ptr
        
        self.obs[self._ptr] = obs.astype(np.float32)
        self.actions[self._ptr] = action.astype(np.float32)
        self.rewards[self._ptr] = reward
        self.next_obs[self._ptr] = next_obs.astype(np.float32)
        self.dones[self._ptr] = done
        
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        """
        Sample a random batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample.
        
        Returns:
            Dictionary with keys: obs, actions, rewards, next_obs, dones.
        """
        indices = self.rng.integers(0, self._size, size=batch_size)
        return {
            "obs": self.obs[indices],
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "next_obs": self.next_obs[indices],
            "dones": self.dones[indices],
        }
    
    def sample_trajectory_segment(
        self,
        length: int,
        start_idx: Optional[int] = None
    ) -> Dict[str, np.ndarray]:
        """
        Sample a contiguous trajectory segment.
        
        Args:
            length: Length of the trajectory segment.
            start_idx: Optional start index. If None, samples randomly.
        
        Returns:
            Dictionary with trajectory arrays.
        """
        if start_idx is None:
            # Sample a valid start index (ensuring we have 'length' consecutive steps)
            max_start = self._size - length
            if max_start <= 0:
                raise ValueError(f"Buffer too small for trajectory of length {length}")
            start_idx = self.rng.integers(0, max_start)
        
        end_idx = start_idx + length
        return {
            "obs": self.obs[start_idx:end_idx],
            "actions": self.actions[start_idx:end_idx],
            "rewards": self.rewards[start_idx:end_idx],
            "next_obs": self.next_obs[start_idx:end_idx],
            "dones": self.dones[start_idx:end_idx],
        }
    
    def get_all_data(self) -> Dict[str, np.ndarray]:
        """
        Get all data in the buffer.
        
        Returns:
            Dictionary with all stored transitions.
        """
        return {
            "obs": self.obs[:self._size],
            "actions": self.actions[:self._size],
            "rewards": self.rewards[:self._size],
            "next_obs": self.next_obs[:self._size],
            "dones": self.dones[:self._size],
        }
    
    def compute_delta_obs(self) -> np.ndarray:
        """
        Compute delta observations (s_{t+1} - s_t) for all transitions.
        
        Returns:
            Array of delta observations.
        """
        return self.next_obs[:self._size] - self.obs[:self._size]
    
    def save(
        self,
        path: Union[str, Path],
        metadata: Optional[Dict] = None
    ) -> None:
        """
        Save buffer to compressed NPZ file with metadata.
        
        Args:
            path: Path to save the file.
            metadata: Optional metadata dictionary.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save arrays
        np.savez_compressed(
            path,
            obs=self.obs[:self._size],
            actions=self.actions[:self._size],
            rewards=self.rewards[:self._size],
            next_obs=self.next_obs[:self._size],
            dones=self.dones[:self._size],
            episode_starts=np.array(self.episode_starts),
        )
        
        # Save metadata separately
        if metadata is not None:
            meta_path = path.with_suffix('.json')
            with open(meta_path, 'w') as f:
                json.dump(metadata, f, indent=2)
        
        print(f"Saved buffer with {self._size} transitions to {path}")
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "ReplayBuffer":
        """
        Load buffer from NPZ file.
        
        Args:
            path: Path to the saved buffer.
        
        Returns:
            Loaded ReplayBuffer instance.
        """
        path = Path(path)
        data = np.load(path)
        
        obs = data['obs']
        size, obs_dim = obs.shape
        act_dim = data['actions'].shape[1]
        
        buffer = cls(capacity=size, obs_dim=obs_dim, act_dim=act_dim)
        buffer.obs[:size] = obs
        buffer.actions[:size] = data['actions']
        buffer.rewards[:size] = data['rewards']
        buffer.next_obs[:size] = data['next_obs']
        buffer.dones[:size] = data['dones']
        buffer.episode_starts = data['episode_starts'].tolist()
        buffer._size = size
        buffer._ptr = size % buffer.capacity
        
        print(f"Loaded buffer with {size} transitions from {path}")
        return buffer
    
    def __len__(self) -> int:
        return self._size
    
    def __repr__(self) -> str:
        return (
            f"ReplayBuffer(capacity={self.capacity}, size={self._size}, "
            f"obs_dim={self.obs_dim}, act_dim={self.act_dim})"
        )


def train_val_split(
    buffer: ReplayBuffer,
    val_ratio: float = 0.1,
    seed: Optional[int] = None
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Split buffer data into training and validation sets.
    
    Args:
        buffer: ReplayBuffer instance.
        val_ratio: Fraction of data for validation.
        seed: Random seed for reproducibility.
    
    Returns:
        Tuple of (train_data, val_data) dictionaries.
    """
    rng = np.random.default_rng(seed)
    data = buffer.get_all_data()
    
    n = len(buffer)
    indices = rng.permutation(n)
    val_size = int(n * val_ratio)
    
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]
    
    train_data = {k: v[train_indices] for k, v in data.items()}
    val_data = {k: v[val_indices] for k, v in data.items()}
    
    return train_data, val_data
