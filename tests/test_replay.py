"""
Unit tests for replay buffer save/load functionality.
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from wmhopper.data.replay import ReplayBuffer, train_val_split


class TestReplayBuffer:
    """Tests for ReplayBuffer class."""
    
    @pytest.fixture
    def buffer(self):
        """Create a test buffer."""
        return ReplayBuffer(capacity=1000, obs_dim=11, act_dim=3, seed=42)
    
    @pytest.fixture
    def populated_buffer(self, buffer):
        """Create a buffer with sample data."""
        np.random.seed(42)
        for i in range(100):
            obs = np.random.randn(11).astype(np.float32)
            action = np.random.randn(3).astype(np.float32)
            reward = np.random.randn()
            next_obs = np.random.randn(11).astype(np.float32)
            done = i % 20 == 19  # Episode ends every 20 steps
            new_episode = i % 20 == 0
            buffer.add(obs, action, reward, next_obs, done, new_episode=new_episode)
        return buffer
    
    def test_buffer_add(self, buffer):
        """Test adding transitions to buffer."""
        obs = np.zeros(11, dtype=np.float32)
        action = np.zeros(3, dtype=np.float32)
        next_obs = np.ones(11, dtype=np.float32)
        
        buffer.add(obs, action, 1.0, next_obs, False, new_episode=True)
        
        assert len(buffer) == 1
        assert buffer._ptr == 1
    
    def test_buffer_sample(self, populated_buffer):
        """Test sampling from buffer."""
        batch = populated_buffer.sample(32)
        
        assert "obs" in batch
        assert "actions" in batch
        assert "rewards" in batch
        assert "next_obs" in batch
        assert "dones" in batch
        
        assert batch["obs"].shape == (32, 11)
        assert batch["actions"].shape == (32, 3)
        assert batch["rewards"].shape == (32,)
    
    def test_buffer_save_load(self, populated_buffer):
        """Test saving and loading buffer."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "buffer.npz"
            
            # Save
            metadata = {"test": "value", "num": 42}
            populated_buffer.save(save_path, metadata=metadata)
            
            assert save_path.exists()
            assert save_path.with_suffix(".json").exists()
            
            # Load
            loaded = ReplayBuffer.load(save_path)
            
            assert len(loaded) == len(populated_buffer)
            assert loaded.obs_dim == populated_buffer.obs_dim
            assert loaded.act_dim == populated_buffer.act_dim
            
            # Check data integrity
            np.testing.assert_array_almost_equal(
                loaded.obs[:len(loaded)],
                populated_buffer.obs[:len(populated_buffer)]
            )
    
    def test_buffer_capacity_wrap(self):
        """Test that buffer wraps around at capacity."""
        buffer = ReplayBuffer(capacity=10, obs_dim=4, act_dim=2)
        
        for i in range(15):
            obs = np.full(4, i, dtype=np.float32)
            action = np.zeros(2, dtype=np.float32)
            buffer.add(obs, action, 0.0, obs, False)
        
        assert len(buffer) == 10
        # Oldest data should have been overwritten
        assert buffer.obs[0, 0] == 10.0  # Not 0, because we wrapped
    
    def test_compute_delta_obs(self, populated_buffer):
        """Test computing delta observations."""
        delta = populated_buffer.compute_delta_obs()
        
        expected = populated_buffer.next_obs[:len(populated_buffer)] - \
                   populated_buffer.obs[:len(populated_buffer)]
        
        np.testing.assert_array_almost_equal(delta, expected)
    
    def test_sample_trajectory_segment(self, populated_buffer):
        """Test sampling trajectory segments."""
        segment = populated_buffer.sample_trajectory_segment(length=10)
        
        assert segment["obs"].shape == (10, 11)
        assert segment["actions"].shape == (10, 3)
    
    def test_get_all_data(self, populated_buffer):
        """Test getting all data from buffer."""
        data = populated_buffer.get_all_data()
        
        assert data["obs"].shape == (100, 11)
        assert data["actions"].shape == (100, 3)
        assert data["rewards"].shape == (100,)
        assert data["next_obs"].shape == (100, 11)
        assert data["dones"].shape == (100,)


class TestTrainValSplit:
    """Tests for train/val split functionality."""
    
    def test_split_ratios(self):
        """Test that split respects the ratio."""
        buffer = ReplayBuffer(capacity=100, obs_dim=4, act_dim=2)
        
        for i in range(100):
            obs = np.random.randn(4).astype(np.float32)
            action = np.random.randn(2).astype(np.float32)
            buffer.add(obs, action, 0.0, obs, False)
        
        train_data, val_data = train_val_split(buffer, val_ratio=0.2, seed=42)
        
        assert len(train_data["obs"]) == 80
        assert len(val_data["obs"]) == 20
    
    def test_split_reproducibility(self):
        """Test that split is reproducible with same seed."""
        buffer = ReplayBuffer(capacity=50, obs_dim=4, act_dim=2)
        
        for i in range(50):
            obs = np.full(4, i, dtype=np.float32)
            action = np.zeros(2)
            buffer.add(obs, action, 0.0, obs, False)
        
        train1, val1 = train_val_split(buffer, val_ratio=0.2, seed=123)
        train2, val2 = train_val_split(buffer, val_ratio=0.2, seed=123)
        
        np.testing.assert_array_equal(train1["obs"], train2["obs"])
        np.testing.assert_array_equal(val1["obs"], val2["obs"])


class TestReplayBufferRepr:
    """Tests for buffer string representation."""
    
    def test_repr(self):
        """Test buffer __repr__ method."""
        buffer = ReplayBuffer(capacity=1000, obs_dim=11, act_dim=3)
        buffer.add(np.zeros(11), np.zeros(3), 0.0, np.zeros(11), False)
        
        repr_str = repr(buffer)
        
        assert "ReplayBuffer" in repr_str
        assert "1000" in repr_str  # capacity
        assert "11" in repr_str    # obs_dim
        assert "3" in repr_str     # act_dim
