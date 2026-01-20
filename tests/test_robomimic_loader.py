"""
Tests for RoboMimic dataset loader.
"""

import numpy as np
import pytest
import tempfile
from pathlib import Path

# Skip if h5py not available
h5py = pytest.importorskip("h5py")


def create_mock_robomimic_hdf5(path: Path, num_demos: int = 3, steps_per_demo: int = 50):
    """Create a mock RoboMimic HDF5 file for testing."""
    with h5py.File(path, "w") as f:
        data_group = f.create_group("data")
        
        for i in range(num_demos):
            demo_group = data_group.create_group(f"demo_{i}")
            
            # Actions: (T, action_dim)
            action_dim = 7
            demo_group.create_dataset(
                "actions",
                data=np.random.randn(steps_per_demo, action_dim).astype(np.float32),
            )
            
            # Observations
            obs_group = demo_group.create_group("obs")
            
            # Low-dim observations
            obs_group.create_dataset(
                "robot0_eef_pos",
                data=np.random.randn(steps_per_demo, 3).astype(np.float32),
            )
            obs_group.create_dataset(
                "robot0_eef_quat",
                data=np.random.randn(steps_per_demo, 4).astype(np.float32),
            )
            obs_group.create_dataset(
                "robot0_gripper_qpos",
                data=np.random.randn(steps_per_demo, 2).astype(np.float32),
            )
            
            # Image observations (84x84x3)
            obs_group.create_dataset(
                "agentview_image",
                data=np.random.randint(0, 255, (steps_per_demo, 84, 84, 3), dtype=np.uint8),
            )
            
            # Rewards (optional)
            demo_group.create_dataset(
                "rewards",
                data=np.random.randn(steps_per_demo).astype(np.float32),
            )


class TestRoboMimicLoader:
    """Tests for RoboMimic dataset loader."""
    
    @pytest.fixture
    def mock_hdf5_path(self):
        """Create a temporary mock HDF5 file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "mock_robomimic.hdf5"
            create_mock_robomimic_hdf5(path, num_demos=3, steps_per_demo=50)
            yield path
    
    def test_load_dataset(self, mock_hdf5_path):
        """Test basic dataset loading."""
        from wmhopper.datasets.robomimic_loader import RoboMimicDataset
        
        dataset = RoboMimicDataset(
            hdf5_path=mock_hdf5_path,
            image_key="agentview_image",
            image_size=(84, 84),
        )
        
        assert dataset.num_demos == 3
        assert dataset.total_transitions == 150  # 3 demos * 50 steps
        assert dataset.action_dim == 7
        assert dataset.has_images
        assert dataset.has_rewards
    
    def test_lowdim_detection(self, mock_hdf5_path):
        """Test automatic low-dim key detection."""
        from wmhopper.datasets.robomimic_loader import RoboMimicDataset
        
        dataset = RoboMimicDataset(
            hdf5_path=mock_hdf5_path,
            image_key="agentview_image",
        )
        
        # Should have detected the low-dim keys
        assert len(dataset.lowdim_keys) > 0
        assert dataset.lowdim_dim == 9  # 3 + 4 + 2
    
    def test_iter_transitions(self, mock_hdf5_path):
        """Test iterating over transitions."""
        from wmhopper.datasets.robomimic_loader import RoboMimicDataset
        
        dataset = RoboMimicDataset(
            hdf5_path=mock_hdf5_path,
            image_key="agentview_image",
            image_size=(84, 84),
        )
        
        count = 0
        for trans in dataset.iter_transitions(include_images=True):
            assert "lowdim_obs" in trans
            assert "action" in trans
            assert "reward" in trans
            assert "lowdim_next" in trans
            assert "done" in trans
            assert "image_obs" in trans
            assert "image_next" in trans
            
            # Check shapes
            assert trans["lowdim_obs"].shape == (9,)
            assert trans["action"].shape == (7,)
            assert trans["image_obs"].shape == (84, 84, 3)
            
            count += 1
            if count >= 10:  # Just check first 10
                break
        
        assert count == 10
    
    def test_get_demo(self, mock_hdf5_path):
        """Test getting a full demonstration."""
        from wmhopper.datasets.robomimic_loader import RoboMimicDataset
        
        dataset = RoboMimicDataset(
            hdf5_path=mock_hdf5_path,
            image_key="agentview_image",
            image_size=(84, 84),
        )
        
        demo = dataset.get_demo(0, include_images=True)
        
        assert "lowdim_obs" in demo
        assert "actions" in demo
        assert "rewards" in demo
        assert "images" in demo
        
        assert demo["lowdim_obs"].shape == (50, 9)
        assert demo["actions"].shape == (50, 7)
        assert demo["images"].shape == (50, 84, 84, 3)
    
    def test_sample_batch(self, mock_hdf5_path):
        """Test sampling a batch of transitions."""
        from wmhopper.datasets.robomimic_loader import RoboMimicDataset
        
        dataset = RoboMimicDataset(
            hdf5_path=mock_hdf5_path,
            image_key="agentview_image",
            image_size=(84, 84),
        )
        
        batch = dataset.sample_batch(batch_size=16, include_images=True)
        
        assert batch["lowdim_obs"].shape == (16, 9)
        assert batch["action"].shape == (16, 7)
        assert batch["image_obs"].shape == (16, 84, 84, 3)
    
    def test_image_normalization(self, mock_hdf5_path):
        """Test that images are normalized to [0, 1]."""
        from wmhopper.datasets.robomimic_loader import RoboMimicDataset
        
        dataset = RoboMimicDataset(
            hdf5_path=mock_hdf5_path,
            image_key="agentview_image",
            image_size=(84, 84),
            normalize_images=True,
        )
        
        for trans in dataset.iter_transitions(include_images=True):
            assert trans["image_obs"].max() <= 1.0
            assert trans["image_obs"].min() >= 0.0
            break


class TestRoboMimicLoaderEdgeCases:
    """Edge case tests for RoboMimic loader."""
    
    def test_missing_file(self):
        """Test that missing file raises error."""
        from wmhopper.datasets.robomimic_loader import RoboMimicDataset
        
        with pytest.raises(FileNotFoundError):
            RoboMimicDataset(hdf5_path="/nonexistent/path.hdf5")
    
    def test_custom_lowdim_keys(self, ):
        """Test specifying custom low-dim keys."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "mock.hdf5"
            create_mock_robomimic_hdf5(path, num_demos=1, steps_per_demo=10)
            
            from wmhopper.datasets.robomimic_loader import RoboMimicDataset
            
            dataset = RoboMimicDataset(
                hdf5_path=path,
                image_key="agentview_image",
                lowdim_keys=["robot0_eef_pos"],  # Only use position
            )
            
            assert dataset.lowdim_dim == 3  # Just the 3D position
