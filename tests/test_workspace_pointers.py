"""
Tests for workspace pointer parsing and resolution.
"""

import pytest

from wmhopper.workspace.pointers import (
    Pointer,
    parse_pointer,
    list_pointers,
    NAMESPACE_DOCS,
)


class TestPointerParsing:
    """Tests for pointer string parsing."""
    
    def test_simple_pointer(self):
        """Test parsing a simple namespace:run_id pointer."""
        p = parse_pointer("media:run_001")
        
        assert p.namespace == "media"
        assert p.run_id == "run_001"
        assert p.path_parts == []
        assert p.filters == {}
    
    def test_pointer_with_path(self):
        """Test parsing pointer with path components."""
        p = parse_pointer("media:run_001/controller_cem/episode_0.mp4")
        
        assert p.namespace == "media"
        assert p.run_id == "run_001"
        assert p.path_parts == ["controller_cem", "episode_0.mp4"]
        assert p.filters == {}
    
    def test_pointer_with_filters(self):
        """Test parsing pointer with key=value filters."""
        p = parse_pointer("media:run_001/controller=cem/lambda=0.1/seed=3")
        
        assert p.namespace == "media"
        assert p.run_id == "run_001"
        assert p.filters == {"controller": "cem", "lambda": "0.1", "seed": "3"}
        assert p.path_parts == []  # filters are extracted
    
    def test_pointer_with_mixed_path_and_filters(self):
        """Test parsing pointer with both path and filters."""
        p = parse_pointer("framegrid:run_001/demo=5/horizon=10/grid.png")
        
        assert p.namespace == "framegrid"
        assert p.run_id == "run_001"
        assert p.filters == {"demo": "5", "horizon": "10"}
        assert "grid.png" in p.path_parts
    
    def test_invalid_pointer_no_namespace(self):
        """Test that pointer without namespace raises error."""
        with pytest.raises(ValueError, match="missing namespace"):
            parse_pointer("run_001/some/path")
    
    def test_pointer_full_path(self):
        """Test full_path property."""
        p = parse_pointer("plot:run_001/compounding_error.png")
        
        assert p.full_path == "run_001/compounding_error.png"
    
    def test_robomimic_pointer(self):
        """Test parsing RoboMimic-specific pointers."""
        p = parse_pointer("robomimic_plot:latent_wm_20240101/compounding_error")
        
        assert p.namespace == "robomimic_plot"
        assert p.run_id == "latent_wm_20240101"
        assert "compounding_error" in p.path_parts


class TestNamespaces:
    """Tests for namespace documentation."""
    
    def test_all_namespaces_documented(self):
        """Test that expected namespaces are documented."""
        expected = ["media", "plot", "checkpoint", "data", "framegrid", "robomimic_plot"]
        
        for ns in expected:
            assert ns in NAMESPACE_DOCS, f"Namespace '{ns}' not documented"
    
    def test_namespace_docs_format(self):
        """Test that namespace docs are non-empty strings."""
        for ns, doc in NAMESPACE_DOCS.items():
            assert isinstance(doc, str), f"Doc for '{ns}' is not a string"
            assert len(doc) > 0, f"Doc for '{ns}' is empty"


class TestPointerMatching:
    """Tests for pointer matching against artifacts."""
    
    def test_pointer_matches_basic(self):
        """Test basic pointer matching."""
        from wmhopper.workspace.artifact_index import Artifact
        from pathlib import Path
        
        artifact = Artifact(
            path=Path("/runs/run_001/media/mpc_lambda0.10_seed0.mp4"),
            artifact_type="media",
            namespace="media",
            run_id="run_001",
            metadata={"lambda": 0.1, "seed": 0},
        )
        
        # Matching pointer
        p1 = parse_pointer("media:run_001")
        assert p1.matches(artifact)
        
        # Matching with lambda filter
        p2 = parse_pointer("media:run_001/lambda=0.1")
        assert p2.matches(artifact)
        
        # Non-matching namespace
        p3 = parse_pointer("plot:run_001")
        assert not p3.matches(artifact)
        
        # Non-matching lambda
        p4 = parse_pointer("media:run_001/lambda=0.2")
        assert not p4.matches(artifact)
