"""
Artifact indexing for experiment runs.

Scans run directories and builds an index of all artifacts
(checkpoints, plots, media, rollouts, etc.).
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union


@dataclass
class Artifact:
    """
    Represents a single artifact in the workspace.
    
    Attributes:
        path: Absolute path to the artifact file.
        artifact_type: Type of artifact (checkpoint, plot, media, data, etc.).
        namespace: Pointer namespace (e.g., 'media', 'plot', 'checkpoint').
        run_id: ID of the run this artifact belongs to.
        metadata: Additional metadata.
        created_at: Creation timestamp.
    """
    path: Path
    artifact_type: str
    namespace: str
    run_id: str
    metadata: Dict = field(default_factory=dict)
    created_at: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "path": str(self.path),
            "artifact_type": self.artifact_type,
            "namespace": self.namespace,
            "run_id": self.run_id,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }
    
    @classmethod
    def from_dict(cls, d: Dict) -> "Artifact":
        return cls(
            path=Path(d["path"]),
            artifact_type=d["artifact_type"],
            namespace=d["namespace"],
            run_id=d["run_id"],
            metadata=d.get("metadata", {}),
            created_at=d.get("created_at"),
        )
    
    def get_pointer(self) -> str:
        """Generate a pointer string for this artifact."""
        rel_path = self.path.name
        return f"{self.namespace}:{self.run_id}/{rel_path}"


class ArtifactIndex:
    """
    Index of all artifacts in a workspace.
    
    Provides O(N) scanning over artifacts with filtering by type,
    namespace, run, etc.
    
    Attributes:
        workspace_path: Root path of the workspace.
        artifacts: List of all indexed artifacts.
    """
    
    # File extension to artifact type mapping
    EXTENSION_TYPES = {
        ".pt": "checkpoint",
        ".pth": "checkpoint",
        ".npz": "data",
        ".npy": "data",
        ".png": "plot",
        ".jpg": "image",
        ".jpeg": "image",
        ".gif": "media",
        ".mp4": "media",
        ".json": "config",
        ".jsonl": "metrics",
        ".md": "report",
    }
    
    # Directory to namespace mapping
    DIR_NAMESPACES = {
        "media": "media",
        "plots": "plot",
        "checkpoints": "checkpoint",
        "data": "data",
        "model": "model",
        "compounding_error": "compounding_error",
        "penalty_sweep": "penalty_sweep",
        "plots_robomimic": "robomimic_plot",
        "media_robomimic": "framegrid",
    }
    
    def __init__(self, workspace_path: Union[str, Path]):
        """
        Initialize the artifact index.
        
        Args:
            workspace_path: Path to workspace root (e.g., 'runs/').
        """
        self.workspace_path = Path(workspace_path)
        self.artifacts: List[Artifact] = []
        self._runs: Dict[str, Dict] = {}
    
    def scan(self) -> int:
        """
        Scan the workspace and index all artifacts.
        
        Returns:
            Number of artifacts indexed.
        """
        self.artifacts.clear()
        self._runs.clear()
        
        if not self.workspace_path.exists():
            return 0
        
        # Find all run directories
        for run_dir in self.workspace_path.iterdir():
            if not run_dir.is_dir():
                continue
            if run_dir.name.startswith("."):
                continue
            
            run_id = run_dir.name
            self._runs[run_id] = {
                "path": run_dir,
                "artifacts": [],
            }
            
            # Scan all files in this run
            for file_path in run_dir.rglob("*"):
                if not file_path.is_file():
                    continue
                if file_path.name.startswith("."):
                    continue
                
                artifact = self._index_file(file_path, run_id)
                if artifact:
                    self.artifacts.append(artifact)
                    self._runs[run_id]["artifacts"].append(artifact)
        
        return len(self.artifacts)
    
    def _index_file(self, file_path: Path, run_id: str) -> Optional[Artifact]:
        """Index a single file."""
        # Determine artifact type from extension
        ext = file_path.suffix.lower()
        artifact_type = self.EXTENSION_TYPES.get(ext, "other")
        
        # Determine namespace from parent directory
        parent_name = file_path.parent.name
        namespace = self.DIR_NAMESPACES.get(parent_name, "other")
        
        # Special handling for some paths
        if "robomimic" in str(file_path).lower():
            if ext in [".png", ".jpg"]:
                namespace = "robomimic_plot" if "plot" in str(file_path) else "framegrid"
        
        # Get creation time
        try:
            created_at = datetime.fromtimestamp(file_path.stat().st_mtime).isoformat()
        except Exception:
            created_at = None
        
        # Build metadata
        metadata = {
            "size_bytes": file_path.stat().st_size,
            "extension": ext,
        }
        
        # Try to extract additional metadata from filename
        if "lambda" in file_path.stem:
            # Parse lambda value from filename like "mpc_lambda0.05_seed0"
            import re
            match = re.search(r"lambda([\d.]+)", file_path.stem)
            if match:
                metadata["lambda"] = float(match.group(1))
        
        if "seed" in file_path.stem:
            import re
            match = re.search(r"seed(\d+)", file_path.stem)
            if match:
                metadata["seed"] = int(match.group(1))
        
        return Artifact(
            path=file_path,
            artifact_type=artifact_type,
            namespace=namespace,
            run_id=run_id,
            metadata=metadata,
            created_at=created_at,
        )
    
    def get_runs(self) -> List[str]:
        """Get list of run IDs."""
        return list(self._runs.keys())
    
    def get_run_artifacts(self, run_id: str) -> List[Artifact]:
        """Get all artifacts for a specific run."""
        if run_id in self._runs:
            return self._runs[run_id]["artifacts"]
        return []
    
    def filter_by_type(self, artifact_type: str) -> List[Artifact]:
        """Filter artifacts by type."""
        return [a for a in self.artifacts if a.artifact_type == artifact_type]
    
    def filter_by_namespace(self, namespace: str) -> List[Artifact]:
        """Filter artifacts by namespace."""
        return [a for a in self.artifacts if a.namespace == namespace]
    
    def filter_by_extension(self, ext: str) -> List[Artifact]:
        """Filter artifacts by file extension."""
        if not ext.startswith("."):
            ext = "." + ext
        return [a for a in self.artifacts if a.metadata.get("extension") == ext]
    
    def find_by_pointer_prefix(self, prefix: str) -> List[Artifact]:
        """Find artifacts whose pointer starts with prefix."""
        return [a for a in self.artifacts if a.get_pointer().startswith(prefix)]
    
    def get_media_artifacts(self) -> List[Artifact]:
        """Get all media artifacts (MP4, GIF)."""
        return self.filter_by_namespace("media")
    
    def get_plot_artifacts(self) -> List[Artifact]:
        """Get all plot artifacts (PNG, JPG)."""
        return self.filter_by_type("plot")
    
    def get_checkpoint_artifacts(self) -> List[Artifact]:
        """Get all checkpoint artifacts (.pt, .pth)."""
        return self.filter_by_type("checkpoint")
    
    def save(self, path: Optional[Path] = None) -> Path:
        """
        Save the index to a JSON file.
        
        Args:
            path: Path to save to. Defaults to workspace/artifacts.json.
        
        Returns:
            Path to saved file.
        """
        if path is None:
            path = self.workspace_path / "artifacts.json"
        
        data = {
            "workspace": str(self.workspace_path),
            "scanned_at": datetime.now().isoformat(),
            "num_artifacts": len(self.artifacts),
            "runs": list(self._runs.keys()),
            "artifacts": [a.to_dict() for a in self.artifacts],
        }
        
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        
        return path
    
    def load(self, path: Optional[Path] = None) -> int:
        """
        Load the index from a JSON file.
        
        Args:
            path: Path to load from. Defaults to workspace/artifacts.json.
        
        Returns:
            Number of artifacts loaded.
        """
        if path is None:
            path = self.workspace_path / "artifacts.json"
        
        if not path.exists():
            return 0
        
        with open(path) as f:
            data = json.load(f)
        
        self.artifacts = [Artifact.from_dict(a) for a in data.get("artifacts", [])]
        
        # Rebuild runs index
        self._runs.clear()
        for artifact in self.artifacts:
            if artifact.run_id not in self._runs:
                self._runs[artifact.run_id] = {
                    "path": artifact.path.parent.parent,
                    "artifacts": [],
                }
            self._runs[artifact.run_id]["artifacts"].append(artifact)
        
        return len(self.artifacts)
    
    def summary(self) -> Dict:
        """Get a summary of the indexed artifacts."""
        type_counts = {}
        namespace_counts = {}
        
        for artifact in self.artifacts:
            type_counts[artifact.artifact_type] = type_counts.get(artifact.artifact_type, 0) + 1
            namespace_counts[artifact.namespace] = namespace_counts.get(artifact.namespace, 0) + 1
        
        return {
            "total_artifacts": len(self.artifacts),
            "num_runs": len(self._runs),
            "by_type": type_counts,
            "by_namespace": namespace_counts,
        }
