"""
Pointer system for referencing artifacts.

Provides structured access to artifacts via pointer strings like:
- media:run_XXX/controller=cem/lambda=0.1/seed=3
- framegrid:run_YYY/task=can/h=10/example=2
- robomimic_plot:run_ZZZ/compounding_error
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from wmhopper.workspace.artifact_index import ArtifactIndex, Artifact


@dataclass
class Pointer:
    """
    Parsed pointer reference.
    
    Attributes:
        namespace: Pointer namespace (media, framegrid, plot, etc.).
        run_id: Run identifier.
        path_parts: List of path components.
        filters: Key-value filters extracted from path.
        raw: Original pointer string.
    """
    namespace: str
    run_id: str
    path_parts: List[str]
    filters: Dict[str, str]
    raw: str
    
    @property
    def full_path(self) -> str:
        """Get full path as string."""
        parts = [self.run_id] + self.path_parts
        return "/".join(parts)
    
    def matches(self, artifact: Artifact) -> bool:
        """Check if this pointer matches an artifact."""
        # Namespace must match
        if self.namespace != artifact.namespace:
            return False
        
        # Run ID must match
        if self.run_id not in artifact.run_id:
            return False
        
        # Check filters against metadata
        for key, value in self.filters.items():
            if key == "lambda":
                artifact_lambda = artifact.metadata.get("lambda")
                if artifact_lambda is not None:
                    if abs(float(value) - artifact_lambda) > 0.001:
                        return False
            elif key == "seed":
                artifact_seed = artifact.metadata.get("seed")
                if artifact_seed is not None:
                    if int(value) != artifact_seed:
                        return False
            elif key in artifact.metadata:
                if str(artifact.metadata[key]) != str(value):
                    return False
        
        # Check path parts
        for part in self.path_parts:
            if "=" not in part:  # Not a filter, must be in filename
                if part not in str(artifact.path):
                    return False
        
        return True


def parse_pointer(pointer_str: str) -> Pointer:
    """
    Parse a pointer string into a Pointer object.
    
    Pointer syntax:
        namespace:run_id/path/component=value/...
    
    Examples:
        - media:run_001/mpc_lambda0.1_seed0.mp4
        - framegrid:20240101_baseline/demo=5/horizon=10
        - robomimic_plot:latent_wm/compounding_error
    
    Args:
        pointer_str: Pointer string to parse.
    
    Returns:
        Parsed Pointer object.
    
    Raises:
        ValueError: If pointer string is invalid.
    """
    if ":" not in pointer_str:
        raise ValueError(f"Invalid pointer: missing namespace separator ':' in '{pointer_str}'")
    
    namespace, rest = pointer_str.split(":", 1)
    
    if "/" not in rest:
        # Just namespace:run_id
        return Pointer(
            namespace=namespace,
            run_id=rest,
            path_parts=[],
            filters={},
            raw=pointer_str,
        )
    
    parts = rest.split("/")
    run_id = parts[0]
    path_parts = parts[1:]
    
    # Extract key=value filters
    filters = {}
    clean_parts = []
    
    for part in path_parts:
        if "=" in part:
            key, value = part.split("=", 1)
            filters[key] = value
        else:
            clean_parts.append(part)
    
    return Pointer(
        namespace=namespace,
        run_id=run_id,
        path_parts=clean_parts,
        filters=filters,
        raw=pointer_str,
    )


def resolve_pointer(
    pointer: Union[str, Pointer],
    index: ArtifactIndex,
) -> List[Artifact]:
    """
    Resolve a pointer to matching artifacts.
    
    Args:
        pointer: Pointer string or Pointer object.
        index: ArtifactIndex to search.
    
    Returns:
        List of matching artifacts.
    """
    if isinstance(pointer, str):
        pointer = parse_pointer(pointer)
    
    matches = []
    
    for artifact in index.artifacts:
        if pointer.matches(artifact):
            matches.append(artifact)
    
    return matches


def open_pointer(
    pointer: Union[str, Pointer],
    index: ArtifactIndex,
) -> Tuple[Optional[Path], Optional[Dict]]:
    """
    Open a pointer and return the file path and metadata.
    
    If multiple artifacts match, returns the first one.
    
    Args:
        pointer: Pointer string or Pointer object.
        index: ArtifactIndex to search.
    
    Returns:
        Tuple of (file_path, metadata) or (None, None) if not found.
    """
    matches = resolve_pointer(pointer, index)
    
    if not matches:
        return None, None
    
    artifact = matches[0]
    return artifact.path, artifact.metadata


def list_pointers(
    index: ArtifactIndex,
    namespace: Optional[str] = None,
    run_id: Optional[str] = None,
) -> List[str]:
    """
    List all available pointers in the index.
    
    Args:
        index: ArtifactIndex to list from.
        namespace: Filter by namespace.
        run_id: Filter by run ID.
    
    Returns:
        List of pointer strings.
    """
    pointers = []
    
    for artifact in index.artifacts:
        if namespace and artifact.namespace != namespace:
            continue
        if run_id and artifact.run_id != run_id:
            continue
        
        pointers.append(artifact.get_pointer())
    
    return sorted(pointers)


# Namespace documentation
NAMESPACE_DOCS = {
    "media": "Video and GIF files from Hopper evaluations",
    "plot": "Plots and visualizations (PNG, JPG)",
    "checkpoint": "Model checkpoints (.pt, .pth)",
    "data": "Data files (NPZ, NPY)",
    "config": "Configuration files (JSON)",
    "metrics": "Training metrics (JSONL)",
    "report": "Generated reports (Markdown)",
    "compounding_error": "Compounding error experiment outputs",
    "penalty_sweep": "Uncertainty penalty sweep outputs",
    "robomimic_plot": "RoboMimic experiment plots",
    "framegrid": "Frame prediction visualizations",
    "robomimic_traj": "RoboMimic trajectory data",
    "model": "Model-related files",
}


def get_namespace_help() -> str:
    """Get help text for all namespaces."""
    lines = ["Available namespaces:"]
    for ns, doc in sorted(NAMESPACE_DOCS.items()):
        lines.append(f"  {ns}: {doc}")
    return "\n".join(lines)
