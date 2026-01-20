"""
Workspace artifact system for managing experiment outputs.

Provides:
- Artifact indexing and discovery
- Pointer-based access to artifacts
- O(N) scanning in Python (not via LLM calls)
"""

from wmhopper.workspace.artifact_index import ArtifactIndex, Artifact
from wmhopper.workspace.pointers import Pointer, parse_pointer, resolve_pointer
from wmhopper.workspace.reporting import generate_run_report, find_failure_segments

__all__ = [
    "ArtifactIndex",
    "Artifact",
    "Pointer",
    "parse_pointer",
    "resolve_pointer",
    "generate_run_report",
    "find_failure_segments",
]
