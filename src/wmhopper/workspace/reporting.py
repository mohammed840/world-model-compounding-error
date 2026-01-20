"""
Reporting utilities for workspace analysis.

Provides O(N) scanning over artifacts to generate summaries
and find interesting segments (e.g., top failures).
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from wmhopper.workspace.artifact_index import ArtifactIndex, Artifact


def generate_run_report(
    index: ArtifactIndex,
    run_id: str,
    output_path: Optional[Path] = None,
) -> str:
    """
    Generate a markdown report for a specific run.
    
    Scans all artifacts in the run and produces a structured summary
    with pointers to relevant files.
    
    Args:
        index: ArtifactIndex with scanned workspace.
        run_id: ID of the run to report on.
        output_path: Optional path to save the report.
    
    Returns:
        Markdown report as string.
    """
    artifacts = index.get_run_artifacts(run_id)
    
    if not artifacts:
        return f"# Run Report: {run_id}\n\nNo artifacts found."
    
    lines = [
        f"# Run Report: {run_id}",
        "",
        f"Scanned {len(artifacts)} artifacts.",
        "",
    ]
    
    # Group by namespace
    by_namespace: Dict[str, List[Artifact]] = {}
    for artifact in artifacts:
        ns = artifact.namespace
        if ns not in by_namespace:
            by_namespace[ns] = []
        by_namespace[ns].append(artifact)
    
    # Summary table
    lines.append("## Summary")
    lines.append("")
    lines.append("| Namespace | Count |")
    lines.append("|-----------|-------|")
    for ns in sorted(by_namespace.keys()):
        lines.append(f"| {ns} | {len(by_namespace[ns])} |")
    lines.append("")
    
    # Details by namespace
    for ns in sorted(by_namespace.keys()):
        lines.append(f"## {ns.title()}")
        lines.append("")
        
        for artifact in by_namespace[ns]:
            pointer = artifact.get_pointer()
            rel_path = artifact.path.name
            size_kb = artifact.metadata.get("size_bytes", 0) / 1024
            
            lines.append(f"- `{pointer}`")
            lines.append(f"  - Path: {rel_path}")
            lines.append(f"  - Size: {size_kb:.1f} KB")
            
            # Show relevant metadata
            if "lambda" in artifact.metadata:
                lines.append(f"  - Lambda: {artifact.metadata['lambda']}")
            if "seed" in artifact.metadata:
                lines.append(f"  - Seed: {artifact.metadata['seed']}")
        
        lines.append("")
    
    # Load and include key results if available
    config_artifacts = [a for a in artifacts if a.artifact_type == "config"]
    for config_art in config_artifacts:
        if config_art.path.name == "config.json":
            try:
                with open(config_art.path) as f:
                    config = json.load(f)
                lines.append("## Configuration")
                lines.append("")
                lines.append("```json")
                lines.append(json.dumps(config, indent=2))
                lines.append("```")
                lines.append("")
            except Exception:
                pass
    
    report = "\n".join(lines)
    
    if output_path:
        with open(output_path, "w") as f:
            f.write(report)
    
    return report


def find_failure_segments(
    index: ArtifactIndex,
    run_id: str,
    top_k: int = 5,
) -> List[Dict]:
    """
    Find trajectory segments with highest prediction errors.
    
    Scans rollout data files (O(N) in Python) and returns pointers
    to the segments with highest errors.
    
    Args:
        index: ArtifactIndex with scanned workspace.
        run_id: ID of the run to analyze.
        top_k: Number of top failure segments to return.
    
    Returns:
        List of dicts with 'pointer', 'error', 'horizon', 'metadata'.
    """
    failures = []
    
    # Find all data artifacts that might contain error information
    data_artifacts = [
        a for a in index.get_run_artifacts(run_id)
        if a.artifact_type == "data" and a.path.suffix == ".npz"
    ]
    
    for artifact in data_artifacts:
        try:
            data = np.load(artifact.path, allow_pickle=True)
            
            # Look for error-related keys
            for key in data.files:
                if "mse" in key.lower() or "error" in key.lower():
                    errors = data[key]
                    
                    if hasattr(errors, "__len__") and len(errors) > 0:
                        # Find indices of top errors
                        if isinstance(errors, np.ndarray) and errors.ndim >= 1:
                            flat_errors = errors.flatten()
                            top_indices = np.argsort(flat_errors)[-top_k:][::-1]
                            
                            for idx in top_indices:
                                failures.append({
                                    "pointer": f"data:{run_id}/{artifact.path.name}#{key}[{idx}]",
                                    "error": float(flat_errors[idx]),
                                    "key": key,
                                    "index": int(idx),
                                    "file": str(artifact.path.name),
                                })
            
            data.close()
            
        except Exception as e:
            continue
    
    # Sort by error (descending) and return top k
    failures.sort(key=lambda x: x["error"], reverse=True)
    return failures[:top_k]


def find_best_lambdas(
    index: ArtifactIndex,
    run_id: str,
) -> List[Dict]:
    """
    Find the best performing lambda values from sweep results.
    
    Args:
        index: ArtifactIndex with scanned workspace.
        run_id: ID of the run to analyze.
    
    Returns:
        List of dicts with lambda, return, gap, and pointer.
    """
    results = []
    
    # Look for sweep results
    for artifact in index.get_run_artifacts(run_id):
        if artifact.path.name == "sweep_results.json":
            try:
                with open(artifact.path) as f:
                    sweep = json.load(f)
                
                if "results" in sweep:
                    for entry in sweep["results"]:
                        results.append({
                            "lambda": entry.get("lambda", 0),
                            "return": entry.get("mean_return", 0),
                            "gap": entry.get("gap", 0),
                            "pointer": f"penalty_sweep:{run_id}/lambda={entry.get('lambda', 0):.2f}",
                        })
                
                # Sort by return
                results.sort(key=lambda x: x["return"], reverse=True)
                
            except Exception:
                pass
    
    return results


def generate_failure_report(
    index: ArtifactIndex,
    run_id: str,
    output_path: Optional[Path] = None,
) -> str:
    """
    Generate a failure analysis report.
    
    Args:
        index: ArtifactIndex with scanned workspace.
        run_id: ID of the run to analyze.
        output_path: Optional path to save the report.
    
    Returns:
        Markdown report as string.
    """
    lines = [
        f"# Failure Analysis: {run_id}",
        "",
    ]
    
    # Find top failures
    failures = find_failure_segments(index, run_id, top_k=10)
    
    if failures:
        lines.append("## Top Prediction Failures")
        lines.append("")
        lines.append("| Rank | Error | Key | Pointer |")
        lines.append("|------|-------|-----|---------|")
        
        for i, failure in enumerate(failures, 1):
            lines.append(
                f"| {i} | {failure['error']:.4f} | {failure['key']} | `{failure['pointer']}` |"
            )
        
        lines.append("")
    else:
        lines.append("No failure data found.")
        lines.append("")
    
    # Find lambda comparison
    lambdas = find_best_lambdas(index, run_id)
    
    if lambdas:
        lines.append("## Lambda Performance")
        lines.append("")
        lines.append("| λ | Return | Gap | Pointer |")
        lines.append("|---|--------|-----|---------|")
        
        for entry in lambdas:
            lines.append(
                f"| {entry['lambda']:.2f} | {entry['return']:.2f} | "
                f"{entry['gap']:.2f} | `{entry['pointer']}` |"
            )
        
        lines.append("")
    
    report = "\n".join(lines)
    
    if output_path:
        with open(output_path, "w") as f:
            f.write(report)
    
    return report
