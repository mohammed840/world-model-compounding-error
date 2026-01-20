"""
World Models for Long-Horizon Control with Error-Aware Planning
================================================================

A research-grade implementation of probabilistic ensemble world models
with uncertainty-aware MPC planning for Hopper-v4 (Gymnasium MuJoCo).

Key Components:
- Probabilistic ensemble dynamics models with Gaussian outputs
- CEM-MPC planner with error-aware uncertainty penalty
- RLM-style analysis layer with pointer-based recursion
"""

__version__ = "0.1.0"
__author__ = "Research Team"
