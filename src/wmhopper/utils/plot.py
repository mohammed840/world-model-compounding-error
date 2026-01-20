"""
Plotting utilities for experiment visualization.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

# Set style for publication-quality plots
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.figsize': (8, 6),
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})


def plot_compounding_error(
    horizons: List[int],
    mse_mean: np.ndarray,
    mse_std: np.ndarray,
    disagreement_mean: Optional[np.ndarray] = None,
    disagreement_std: Optional[np.ndarray] = None,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Compounding Error vs Prediction Horizon"
) -> plt.Figure:
    """
    Plot MSE and optionally disagreement vs prediction horizon.
    
    Args:
        horizons: List of horizon values.
        mse_mean: Mean MSE at each horizon.
        mse_std: Std of MSE at each horizon.
        disagreement_mean: Optional mean disagreement at each horizon.
        disagreement_std: Optional std of disagreement at each horizon.
        save_path: Optional path to save the figure.
        title: Plot title.
    
    Returns:
        Matplotlib figure object.
    """
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Plot MSE
    color1 = '#2E86AB'
    ax1.set_xlabel('Prediction Horizon (steps)')
    ax1.set_ylabel('Mean Squared Error (MSE)', color=color1)
    ax1.plot(horizons, mse_mean, 'o-', color=color1, linewidth=2, markersize=8, label='MSE')
    ax1.fill_between(horizons, mse_mean - mse_std, mse_mean + mse_std, 
                     color=color1, alpha=0.2)
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_yscale('log')
    
    # Plot disagreement on secondary axis if provided
    if disagreement_mean is not None:
        ax2 = ax1.twinx()
        color2 = '#E94F37'
        ax2.set_ylabel('Ensemble Disagreement', color=color2)
        ax2.plot(horizons, disagreement_mean, 's--', color=color2, 
                linewidth=2, markersize=8, label='Disagreement')
        if disagreement_std is not None:
            ax2.fill_between(horizons, 
                           disagreement_mean - disagreement_std, 
                           disagreement_mean + disagreement_std,
                           color=color2, alpha=0.2)
        ax2.tick_params(axis='y', labelcolor=color2)
        ax2.set_yscale('log')
        
        # Combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    else:
        ax1.legend(loc='upper left')
    
    ax1.set_title(title)
    ax1.set_xticks(horizons)
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Saved plot to {save_path}")
    
    return fig


def plot_penalty_sweep(
    lambdas: List[float],
    returns_mean: np.ndarray,
    returns_std: np.ndarray,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Real Environment Return vs Uncertainty Penalty λ"
) -> plt.Figure:
    """
    Plot real environment returns vs uncertainty penalty coefficient.
    
    Args:
        lambdas: List of lambda values.
        returns_mean: Mean return at each lambda.
        returns_std: Std of return at each lambda.
        save_path: Optional path to save the figure.
        title: Plot title.
    
    Returns:
        Matplotlib figure object.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    color = '#2E86AB'
    ax.errorbar(lambdas, returns_mean, yerr=returns_std, 
                fmt='o-', color=color, linewidth=2, markersize=10,
                capsize=5, capthick=2, elinewidth=2)
    
    # Highlight best lambda
    best_idx = np.argmax(returns_mean)
    ax.scatter([lambdas[best_idx]], [returns_mean[best_idx]], 
               color='#E94F37', s=200, zorder=5, marker='*',
               label=f'Best λ = {lambdas[best_idx]:.2f}')
    
    ax.set_xlabel('Uncertainty Penalty Coefficient (λ)')
    ax.set_ylabel('Real Environment Return')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add horizontal line for baseline (lambda=0)
    ax.axhline(y=returns_mean[0], color='gray', linestyle='--', 
               alpha=0.5, label='Baseline (λ=0)')
    
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Saved plot to {save_path}")
    
    return fig


def plot_sim_vs_real_gap(
    labels: List[str],
    predicted_returns: np.ndarray,
    real_returns: np.ndarray,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Sim-to-Real Gap: Predicted vs Actual Returns"
) -> plt.Figure:
    """
    Plot predicted (world model) vs actual (real env) returns.
    
    Args:
        labels: Labels for each configuration (e.g., lambda values).
        predicted_returns: Returns predicted by world model.
        real_returns: Actual returns in real environment.
        save_path: Optional path to save the figure.
        title: Plot title.
    
    Returns:
        Matplotlib figure object.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    x = np.arange(len(labels))
    width = 0.35
    
    # Bar chart comparison
    color_pred = '#2E86AB'
    color_real = '#A3BE8C'
    
    bars1 = ax1.bar(x - width/2, predicted_returns, width, 
                    label='Predicted (World Model)', color=color_pred)
    bars2 = ax1.bar(x + width/2, real_returns, width,
                    label='Actual (Real Env)', color=color_real)
    
    ax1.set_xlabel('Configuration')
    ax1.set_ylabel('Episode Return')
    ax1.set_title('Predicted vs Actual Returns')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Gap visualization
    gaps = predicted_returns - real_returns
    colors = ['#E94F37' if g > 0 else '#A3BE8C' for g in gaps]
    
    ax2.bar(x, gaps, color=colors)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.set_xlabel('Configuration')
    ax2.set_ylabel('Gap (Predicted - Actual)')
    ax2.set_title('Sim-to-Real Gap (positive = overestimation)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    fig.suptitle(title, fontsize=14, y=1.02)
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Saved plot to {save_path}")
    
    return fig


def plot_calibration(
    predicted_uncertainty: np.ndarray,
    realized_error: np.ndarray,
    n_bins: int = 10,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Uncertainty Calibration"
) -> plt.Figure:
    """
    Plot calibration of predicted uncertainty vs realized error.
    
    Args:
        predicted_uncertainty: Predicted uncertainty values.
        realized_error: Actual realized errors.
        n_bins: Number of bins for calibration.
        save_path: Optional path to save the figure.
        title: Plot title.
    
    Returns:
        Matplotlib figure object.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Bin by predicted uncertainty
    bin_edges = np.percentile(predicted_uncertainty, 
                              np.linspace(0, 100, n_bins + 1))
    bin_edges[-1] += 1e-6  # Ensure last point is included
    
    bin_indices = np.digitize(predicted_uncertainty, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    
    bin_means_pred = []
    bin_means_real = []
    bin_stds_real = []
    
    for i in range(n_bins):
        mask = bin_indices == i
        if mask.sum() > 0:
            bin_means_pred.append(predicted_uncertainty[mask].mean())
            bin_means_real.append(realized_error[mask].mean())
            bin_stds_real.append(realized_error[mask].std())
        else:
            bin_means_pred.append(np.nan)
            bin_means_real.append(np.nan)
            bin_stds_real.append(np.nan)
    
    bin_means_pred = np.array(bin_means_pred)
    bin_means_real = np.array(bin_means_real)
    bin_stds_real = np.array(bin_stds_real)
    
    # Calibration plot
    valid = ~np.isnan(bin_means_pred)
    ax1.errorbar(bin_means_pred[valid], bin_means_real[valid], 
                 yerr=bin_stds_real[valid], fmt='o-', 
                 color='#2E86AB', linewidth=2, markersize=8,
                 capsize=3, capthick=1.5)
    
    # Perfect calibration line
    lims = [0, max(bin_means_pred[valid].max(), bin_means_real[valid].max()) * 1.1]
    ax1.plot(lims, lims, 'k--', alpha=0.5, label='Perfect calibration')
    
    ax1.set_xlabel('Predicted Uncertainty (binned mean)')
    ax1.set_ylabel('Realized Error (mean ± std)')
    ax1.set_title('Calibration Plot')
    ax1.legend()
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.grid(True, alpha=0.3)
    
    # Scatter plot
    ax2.scatter(predicted_uncertainty, realized_error, 
                alpha=0.3, s=10, color='#2E86AB')
    ax2.plot(lims, lims, 'k--', alpha=0.5, label='y=x')
    ax2.set_xlabel('Predicted Uncertainty')
    ax2.set_ylabel('Realized Error')
    ax2.set_title('Uncertainty vs Error Scatter')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14, y=1.02)
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Saved plot to {save_path}")
    
    return fig


def plot_training_curves(
    epochs: np.ndarray,
    train_loss: np.ndarray,
    val_loss: Optional[np.ndarray] = None,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "World Model Training"
) -> plt.Figure:
    """
    Plot training and validation loss curves.
    
    Args:
        epochs: Array of epoch numbers.
        train_loss: Training loss values.
        val_loss: Optional validation loss values.
        save_path: Optional path to save the figure.
        title: Plot title.
    
    Returns:
        Matplotlib figure object.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(epochs, train_loss, 'o-', color='#2E86AB', 
            linewidth=2, markersize=4, label='Train Loss')
    
    if val_loss is not None:
        ax.plot(epochs, val_loss, 's-', color='#E94F37',
                linewidth=2, markersize=4, label='Val Loss')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (Gaussian NLL)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Saved plot to {save_path}")
    
    return fig
