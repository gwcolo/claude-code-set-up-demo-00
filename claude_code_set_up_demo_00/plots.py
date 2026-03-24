"""Visualization utilities."""

import matplotlib.pyplot as plt
import pandas as pd


def plot_residuals(y_true: pd.Series, y_pred: pd.Series, save_path=None) -> None:
    """Plot residuals (actual - predicted) against predicted values.

    Parameters
    ----------
    y_true : pd.Series
        Observed target values.
    y_pred : pd.Series
        Model predictions.
    save_path : str or Path, optional
        If provided, save the figure to this path instead of displaying it.
    """
    residuals = y_true - y_pred
    fig, ax = plt.subplots()
    ax.scatter(y_pred, residuals, alpha=0.5)
    ax.axhline(0, color="red", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residual")
    ax.set_title("Residuals vs. Predicted")

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
