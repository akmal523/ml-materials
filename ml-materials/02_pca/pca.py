"""
Principal Component Analysis (PCA) — from scratch and via scikit-learn.

Steps covered:
  1. Load and visualise the raw 2-D dataset.
  2. Centre the data (subtract column means).
  3. Compute the covariance matrix manually.
  4. Eigendecomposition → principal components.
  5. Project data onto the top-k eigenvectors.
  6. Repeat using sklearn.decomposition.PCA for verification.

Dataset : synthetic_pca_data.csv  (two correlated features x1, x2)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for servers
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

DATA_PATH   = "../data/synthetic_pca_data.csv"
RESULTS_DIR = "../results"
PLOTS_DIR   = os.path.join(RESULTS_DIR, "plots")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {path!r}  —  shape: {df.shape}")
    print(df.describe().to_string(), "\n")
    return df


def center(df: pd.DataFrame) -> pd.DataFrame:
    """Subtract column means so the data is centred at the origin."""
    return df - df.mean()


def covariance_matrix(df_centered: pd.DataFrame) -> np.ndarray:
    """
    Manual covariance matrix:  C = X^T X / (n - 1)

    Cov(X, Y) = sum[(Xi - X_mean)(Yi - Y_mean)] / (n - 1)
    Positive cov  → X and Y increase together.
    Negative cov  → one increases while the other decreases.
    """
    n = len(df_centered)
    X = df_centered.values
    return (X.T @ X) / (n - 1)


def pca_manual(df_centered: pd.DataFrame, k: int = 2):
    """
    Eigendecomposition of the covariance matrix.

    Eigenvectors → directions of maximum variance (principal components).
    Eigenvalues  → magnitude of variance explained along each direction.

    Returns the projected data (n_samples × k) and the sorted eigenvalues.
    """
    cov = covariance_matrix(df_centered)
    eigenvalues, eigenvectors = np.linalg.eig(cov)

    # Sort descending by eigenvalue
    order       = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    subset      = eigenvectors[:, :k]
    projected   = df_centered.values @ subset
    return projected, eigenvalues, eigenvectors


def pca_sklearn(df: pd.DataFrame, n_components: int = 2):
    """
    sklearn PCA with prior StandardScaler normalisation.
    Returns projected DataFrame and the fitted PCA object.
    """
    scaler      = StandardScaler()
    df_scaled   = scaler.fit_transform(df)
    pca         = PCA(n_components=n_components)
    transformed = pca.fit_transform(df_scaled)
    df_pca      = pd.DataFrame(transformed,
                               columns=[f"PC{i+1}" for i in range(n_components)])
    return df_pca, pca


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_raw(df: pd.DataFrame, save_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(df["x1"], df["x2"], alpha=0.5, edgecolors="k", linewidths=0.3)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("Raw data")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "pca_01_raw.png"), dpi=150)
    plt.close(fig)


def plot_centered(df_centered: pd.DataFrame, save_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(df_centered["x1"], df_centered["x2"],
               alpha=0.5, edgecolors="k", linewidths=0.3)
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.axvline(0, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("Mean-centred data")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "pca_02_centered.png"), dpi=150)
    plt.close(fig)


def plot_projection(df_centered: pd.DataFrame,
                    projected: np.ndarray, save_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(df_centered["x1"], df_centered["x2"],
               alpha=0.4, label="Original (centred)", edgecolors="k", linewidths=0.3)
    if projected.ndim == 1 or projected.shape[1] == 1:
        p = projected.ravel()
        ax.scatter(p, np.zeros_like(p), color="red", alpha=0.4,
                   label="Projected (PC1 only)")
    else:
        ax.scatter(projected[:, 0], projected[:, 1],
                   color="red", alpha=0.4, label="Projected (PC1, PC2)")
    ax.set_xlabel("x1 / PC1")
    ax.set_ylabel("x2 / PC2")
    ax.set_title("Manual PCA — projection")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "pca_03_projection.png"), dpi=150)
    plt.close(fig)


def plot_sklearn_vs_manual(df_centered: pd.DataFrame,
                           df_pca: pd.DataFrame, save_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(df_centered["x1"], df_centered["x2"],
               alpha=0.4, label="Original (centred)", edgecolors="k", linewidths=0.3)
    ax.scatter(df_pca["PC1"], df_pca["PC2"],
               color="red", alpha=0.4, label="sklearn PCA")
    ax.set_xlabel("x1 / PC1")
    ax.set_ylabel("x2 / PC2")
    ax.set_title("sklearn PCA (standardised) vs original")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "pca_04_sklearn.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def save_results(eigenvalues: np.ndarray,
                 explained_ratio: np.ndarray,
                 cov_matrix: np.ndarray,
                 out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "02_pca_results.txt")

    with open(path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("MODULE 2 — PCA: RESULTS\n")
        f.write("=" * 60 + "\n\n")

        f.write("COVARIANCE MATRIX (manual)\n")
        f.write("-" * 40 + "\n")
        f.write(f"  [[{cov_matrix[0,0]:>8.4f}  {cov_matrix[0,1]:>8.4f}]\n")
        f.write(f"   [{cov_matrix[1,0]:>8.4f}  {cov_matrix[1,1]:>8.4f}]]\n\n")
        f.write("  Interpretation:\n")
        f.write("    Diagonal entries  — variance of each feature.\n")
        f.write("    Off-diagonal      — covariance between x1 and x2.\n")
        f.write("    A positive off-diagonal value means x1 and x2 tend\n")
        f.write("    to increase together (positive linear relationship).\n\n")

        f.write("EIGENVALUES (descending)\n")
        f.write("-" * 40 + "\n")
        for i, ev in enumerate(eigenvalues):
            f.write(f"  PC{i+1}: {ev:.4f}\n")
        f.write("\n")

        f.write("VARIANCE EXPLAINED (sklearn PCA, standardised)\n")
        f.write("-" * 40 + "\n")
        cumulative = 0.0
        for i, r in enumerate(explained_ratio):
            cumulative += r
            f.write(f"  PC{i+1}: {r*100:.1f}%  (cumulative: {cumulative*100:.1f}%)\n")
        f.write("\n")

        f.write("INTERPRETATION\n")
        f.write("-" * 40 + "\n")
        f.write("  The first principal component (PC1) captures the direction\n")
        f.write("  of greatest variance in the data — essentially the axis\n")
        f.write("  along which points are most spread out.\n")
        f.write("  PC2 is orthogonal to PC1 and captures the remaining variance.\n")
        f.write("  When the two features are strongly correlated, PC1 alone\n")
        f.write("  explains most of the variance, and dimensionality reduction\n")
        f.write("  from 2D to 1D loses little information.\n\n")

        f.write("PLOTS SAVED\n")
        f.write("-" * 40 + "\n")
        f.write("  results/plots/pca_01_raw.png\n")
        f.write("  results/plots/pca_02_centered.png\n")
        f.write("  results/plots/pca_03_projection.png\n")
        f.write("  results/plots/pca_04_sklearn.png\n")

    print(f"Results saved to {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs(PLOTS_DIR, exist_ok=True)

    df          = load_data(DATA_PATH)
    df_centered = center(df)

    cov = covariance_matrix(df_centered)
    print("Covariance matrix (manual):")
    print(cov, "\n")

    # --- Manual PCA ---
    projected_2d, eigenvalues, _ = pca_manual(df_centered, k=2)
    print("Eigenvalues (descending):", eigenvalues)

    # --- sklearn PCA ---
    df_pca, pca_model = pca_sklearn(df, n_components=2)
    print(f"\nsklearn explained variance ratio: {pca_model.explained_variance_ratio_}")

    # --- Plots ---
    plot_raw(df, PLOTS_DIR)
    plot_centered(df_centered, PLOTS_DIR)
    plot_projection(df_centered, projected_2d, PLOTS_DIR)
    plot_sklearn_vs_manual(df_centered, df_pca, PLOTS_DIR)
    print("Plots saved to", PLOTS_DIR)

    # --- Save results ---
    save_results(eigenvalues, pca_model.explained_variance_ratio_,
                 cov, RESULTS_DIR)
