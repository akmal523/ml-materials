"""
Unsupervised Learning — K-Means Clustering on Crystal Structures.

K-Means is applied to group atomic structures without using any labels.
Results are then compared against ground-truth labels to assess how well
the algorithm recovers the true crystal structure categories.

Algorithm:
  1. Initialise k centroids (randomly or k-means++).
  2. Assign each point to the nearest centroid.
  3. Recompute centroids as the mean of assigned points.
  4. Repeat 2–3 until assignments do not change.

Objective (minimise inertia):
  sum_i sum_{x in C_i} ||x - mu_i||^2

Assumptions / Limitations:
  - Assumes approximately spherical clusters of similar density.
  - Result depends on initialisation (k-means++ mitigates this).
  - Number of clusters k must be specified in advance.

Dataset: structure_data.csv  (labels used only for evaluation, not training)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    adjusted_rand_score, normalized_mutual_info_score,
    confusion_matrix,
)
import seaborn as sns

DATA_PATH   = "../data/structure_data.csv"
RESULTS_DIR = "../results"
PLOTS_DIR   = os.path.join(RESULTS_DIR, "plots")

LABEL_MAP = {"fcc": 0, "bcc": 1, "hcp": 2}
N_CLUSTERS = 3
SEED       = 39


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_and_prepare(path: str):
    df = pd.read_csv(path, index_col=0).dropna()
    df["ilabel"] = df["label"].map(LABEL_MAP)
    labels  = df["label"].values
    ilabels = df["ilabel"].values
    features = df.drop(columns=["label", "ilabel"])
    print(f"Loaded {path!r}  —  shape: {df.shape}")
    print(f"True class counts: {dict(zip(*np.unique(labels, return_counts=True)))}\n")
    return features, labels, ilabels


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def run_kmeans(features: pd.DataFrame, n_clusters: int = N_CLUSTERS):
    scaler     = StandardScaler()
    X_scaled   = scaler.fit_transform(features)

    kmeans     = KMeans(n_clusters=n_clusters, random_state=SEED,
                        init="k-means++", n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)

    print(f"K-Means inertia: {kmeans.inertia_:.2f}")
    return cluster_labels, kmeans, X_scaled


def best_label_mapping(cluster_labels: np.ndarray,
                        true_labels: np.ndarray) -> np.ndarray:
    """
    K-Means cluster IDs are arbitrary — remap them to match ground-truth
    labels by choosing the majority true label per cluster.
    """
    n_clusters = len(np.unique(cluster_labels))
    mapping    = {}
    for c in range(n_clusters):
        mask    = cluster_labels == c
        if mask.sum() == 0:
            mapping[c] = c
            continue
        counts  = np.bincount(true_labels[mask], minlength=n_clusters)
        mapping[c] = int(np.argmax(counts))
    return np.array([mapping[c] for c in cluster_labels])


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(cluster_labels: np.ndarray, true_ilabels: np.ndarray) -> dict:
    remapped   = best_label_mapping(cluster_labels, true_ilabels)
    naive_acc  = (cluster_labels == true_ilabels).mean()
    mapped_acc = (remapped == true_ilabels).mean()
    ari        = adjusted_rand_score(true_ilabels, cluster_labels)
    nmi        = normalized_mutual_info_score(true_ilabels, cluster_labels)
    cm         = confusion_matrix(true_ilabels, remapped)

    print(f"Naive match rate (no remapping) : {naive_acc:.3f}")
    print(f"Accuracy after label remapping  : {mapped_acc:.3f}")
    print(f"Adjusted Rand Index (ARI)       : {ari:.3f}")
    print(f"Normalized Mutual Info (NMI)    : {nmi:.3f}")

    return {
        "naive_acc": naive_acc, "mapped_acc": mapped_acc,
        "ari": ari, "nmi": nmi, "cm": cm, "remapped": remapped,
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_clusters_vs_truth(features: pd.DataFrame,
                           cluster_labels: np.ndarray,
                           true_ilabels: np.ndarray,
                           col_x: str, col_y: str,
                           save_dir: str) -> None:
    """Side-by-side scatter: K-Means assignments vs ground-truth labels."""
    label_names = {v: k for k, v in LABEL_MAP.items()}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cmap = plt.cm.get_cmap("viridis", N_CLUSTERS)

    # K-Means result
    sc0 = axes[0].scatter(features[col_x], features[col_y],
                          c=cluster_labels, cmap=cmap, s=20, alpha=0.6)
    axes[0].set_title("K-Means clusters")
    axes[0].set_xlabel(col_x)
    axes[0].set_ylabel(col_y)
    plt.colorbar(sc0, ax=axes[0], ticks=range(N_CLUSTERS),
                 label="Cluster ID")

    # Ground truth
    sc1 = axes[1].scatter(features[col_x], features[col_y],
                          c=true_ilabels, cmap=cmap, s=20, alpha=0.6)
    axes[1].set_title("Ground truth")
    axes[1].set_xlabel(col_x)
    axes[1].set_ylabel(col_y)
    cbar = plt.colorbar(sc1, ax=axes[1], ticks=list(LABEL_MAP.values()))
    cbar.set_ticklabels(list(LABEL_MAP.keys()))

    fig.suptitle(f"K-Means vs Ground Truth  ({col_x} vs {col_y})")
    fig.tight_layout()
    path = os.path.join(save_dir, "km_01_clusters_vs_truth.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Plot saved: km_01_clusters_vs_truth.png")


def plot_pred_vs_actual(cluster_labels: np.ndarray,
                        true_ilabels: np.ndarray,
                        save_dir: str) -> None:
    """Line plot comparing K-Means assignments against true labels (sample-wise)."""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(true_ilabels,    alpha=0.8, label="True label",    lw=0.8)
    ax.plot(cluster_labels,  alpha=0.8, label="K-Means label", lw=0.8)
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Class index  (0=FCC, 1=BCC, 2=HCP)")
    ax.set_title("K-Means prediction vs true label (sample-wise)")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(save_dir, "km_02_pred_vs_actual.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Plot saved: km_02_pred_vs_actual.png")


def plot_confusion_matrix(cm: np.ndarray, save_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABEL_MAP.keys(),
                yticklabels=LABEL_MAP.keys(), ax=ax)
    ax.set_xlabel("Predicted (remapped K-Means)")
    ax.set_ylabel("True")
    ax.set_title("K-Means — Confusion Matrix (after remapping)")
    fig.tight_layout()
    path = os.path.join(save_dir, "km_03_confusion_matrix.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Plot saved: km_03_confusion_matrix.png")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def save_results(eval_res: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "05_kmeans_results.txt")

    with open(path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("MODULE 5 — K-MEANS CLUSTERING: RESULTS\n")
        f.write("=" * 60 + "\n\n")

        f.write("SETUP\n")
        f.write("-" * 40 + "\n")
        f.write(f"  n_clusters    : {N_CLUSTERS}\n")
        f.write(f"  Initialisation: k-means++ (n_init=10)\n")
        f.write(f"  Preprocessing : StandardScaler\n\n")

        f.write("METRICS\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Naive match rate (no label remapping) : "
                f"{eval_res['naive_acc']:.3f}\n")
        f.write(f"  Accuracy after majority-vote remapping: "
                f"{eval_res['mapped_acc']:.3f}\n")
        f.write(f"  Adjusted Rand Index (ARI)             : "
                f"{eval_res['ari']:.3f}\n")
        f.write(f"  Normalised Mutual Info (NMI)          : "
                f"{eval_res['nmi']:.3f}\n\n")

        f.write("INTERPRETATION\n")
        f.write("-" * 40 + "\n")
        f.write("  Naive match rate is low because K-Means cluster IDs are\n")
        f.write("  arbitrary — cluster 0 may correspond to HCP, not FCC.\n")
        f.write("  After remapping each cluster to its dominant true label,\n")
        f.write("  the effective accuracy reflects genuine structure recovery.\n\n")
        f.write("  ARI = 1.0  → perfect agreement with true labels.\n")
        f.write("  ARI = 0.0  → random assignment (no better than chance).\n")
        f.write("  NMI = 1.0  → cluster assignments share all information\n")
        f.write("               with the true labels.\n\n")
        f.write("  K-Means assumes spherical, equally-sized clusters.\n")
        f.write("  Crystal-structure clusters in Steinhardt parameter space\n")
        f.write("  are approximately convex, so K-Means performs reasonably\n")
        f.write("  well here — but non-spherical clusters would favour DBSCAN\n")
        f.write("  or Gaussian Mixture Models.\n\n")

        f.write("COMPARISON WITH SUPERVISED RESULTS\n")
        f.write("-" * 40 + "\n")
        f.write("  Supervised classifiers (Module 3 & 4) use labels during\n")
        f.write("  training and typically achieve higher accuracy.  K-Means\n")
        f.write("  uses NO labels — any recovered structure is purely from\n")
        f.write("  the geometry of the feature space.  The gap between\n")
        f.write("  supervised and unsupervised accuracy quantifies how much\n")
        f.write("  information the labels add beyond the raw features.\n")

        f.write("\nPLOTS SAVED\n")
        f.write("-" * 40 + "\n")
        f.write("  results/plots/km_01_clusters_vs_truth.png\n")
        f.write("  results/plots/km_02_pred_vs_actual.png\n")
        f.write("  results/plots/km_03_confusion_matrix.png\n")

    print(f"\nResults saved to {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs(PLOTS_DIR, exist_ok=True)

    features, labels, ilabels = load_and_prepare(DATA_PATH)

    cluster_labels, kmeans_model, _ = run_kmeans(features)
    eval_res = evaluate(cluster_labels, ilabels)

    plot_clusters_vs_truth(features, cluster_labels, ilabels,
                           col_x="q4", col_y="q8", save_dir=PLOTS_DIR)
    plot_pred_vs_actual(cluster_labels, ilabels, PLOTS_DIR)
    plot_confusion_matrix(eval_res["cm"], PLOTS_DIR)

    save_results(eval_res, RESULTS_DIR)
