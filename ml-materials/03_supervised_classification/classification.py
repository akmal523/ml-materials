"""
Supervised Learning — Crystal Structure Classification.

Two classifiers are trained to distinguish FCC / BCC / HCP crystal structures
using Steinhardt bond-orientational order parameters (q2–q8).

Steinhardt parameters encode the local atomic environment via spherical
harmonics.  They are rotationally and translationally invariant, making them
ideal fingerprints for crystal-structure identification.

Models:
  1. Logistic Regression  — linear decision boundary, fast, interpretable.
  2. Decision Tree        — non-linear boundary, rule-extractable.

Dataset: structure_data.csv
  Columns: q2, q4, q5, q6, q8 (features) + label (fcc / bcc / hcp)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay,
)

DATA_PATH   = "../data/structure_data.csv"
RESULTS_DIR = "../results"
PLOTS_DIR   = os.path.join(RESULTS_DIR, "plots")

LABEL_MAP   = {"fcc": 0, "bcc": 1, "hcp": 2}
INV_LABEL   = {v: k for k, v in LABEL_MAP.items()}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_and_prepare(path: str):
    df = pd.read_csv(path, index_col=0).dropna()

    # Encode string labels to integers
    df["ilabel"] = df["label"].map(LABEL_MAP)
    df_feat = df.drop(columns=["label", "ilabel"])
    y = df["ilabel"]

    print(f"Loaded {path!r}  —  shape: {df.shape}")
    print(f"Class distribution:\n{df['label'].value_counts().to_string()}\n")
    return df_feat, y


def scale_and_split(X: pd.DataFrame, y: pd.Series,
                    test_size: float = 0.2, seed: int = 42):
    """
    StandardScaler: z = (x - mean) / std
    Fit on training data only; transform both splits with the same scaler
    to avoid data leakage.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y)

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test, scaler


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def train_logistic_regression(X_train, y_train) -> LogisticRegression:
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


def train_decision_tree(X_train, y_train,
                        max_depth: int = 5) -> DecisionTreeClassifier:
    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    clf.fit(X_train, y_train)
    return clf


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate(model, X_test, y_test, label: str) -> dict:
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred,
                                   target_names=list(LABEL_MAP.keys()))
    cm     = confusion_matrix(y_test, y_pred)
    cv     = cross_val_score(model, X_test, y_test, cv=5)

    print(f"\n{'='*50}")
    print(f"{label}")
    print(f"{'='*50}")
    print(f"Test accuracy : {acc:.4f}")
    print(f"CV scores     : {cv.round(3)}  (mean={cv.mean():.3f})")
    print(f"\nClassification report:\n{report}")

    return {"accuracy": acc, "cv_scores": cv, "cm": cm,
            "y_pred": y_pred, "report": report}


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_confusion_matrix(cm: np.ndarray, title: str,
                          filename: str, save_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=list(LABEL_MAP.keys()))
    disp.plot(cmap="Blues", ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, filename), dpi=150)
    plt.close(fig)


def plot_decision_boundary_2d(model, X: np.ndarray, y: np.ndarray,
                              feature_names: list[str],
                              title: str, filename: str,
                              save_dir: str) -> None:
    """
    Visualise a 2-D decision boundary by evaluating the model on a fine grid.
    Uses only the first two features for the plot.
    """
    colors      = ["#FFAAAA", "#AAFFAA", "#AAAAFF"]
    markers     = ["o", "s", "^"]
    class_names = list(LABEL_MAP.keys())

    h     = 0.05
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    # Predict over grid (feed zeros for features beyond the first two)
    n_features = X.shape[1]
    grid = np.c_[xx.ravel(), yy.ravel(),
                 np.zeros((xx.ravel().shape[0], n_features - 2))]
    Z = model.predict(grid).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.contourf(xx, yy, Z, cmap=ListedColormap(colors[:3]), alpha=0.35)
    for idx, cls in enumerate(sorted(np.unique(y))):
        mask = y == cls
        ax.scatter(X[mask, 0], X[mask, 1],
                   label=class_names[cls],
                   edgecolors="k", linewidths=0.4,
                   marker=markers[idx % len(markers)],
                   s=25, alpha=0.7)
    ax.set_xlabel(feature_names[0])
    ax.set_ylabel(feature_names[1])
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, filename), dpi=150)
    plt.close(fig)
    print(f"Plot saved: {filename}")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def save_results(lr_res: dict, dt_res: dict,
                 dt_rules: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "03_classification_results.txt")

    with open(path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("MODULE 3 — SUPERVISED CLASSIFICATION: RESULTS\n")
        f.write("=" * 60 + "\n\n")

        f.write("DATASET\n")
        f.write("-" * 40 + "\n")
        f.write("  Crystal structures: FCC, BCC, HCP\n")
        f.write("  Features: Steinhardt bond-orientational order parameters\n")
        f.write("    q2, q4, q5, q6, q8\n")
        f.write("  These spherical-harmonic-based descriptors are rotationally\n")
        f.write("  and translationally invariant — ideal for structure ID.\n\n")

        f.write("PREPROCESSING\n")
        f.write("-" * 40 + "\n")
        f.write("  StandardScaler applied (fit on train, transform on both).\n")
        f.write("  Train/test split: 80% / 20%, stratified by class.\n\n")

        for label, res in [("LOGISTIC REGRESSION", lr_res),
                            ("DECISION TREE (max_depth=5)", dt_res)]:
            f.write(f"{label}\n")
            f.write("-" * 40 + "\n")
            f.write(f"  Test accuracy : {res['accuracy']:.4f}\n")
            cv = res["cv_scores"]
            f.write(f"  CV scores     : {cv.round(3)}  (mean={cv.mean():.3f})\n")
            f.write(f"\n{res['report']}\n")

        f.write("DECISION TREE — EXTRACTED RULES (first 15 lines)\n")
        f.write("-" * 40 + "\n")
        for line in dt_rules.split("\n")[:15]:
            f.write(f"  {line}\n")
        f.write("  ...\n\n")

        f.write("COMPARISON AND INTERPRETATION\n")
        f.write("-" * 40 + "\n")
        f.write("  Logistic Regression draws a linear decision boundary in\n")
        f.write("  feature space. Because crystal structures differ primarily\n")
        f.write("  in rotationally-invariant Steinhardt parameters, a linear\n")
        f.write("  boundary can already achieve high accuracy.\n\n")
        f.write("  The Decision Tree creates hierarchical IF-THEN rules and\n")
        f.write("  can capture non-linear boundaries. With a shallow depth it\n")
        f.write("  is also interpretable: each split corresponds to a physical\n")
        f.write("  threshold on one Steinhardt parameter.\n\n")
        f.write("  Cross-validation variance indicates model stability.\n")
        f.write("  High variance across folds → instability / overfitting.\n")

        f.write("\nPLOTS SAVED\n")
        f.write("-" * 40 + "\n")
        f.write("  results/plots/clf_01_logistic_cm.png\n")
        f.write("  results/plots/clf_02_tree_cm.png\n")
        f.write("  results/plots/clf_03_logistic_boundary.png\n")
        f.write("  results/plots/clf_04_tree_boundary.png\n")

    print(f"\nResults saved to {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # --- Data ---
    X_df, y = load_and_prepare(DATA_PATH)
    # Drop low-information Steinhardt orders for logistic regression
    X_lr    = X_df.drop(columns=["q4", "q5", "q8"], errors="ignore")
    feature_names_lr = list(X_lr.columns)

    X_train_lr, X_test_lr, y_train, y_test, _ = scale_and_split(X_lr, y)

    # --- Logistic Regression ---
    lr_model = train_logistic_regression(X_train_lr, y_train)
    lr_res   = evaluate(lr_model, X_test_lr, y_test, "Logistic Regression")

    plot_confusion_matrix(lr_res["cm"],
                          "Logistic Regression — Confusion Matrix",
                          "clf_01_logistic_cm.png", PLOTS_DIR)
    plot_decision_boundary_2d(
        lr_model, X_train_lr, y_train.values,
        feature_names_lr,
        "Logistic Regression — Decision Boundary (q2 vs q6)",
        "clf_03_logistic_boundary.png", PLOTS_DIR,
    )

    # --- Decision Tree (all features) ---
    X_train_dt, X_test_dt, y_train_dt, y_test_dt, _ = scale_and_split(X_df, y)
    dt_model = train_decision_tree(X_train_dt, y_train_dt)
    dt_res   = evaluate(dt_model, X_test_dt, y_test_dt, "Decision Tree")

    dt_rules = export_text(dt_model,
                           feature_names=list(X_df.columns))

    plot_confusion_matrix(dt_res["cm"],
                          "Decision Tree — Confusion Matrix",
                          "clf_02_tree_cm.png", PLOTS_DIR)
    plot_decision_boundary_2d(
        dt_model, X_train_dt, y_train_dt.values,
        list(X_df.columns),
        "Decision Tree — Decision Boundary (q2 vs q4)",
        "clf_04_tree_boundary.png", PLOTS_DIR,
    )

    # --- Save ---
    save_results(lr_res, dt_res, dt_rules, RESULTS_DIR)
