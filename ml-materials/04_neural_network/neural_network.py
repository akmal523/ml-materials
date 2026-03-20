"""
Deep Learning — Neural Network Classifier (Keras / TensorFlow).

A feedforward neural network (MLP) is trained to classify crystal structures
(FCC / BCC / HCP) from Steinhardt bond-orientational order parameters.

Architecture:
  Input → Dense(64, ReLU) → Dense(32, ReLU) → Dense(3, Softmax)

Key concepts demonstrated:
  - Label encoding + one-hot encoding (to_categorical)
  - StandardScaler normalisation
  - Cross-entropy loss + Adam optimiser
  - Training history (accuracy / loss curves)
  - Confusion matrix evaluation

Dataset: structure_data.csv

Note on Active Learning (theory):
  Active learning is a paradigm where the model selects the most informative
  unlabelled samples to be labelled next.  It is particularly useful when
  labelling is expensive (e.g., DFT calculations or experiments).
  Workflow:
    1. Train on a small labelled seed set.
    2. Query the unlabelled pool using an uncertainty criterion
       (e.g., entropy of the predicted probability distribution).
    3. Label the selected samples and add them to the training set.
    4. Retrain and repeat until a performance threshold is reached.
  This module demonstrates step 1; uncertainty sampling would extend it.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # suppress TF info messages

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

DATA_PATH   = "../data/structure_data.csv"
RESULTS_DIR = "../results"
PLOTS_DIR   = os.path.join(RESULTS_DIR, "plots")

EPOCHS     = 30
BATCH_SIZE = 16
SEED       = 42


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_and_prepare(path: str):
    df = pd.read_csv(path, index_col=0).dropna()
    X  = df.drop(columns=["label"])
    y  = df["label"]

    le          = LabelEncoder()
    y_encoded   = le.fit_transform(y)
    y_cat       = to_categorical(y_encoded)

    scaler      = StandardScaler()
    X_scaled    = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_cat, test_size=0.2, random_state=SEED)

    print(f"Loaded {path!r}  —  shape: {df.shape}")
    print(f"Classes: {le.classes_}")
    print(f"Train: {X_train.shape}  |  Test: {X_test.shape}\n")

    return X_train, X_test, y_train, y_test, le, X.shape[1], y_cat.shape[1]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_model(n_features: int, n_classes: int) -> Sequential:
    """
    Sequential MLP:
      Dense(64, ReLU)  — first hidden layer, 64 neurons
      Dense(32, ReLU)  — second hidden layer, 32 neurons
      Dense(n, Softmax)— output layer, one neuron per class

    ReLU: f(x) = max(0, x)  — introduces non-linearity, avoids vanishing grad.
    Softmax: converts logits to probabilities summing to 1.
    Adam: adaptive learning-rate optimiser, typically converges faster than SGD.
    """
    model = Sequential([
        Dense(64, activation="relu", input_shape=(n_features,)),
        Dense(32, activation="relu"),
        Dense(n_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
    return model


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def train(model: Sequential,
          X_train, y_train, X_test, y_test):
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
    )
    return history


def evaluate(model: Sequential,
             X_test, y_test, le: LabelEncoder) -> dict:
    y_pred_prob   = model.predict(X_test, verbose=0)
    y_pred_cls    = np.argmax(y_pred_prob, axis=1)
    y_test_cls    = np.argmax(y_test,      axis=1)

    acc    = accuracy_score(y_test_cls, y_pred_cls)
    cm     = confusion_matrix(y_test_cls, y_pred_cls)
    report = classification_report(y_test_cls, y_pred_cls,
                                   target_names=le.classes_)
    print(f"\nTest accuracy: {acc:.4f}")
    print(f"\nClassification report:\n{report}")

    return {"accuracy": acc, "cm": cm, "report": report}


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_history(history, save_dir: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    for ax, metric, title in zip(
        axes,
        [("accuracy", "val_accuracy"), ("loss", "val_loss")],
        ["Accuracy", "Loss"],
    ):
        ax.plot(history.history[metric[0]], label="Train")
        ax.plot(history.history[metric[1]], label="Validation")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "nn_01_training_history.png"), dpi=150)
    plt.close(fig)
    print("Plot saved: nn_01_training_history.png")


def plot_confusion_matrix(cm: np.ndarray, classes, save_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Neural Network — Confusion Matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "nn_02_confusion_matrix.png"), dpi=150)
    plt.close(fig)
    print("Plot saved: nn_02_confusion_matrix.png")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def save_results(history, eval_res: dict,
                 n_features: int, n_classes: int,
                 out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "04_neural_network_results.txt")

    final_train_acc = history.history["accuracy"][-1]
    final_val_acc   = history.history["val_accuracy"][-1]
    final_val_loss  = history.history["val_loss"][-1]

    with open(path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("MODULE 4 — NEURAL NETWORK CLASSIFIER: RESULTS\n")
        f.write("=" * 60 + "\n\n")

        f.write("ARCHITECTURE\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Input features : {n_features}\n")
        f.write(f"  Hidden layers  : Dense(64, ReLU) → Dense(32, ReLU)\n")
        f.write(f"  Output layer   : Dense({n_classes}, Softmax)\n")
        f.write(f"  Optimiser      : Adam\n")
        f.write(f"  Loss function  : Categorical cross-entropy\n")
        f.write(f"  Epochs         : {EPOCHS}  |  Batch size: {BATCH_SIZE}\n\n")

        f.write("TRAINING SUMMARY\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Final train accuracy      : {final_train_acc:.4f}\n")
        f.write(f"  Final validation accuracy : {final_val_acc:.4f}\n")
        f.write(f"  Final validation loss     : {final_val_loss:.4f}\n\n")

        f.write("TEST SET EVALUATION\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Accuracy: {eval_res['accuracy']:.4f}\n\n")
        f.write(f"{eval_res['report']}\n")

        f.write("INTERPRETATION\n")
        f.write("-" * 40 + "\n")
        f.write("  Convergence of train and validation accuracy indicates the\n")
        f.write("  model is generalising well.  A growing gap would signal\n")
        f.write("  overfitting, which can be addressed with dropout or\n")
        f.write("  weight regularisation (L2 / L1).\n\n")
        f.write("  The confusion matrix shows which crystal structures are\n")
        f.write("  most easily confused.  HCP and FCC share some q6 values,\n")
        f.write("  so misclassification between these two is expected without\n")
        f.write("  additional Steinhardt orders.\n\n")

        f.write("NOTE ON ACTIVE LEARNING\n")
        f.write("-" * 40 + "\n")
        f.write("  This model was trained on a fully labelled dataset.\n")
        f.write("  In practice — e.g., labelling atomic structures via DFT —\n")
        f.write("  labelling is expensive.  Active learning would:\n")
        f.write("    1. Train on a small seed set.\n")
        f.write("    2. Use entropy of the softmax output to identify the most\n")
        f.write("       uncertain unlabelled samples.\n")
        f.write("    3. Label only those samples and retrain.\n")
        f.write("  This can match full-dataset accuracy with far fewer labels.\n")

        f.write("\nPLOTS SAVED\n")
        f.write("-" * 40 + "\n")
        f.write("  results/plots/nn_01_training_history.png\n")
        f.write("  results/plots/nn_02_confusion_matrix.png\n")

    print(f"\nResults saved to {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tf.random.set_seed(SEED)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test, le, n_feat, n_cls = load_and_prepare(DATA_PATH)

    model   = build_model(n_feat, n_cls)
    history = train(model, X_train, y_train, X_test, y_test)
    res     = evaluate(model, X_test, y_test, le)

    plot_history(history, PLOTS_DIR)
    plot_confusion_matrix(res["cm"], le.classes_, PLOTS_DIR)
    save_results(history, res, n_feat, n_cls, RESULTS_DIR)
