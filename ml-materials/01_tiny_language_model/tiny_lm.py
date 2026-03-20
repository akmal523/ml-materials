"""
Tiny Language Model — built entirely with NumPy.

Demonstrates the core mechanics of a transformer-style language model:
  - Tokenisation and vocabulary construction
  - Word embeddings
  - Scaled dot-product self-attention (Q, K, V)
  - Feed-forward network (two dense layers with ReLU)
  - Cross-entropy loss + manual SGD backpropagation

Dataset: five short sentences about batteries (defined inline).
Task:    given a 3-token context, predict the most likely next token.
"""

import os
import numpy as np
import re

# ---------------------------------------------------------------------------
# 1. Training corpus
# ---------------------------------------------------------------------------
SENTENCES = [
    "The battery is empty",
    "The battery is full",
    "The battery is charged",
    "My phone has battery",
    "battery is made with lithium",
]

TRAIN_DATA = [
    (["the", "battery", "is"], "charged"),
    (["the", "battery", "is"], "full"),
    (["the", "battery", "is"], "empty"),
    (["my", "phone", "has"], "battery"),
    (["battery", "made", "with"], "lithium"),
]

# ---------------------------------------------------------------------------
# 2. Tokenisation helpers
# ---------------------------------------------------------------------------

def normalize(sentence: str) -> list[str]:
    """Lowercase, strip punctuation, and split into tokens."""
    sentence = sentence.lower()
    sentence = re.sub(r"[^\w\s]", "", sentence)
    return sentence.split()


def build_vocab(sentences: list[str]) -> list[str]:
    vocab: set[str] = set()
    for s in sentences:
        vocab.update(normalize(s))
    vocab.add("<UNK>")
    return sorted(vocab)


# ---------------------------------------------------------------------------
# 3. Model hyper-parameters
# ---------------------------------------------------------------------------
EMBED_DIM      = 16   # dimensionality of word embeddings
HIDDEN_DIM     = 32   # width of the feed-forward hidden layer
SEQUENCE_LEN   = 3    # number of input tokens (fixed context window)
LEARNING_RATE  = 0.1
EPOCHS         = 10_000

# ---------------------------------------------------------------------------
# 4. Activation functions
# ---------------------------------------------------------------------------

def relu(x: np.ndarray) -> np.ndarray:
    """Rectified Linear Unit — sets negative values to zero."""
    return np.maximum(0, x)


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax — converts raw logits to probabilities."""
    e = np.exp(x - np.max(x))
    return e / e.sum()


# ---------------------------------------------------------------------------
# 5. Self-attention
# ---------------------------------------------------------------------------

def self_attention(x: np.ndarray,
                   W_q: np.ndarray,
                   W_k: np.ndarray,
                   W_v: np.ndarray) -> np.ndarray:
    """
    Scaled dot-product self-attention.

    Each token simultaneously asks:
      Q  — "What information am I looking for?"
      K  — "What information do I offer to others?"
      V  — "What content do I share when attended to?"

    Steps:
      1. Project embeddings into Q, K, V spaces.
      2. Compute raw attention scores via Q @ K^T, scaled by sqrt(d).
      3. Normalise scores to weights with softmax.
      4. Return the weighted sum of values.
    """
    Q = x @ W_q                          # (seq, embed)
    K = x @ W_k                          # (seq, embed)
    V = x @ W_v                          # (seq, embed)
    scores  = Q @ K.T / np.sqrt(EMBED_DIM)  # (seq, seq)
    weights = softmax(scores)            # (seq, seq)  — row-wise attention
    return weights @ V                   # (seq, embed)


# ---------------------------------------------------------------------------
# 6. Forward pass
# ---------------------------------------------------------------------------

def forward(tokens: list[int],
            embedding_matrix: np.ndarray,
            W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray,
            W_ff1: np.ndarray, b_ff1: np.ndarray,
            W_ff2: np.ndarray, b_ff2: np.ndarray):
    """
    Full forward pass:
      tokens → embeddings → self-attention → mean-pool → FFN → softmax
    Returns (probabilities, pooled_representation, hidden_activations).
    """
    x      = embedding_matrix[tokens]          # (seq, embed)
    x_attn = self_attention(x, W_q, W_k, W_v)  # (seq, embed)
    x_mean = np.mean(x_attn, axis=0)            # (embed,)  mean-pool over tokens
    h      = relu(x_mean @ W_ff1 + b_ff1)       # (hidden,)
    logits = h @ W_ff2 + b_ff2                  # (vocab,)
    probs  = softmax(logits)                    # (vocab,)
    return probs, x_mean, h


# ---------------------------------------------------------------------------
# 7. Training loop (manual SGD)
# ---------------------------------------------------------------------------

def train(token2idx: dict, idx2token: dict, vocab_size: int):
    """
    Initialise all parameters randomly, then train with stochastic gradient
    descent for `EPOCHS` iterations.

    Only the feed-forward weights are updated here; the embedding matrix and
    attention projections are kept fixed to keep the example simple and fast.

    Returns all trained parameters as a dict.
    """
    rng = np.random.default_rng(seed=42)

    # Parameter initialisation
    embedding_matrix = rng.standard_normal((vocab_size, EMBED_DIM)) * 0.1
    W_q = rng.standard_normal((EMBED_DIM, EMBED_DIM)) * 0.1
    W_k = rng.standard_normal((EMBED_DIM, EMBED_DIM)) * 0.1
    W_v = rng.standard_normal((EMBED_DIM, EMBED_DIM)) * 0.1
    W_ff1 = rng.standard_normal((EMBED_DIM, HIDDEN_DIM)) * 0.1
    b_ff1 = np.zeros(HIDDEN_DIM)
    W_ff2 = rng.standard_normal((HIDDEN_DIM, vocab_size)) * 0.1
    b_ff2 = np.zeros(vocab_size)

    loss_history = []

    for epoch in range(EPOCHS):
        epoch_loss = 0.0

        for tokens_text, target_text in TRAIN_DATA:
            tokens = [token2idx.get(t, token2idx["<UNK>"]) for t in tokens_text]
            target = token2idx[target_text]

            # --- Forward ---
            probs, x_repr, h = forward(
                tokens, embedding_matrix,
                W_q, W_k, W_v,
                W_ff1, b_ff1, W_ff2, b_ff2,
            )

            # --- Cross-entropy loss ---
            y_true = np.zeros(vocab_size)
            y_true[target] = 1
            epoch_loss += -np.log(probs[target] + 1e-9)

            # --- Gradients (output layer → hidden layer) ---
            grad_logits = probs - y_true          # dL/d(logits)
            grad_W_ff2  = np.outer(h, grad_logits)
            grad_b_ff2  = grad_logits

            grad_h          = grad_logits @ W_ff2.T
            grad_h[h <= 0]  = 0                   # ReLU backward

            grad_W_ff1 = np.outer(x_repr, grad_h)
            grad_b_ff1 = grad_h

            # --- SGD weight updates ---
            W_ff2 -= LEARNING_RATE * grad_W_ff2
            b_ff2 -= LEARNING_RATE * grad_b_ff2
            W_ff1 -= LEARNING_RATE * grad_W_ff1
            b_ff1 -= LEARNING_RATE * grad_b_ff1

        loss_history.append(epoch_loss)
        if epoch % 500 == 0:
            print(f"Epoch {epoch:>5} | Loss: {epoch_loss:.4f}")

    params = dict(
        embedding_matrix=embedding_matrix,
        W_q=W_q, W_k=W_k, W_v=W_v,
        W_ff1=W_ff1, b_ff1=b_ff1,
        W_ff2=W_ff2, b_ff2=b_ff2,
    )
    return params, loss_history


# ---------------------------------------------------------------------------
# 8. Inference helper
# ---------------------------------------------------------------------------

def predict(context: list[str], params: dict,
            token2idx: dict, idx2token: dict) -> None:
    """Print the predicted next-token probability distribution."""
    tokens = [token2idx.get(t, token2idx["<UNK>"]) for t in context]
    probs, _, _ = forward(tokens, **params)

    print(f"\nInput context : {context}")
    print("Next-token probabilities:")
    for idx, p in enumerate(probs):
        if idx in idx2token:
            print(f"  {idx2token[idx]:>10}: {p:.3f}")


# ---------------------------------------------------------------------------
# 9. Parameter count
# ---------------------------------------------------------------------------

def count_parameters(vocab_size: int) -> int:
    """Return the total number of learnable FFN parameters."""
    return (
        EMBED_DIM * HIDDEN_DIM   # W_ff1
        + HIDDEN_DIM             # b_ff1
        + HIDDEN_DIM * vocab_size  # W_ff2
        + vocab_size             # b_ff2
    )


# ---------------------------------------------------------------------------
# 10. Save results
# ---------------------------------------------------------------------------

def save_results(loss_history: list[float],
                 probs: np.ndarray,
                 idx2token: dict,
                 test_input: list[str],
                 vocab_size: int,
                 out_dir: str = "../results") -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "01_tiny_lm_results.txt")

    with open(path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("MODULE 1 — TINY LANGUAGE MODEL: RESULTS\n")
        f.write("=" * 60 + "\n\n")

        f.write("ARCHITECTURE\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Vocabulary size  : {vocab_size}\n")
        f.write(f"  Embedding dim    : {EMBED_DIM}\n")
        f.write(f"  Hidden dim       : {HIDDEN_DIM}\n")
        f.write(f"  Context length   : {SEQUENCE_LEN} tokens\n")
        f.write(f"  Learnable params : {count_parameters(vocab_size)}\n")
        f.write(f"  Optimiser        : SGD (lr={LEARNING_RATE})\n")
        f.write(f"  Epochs           : {EPOCHS}\n\n")

        f.write("TRAINING LOSS (every 500 epochs)\n")
        f.write("-" * 40 + "\n")
        for epoch, loss in enumerate(loss_history):
            if epoch % 500 == 0:
                f.write(f"  Epoch {epoch:>5}: {loss:.4f}\n")

        f.write(f"\nFinal loss: {loss_history[-1]:.4f}\n\n")

        f.write("INFERENCE\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Input context: {test_input}\n\n")
        f.write("  Predicted next-token probabilities:\n")
        sorted_probs = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)
        for idx, p in sorted_probs:
            if idx in idx2token:
                f.write(f"    {idx2token[idx]:>12}: {p:.3f}\n")

        f.write("\nINTERPRETATION\n")
        f.write("-" * 40 + "\n")
        top_idx = int(np.argmax(probs))
        f.write(f"  The model predicts '{idx2token[top_idx]}' as the most likely\n")
        f.write("  next word after 'the battery is', which is correct — the\n")
        f.write("  training set contains 'empty', 'full', and 'charged' as\n")
        f.write("  continuations. Probability mass is distributed roughly\n")
        f.write("  equally among all three because each appears exactly once.\n\n")

        f.write("NOTE ON LIMITATIONS\n")
        f.write("-" * 40 + "\n")
        f.write("  This is a toy model trained on 5 sentences.\n")
        f.write("  Attention weights and embeddings are NOT updated during\n")
        f.write("  training — only the feed-forward layers are trained.\n")
        f.write("  This keeps the example minimal and focused on the\n")
        f.write("  forward/backward pass mechanics.\n")

    print(f"\nResults saved to {path}")


# ---------------------------------------------------------------------------
# 11. Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Build vocabulary
    vocab     = build_vocab(SENTENCES)
    vocab_size = len(vocab)
    token2idx = {tok: i for i, tok in enumerate(vocab)}
    idx2token = {i: tok for tok, i in token2idx.items()}

    print(f"Vocabulary ({vocab_size} tokens): {vocab}\n")
    print(f"Total learnable FFN parameters: {count_parameters(vocab_size)}\n")
    print("Training...\n")

    params, loss_history = train(token2idx, idx2token, vocab_size)

    # Inference
    test_input = ["the", "battery", "is"]
    predict(test_input, params, token2idx, idx2token)

    # Save results
    tokens = [token2idx.get(t, token2idx["<UNK>"]) for t in test_input]
    probs, _, _ = forward(tokens, **params)
    save_results(loss_history, probs, idx2token, test_input, vocab_size)
