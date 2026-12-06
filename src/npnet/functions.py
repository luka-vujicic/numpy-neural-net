"""Activations, softmax / cross-entropy and helpers."""

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def relu(z):
    return np.maximum(z, 0.0)


ACTIVATIONS = {
    # name: (f, f' expressed through z)
    "sigmoid": (sigmoid, lambda z: sigmoid(z) * (1 - sigmoid(z))),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "relu": (relu, lambda z: (z > 0).astype(z.dtype)),
}


def softmax(logits):
    """Row-wise softmax; subtracting the row max avoids overflow for large logits."""
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs, y_onehot, eps=1e-12):
    return float(-np.mean(np.sum(y_onehot * np.log(probs + eps), axis=1)))


def one_hot(y, n_classes):
    out = np.zeros((len(y), n_classes))
    out[np.arange(len(y)), y] = 1.0
    return out
