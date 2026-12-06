"""Fully connected network: hidden layers with a chosen activation, softmax output, cross-entropy loss."""

import numpy as np

from .functions import ACTIVATIONS, cross_entropy, softmax

INITS = {
    # std of the weights as a function of fan-in / fan-out
    "normal": lambda fi, fo: 1.0,                       # N(0, 1): what I started with in class
    "xavier": lambda fi, fo: np.sqrt(2.0 / (fi + fo)),  # Glorot & Bengio 2010, for tanh/sigmoid
    "he": lambda fi, fo: np.sqrt(2.0 / fi),             # He et al. 2015, for ReLU
}


class MLP:
    def __init__(self, input_dim, hidden, n_classes, activation="relu", init="he", l2=0.0, seed=0):
        rng = np.random.default_rng(seed)
        dims = [input_dim, *hidden, n_classes]
        self.W = [rng.standard_normal((a, b)) * INITS[init](a, b) for a, b in zip(dims[:-1], dims[1:])]
        self.b = [np.zeros((1, b)) for b in dims[1:]]
        self.act, self.dact = ACTIVATIONS[activation]
        self.l2 = l2

    @property
    def params(self):
        return self.W + self.b

    def forward(self, X):
        """Returns class probabilities and the cache needed for backprop."""
        cache, A = [], X
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            Z = A @ W + b
            cache.append((A, Z))
            A = softmax(Z) if k == len(self.W) - 1 else self.act(Z)
        return A, cache

    def loss(self, probs, y_onehot):
        reg = 0.5 * self.l2 * sum(float(np.sum(W ** 2)) for W in self.W)
        return cross_entropy(probs, y_onehot) + reg

    def backward(self, probs, y_onehot, cache):
        """Gradients in the same order as `params` (all W, then all b)."""
        n = len(y_onehot)
        dZ = (probs - y_onehot) / n                   # softmax + cross-entropy shortcut
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for k in range(len(self.W) - 1, -1, -1):
            A_prev, _ = cache[k]
            gW[k] = A_prev.T @ dZ + self.l2 * self.W[k]
            gb[k] = dZ.sum(axis=0, keepdims=True)
            if k > 0:
                dZ = (dZ @ self.W[k].T) * self.dact(cache[k - 1][1])
        return gW + gb

    def predict_proba(self, X):
        return self.forward(X)[0]

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


def numerical_gradient(model, X, y_onehot, eps=1e-6):
    """Central differences for every parameter - slow, only for checking backprop."""
    grads = []
    for P in model.params:
        G = np.zeros_like(P)
        it = np.nditer(P, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = P[i]
            P[i] = old + eps
            lp = model.loss(model.forward(X)[0], y_onehot)
            P[i] = old - eps
            lm = model.loss(model.forward(X)[0], y_onehot)
            P[i] = old
            G[i] = (lp - lm) / (2 * eps)
        grads.append(G)
    return grads
