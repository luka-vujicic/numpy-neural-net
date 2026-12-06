"""Mini-batch training loop with validation tracking and early stopping."""

import time

import numpy as np

from .functions import one_hot


def accuracy(model, X, y):
    return float(np.mean(model.predict(X) == y))


def fit(model, optimizer, X, y, X_val=None, y_val=None, epochs=100, batch_size=32, patience=None, seed=0):
    """
    Trains in place. Returns a history dict with per-epoch train/val loss and accuracy.
    With `patience`, stops when validation loss hasn't improved for that many epochs
    and restores the best weights.
    """
    rng = np.random.default_rng(seed)
    n_classes = model.b[-1].shape[1]
    Y = one_hot(y, n_classes)
    Yv = one_hot(y_val, n_classes) if y_val is not None else None
    hist = {k: [] for k in ("loss", "acc", "val_loss", "val_acc", "time")}
    best, best_params, waited, t0 = np.inf, None, 0, time.perf_counter()

    for _ in range(epochs):
        order = rng.permutation(len(X))
        for s in range(0, len(X), batch_size):
            idx = order[s:s + batch_size]
            probs, cache = model.forward(X[idx])
            optimizer.step(model.params, model.backward(probs, Y[idx], cache))

        hist["loss"].append(model.loss(model.predict_proba(X), Y))
        hist["acc"].append(accuracy(model, X, y))
        hist["time"].append(time.perf_counter() - t0)
        if X_val is not None:
            vl = model.loss(model.predict_proba(X_val), Yv)
            hist["val_loss"].append(vl)
            hist["val_acc"].append(accuracy(model, X_val, y_val))
            if patience is not None:
                if vl < best - 1e-6:
                    best, waited = vl, 0
                    best_params = [p.copy() for p in model.params]
                else:
                    waited += 1
                    if waited >= patience:
                        break
    if best_params is not None:
        for p, b in zip(model.params, best_params):
            p[...] = b
    return hist
