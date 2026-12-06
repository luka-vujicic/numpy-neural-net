"""
Experiments on scikit-learn's handwritten digits (8x8 images, 10 classes, 1797 samples).
Writes figures and docs/results.md.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from npnet import MLP, SGD, Adam, Momentum, fit  # noqa: E402
from npnet.functions import one_hot  # noqa: E402

DOCS = ROOT / "docs"
results = []


def data(seed=0):
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=seed)
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def acc(model, X, y):
    return float(np.mean(model.predict(X) == y))


def exp_initialisation(X_tr, y_tr, X_va, y_va):
    """Deep (5 hidden layers) ReLU and sigmoid nets with three weight initialisations."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    lines = []
    for ax, act in zip(axes, ["relu", "sigmoid"]):
        for init in ["normal", "xavier", "he"]:
            m = MLP(64, [64] * 5, 10, activation=act, init=init, seed=0)
            h = fit(m, SGD(0.05), X_tr, y_tr, X_va, y_va, epochs=60, batch_size=32)
            ax.plot(h["val_acc"], label=init)
            lines.append(f"| {act} | {init} | {h['val_acc'][-1]:.3f} |")
        ax.set(title=f"5 hidden {act} layers, SGD", xlabel="epoch")
        ax.legend(title="init")
    axes[0].set_ylabel("validation accuracy")
    fig.tight_layout()
    fig.savefig(DOCS / "initialisation.png", dpi=130)
    results.append("## Weight initialisation (5 hidden layers x 64, SGD lr 0.05, 60 epochs)\n\n"
                   "| activation | init | val accuracy |\n|---|---|---:|\n" + "\n".join(lines))


def exp_optimisers(X_tr, y_tr, X_va, y_va):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    lines = []
    for name, opt in [("SGD lr=0.05", SGD(0.05)), ("Momentum lr=0.05", Momentum(0.05)), ("Adam lr=1e-3", Adam(1e-3))]:
        m = MLP(64, [128, 64], 10, activation="relu", init="he", seed=0)
        h = fit(m, opt, X_tr, y_tr, X_va, y_va, epochs=40, batch_size=32)
        ax.plot(h["val_loss"], label=name)
        best = int(np.argmin(h["val_loss"]))
        lines.append(f"| {name} | {best + 1} | {h['val_loss'][best]:.3f} | {h['val_acc'][best]:.3f} |")
    ax.set(xlabel="epoch", ylabel="validation loss", yscale="log", title="Optimisers (ReLU 128-64)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(DOCS / "optimisers.png", dpi=130)
    results.append("## Optimisers (ReLU 128-64, batch 32)\n\n| optimiser | best epoch | val loss | val accuracy |\n"
                   "|---|---:|---:|---:|\n" + "\n".join(lines))


def exp_gradient_noise(X_tr, y_tr):
    """How far is a mini-batch gradient from the full-batch gradient? (expect ~ 1/sqrt(B))"""
    m = MLP(64, [64, 64], 10, activation="relu", init="he", seed=0)
    fit(m, SGD(0.05), X_tr, y_tr, epochs=3, batch_size=32)       # move away from the random init first
    Y = one_hot(y_tr, 10)
    flat = lambda g: np.concatenate([x.ravel() for x in g])
    p, c = m.forward(X_tr)
    g_full = flat(m.backward(p, Y, c))
    rng = np.random.default_rng(0)
    sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    err, cos = [], []
    for b in sizes:
        e, cs = [], []
        for _ in range(200):
            idx = rng.choice(len(X_tr), b, replace=False)
            p, c = m.forward(X_tr[idx])
            g = flat(m.backward(p, Y[idx], c))
            e.append(np.linalg.norm(g - g_full) / np.linalg.norm(g_full))
            cs.append(g @ g_full / (np.linalg.norm(g) * np.linalg.norm(g_full)))
        err.append(np.mean(e))
        cos.append(np.mean(cs))
    slope = np.polyfit(np.log(sizes[:6]), np.log(err[:6]), 1)[0]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].loglog(sizes, err, "o-", label="measured")
    ax[0].loglog(sizes, err[0] / np.sqrt(sizes), "k--", label=r"$\propto 1/\sqrt{B}$")
    ax[0].set(xlabel="batch size B", ylabel="relative gradient error", title=f"Mini-batch gradient error (slope {slope:.2f})")
    ax[0].legend()
    ax[1].semilogx(sizes, cos, "o-")
    ax[1].set(xlabel="batch size B", ylabel="cosine similarity", title="Direction vs. full-batch gradient", ylim=(0, 1.05))
    fig.tight_layout()
    fig.savefig(DOCS / "gradient_noise.png", dpi=130)
    results.append(f"## Mini-batch gradient noise\n\nLog-log slope of relative error vs. batch size for B ≤ 32: "
                   f"**{slope:.2f}** (theory for independent samples: −0.5). Cosine similarity rises from "
                   f"{cos[0]:.2f} at B=1 to {cos[-1]:.2f} at B=256.")


def exp_final(X_tr, y_tr, X_va, y_va, X_te, y_te):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier

    m = MLP(64, [128, 64], 10, activation="relu", init="he", l2=1e-4, seed=0)
    h = fit(m, Adam(1e-3), X_tr, y_tr, X_va, y_va, epochs=300, batch_size=32, patience=20)
    ours = acc(m, X_te, y_te)
    sk = MLPClassifier((128, 64), alpha=1e-4, max_iter=300, early_stopping=True, random_state=0).fit(
        np.vstack([X_tr, X_va]), np.concatenate([y_tr, y_va]))
    lr = LogisticRegression(max_iter=2000).fit(np.vstack([X_tr, X_va]), np.concatenate([y_tr, y_va]))
    results.append(
        "## Final model on the held-out test set (360 images)\n\n| model | test accuracy |\n|---|---:|\n"
        f"| **this library**: ReLU 128-64, He init, Adam, L2, early stopping (stopped at epoch {len(h['val_loss'])}) | **{ours:.3f}** |\n"
        f"| scikit-learn MLPClassifier, same architecture | {sk.score(X_te, y_te):.3f} |\n"
        f"| logistic regression baseline | {lr.score(X_te, y_te):.3f} |")
    # confusion-style figure of mistakes
    wrong = np.flatnonzero(m.predict(X_te) != y_te)[:12]
    fig, axes = plt.subplots(1, max(len(wrong), 1), figsize=(1.2 * max(len(wrong), 1), 1.6))
    for ax, i in zip(np.atleast_1d(axes), wrong):
        ax.imshow(X_te[i].reshape(8, 8), cmap="gray_r")
        ax.set_title(f"{y_te[i]}→{m.predict(X_te[i:i + 1])[0]}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Test images the network gets wrong (true → predicted)", fontsize=9)
    fig.tight_layout()
    fig.savefig(DOCS / "mistakes.png", dpi=130)


def main():
    np.seterr(over="ignore", invalid="ignore")   # the ReLU + N(0,1) run diverges on purpose
    X_tr, y_tr, X_va, y_va, X_te, y_te = data()
    exp_initialisation(X_tr, y_tr, X_va, y_va)
    exp_optimisers(X_tr, y_tr, X_va, y_va)
    exp_gradient_noise(X_tr, y_tr)
    exp_final(X_tr, y_tr, X_va, y_va, X_te, y_te)
    text = "Dataset: scikit-learn digits, split 64 % train / 16 % validation / 20 % test (stratified, seed 0).\n\n" + "\n\n".join(results) + "\n"
    (DOCS / "results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
