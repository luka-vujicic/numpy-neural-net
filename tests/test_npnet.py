import numpy as np
import pytest

from npnet import MLP, SGD, Adam, Momentum, fit
from npnet.functions import cross_entropy, one_hot, softmax
from npnet.net import numerical_gradient


@pytest.mark.parametrize("activation", ["relu", "tanh", "sigmoid"])
@pytest.mark.parametrize("l2", [0.0, 0.01])
def test_backprop_matches_numerical_gradient(activation, l2):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((7, 4))
    Y = one_hot(rng.integers(0, 3, 7), 3)
    model = MLP(4, [5, 6], 3, activation=activation, init="xavier", l2=l2, seed=1)
    probs, cache = model.forward(X)
    analytic = model.backward(probs, Y, cache)
    numeric = numerical_gradient(model, X, Y)
    for a, n in zip(analytic, numeric):
        assert np.allclose(a, n, atol=1e-6), np.abs(a - n).max()


def test_softmax_is_stable_and_normalised():
    p = softmax(np.array([[1000.0, 1001.0, 999.0], [-5.0, 0.0, 5.0]]))
    assert np.all(np.isfinite(p)) and np.allclose(p.sum(axis=1), 1.0)
    assert cross_entropy(np.array([[1.0, 0.0]]), np.array([[1.0, 0.0]])) == pytest.approx(0.0, abs=1e-9)


def test_one_hot():
    assert one_hot(np.array([2, 0]), 3).tolist() == [[0, 0, 1], [1, 0, 0]]


@pytest.mark.parametrize("opt", [SGD(0.5), Momentum(0.1), Adam(0.05)])
def test_learns_xor(opt):
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    y = np.array([0, 1, 1, 0])
    model = MLP(2, [8], 2, activation="tanh", init="xavier", seed=3)
    hist = fit(model, opt, X, y, epochs=500, batch_size=4)
    assert hist["loss"][-1] < hist["loss"][0]
    assert (model.predict(X) == y).all()


def test_init_scales():
    for init, expected in (("he", np.sqrt(2 / 400)), ("xavier", np.sqrt(2 / 800)), ("normal", 1.0)):
        W = MLP(400, [400], 2, init=init, seed=0).W[0]
        assert W.std() == pytest.approx(expected, rel=0.05)


def test_early_stopping_restores_best_weights():
    rng = np.random.default_rng(0)
    X, Xv = rng.standard_normal((60, 5)), rng.standard_normal((40, 5))
    y, yv = rng.integers(0, 2, 60), rng.integers(0, 2, 40)          # pure noise: will overfit
    model = MLP(5, [64], 2, seed=0)
    hist = fit(model, Adam(0.01), X, y, Xv, yv, epochs=300, batch_size=16, patience=10)
    assert len(hist["val_loss"]) < 300
    final_val = model.loss(model.predict_proba(Xv), one_hot(yv, 2))
    assert final_val == pytest.approx(min(hist["val_loss"]), rel=1e-6)
