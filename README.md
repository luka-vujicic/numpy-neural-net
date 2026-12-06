# Neural Network from Scratch (NumPy)

![tests](https://github.com/luka-vujicic/numpy-neural-net/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.9%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A multilayer perceptron written only with NumPy: forward pass, **backpropagation**, three weight
initialisations, **SGD / Momentum / Adam**, L2 regularisation and early stopping. Every gradient is checked
against numerical differentiation in the tests.

I wrote the first version in my *Neural Networks & Deep Learning* course (sigmoid layers, plain SGD). This
repo rebuilds it as a small library and uses it to answer a few "why does training work this way?"
questions on a different dataset: scikit-learn's handwritten **digits** (8×8 images, 10 classes).

```python
from npnet import MLP, Adam, fit

model = MLP(input_dim=64, hidden=[128, 64], n_classes=10, activation="relu", init="he", l2=1e-4)
history = fit(model, Adam(1e-3), X_train, y_train, X_val, y_val, epochs=300, batch_size=32, patience=20)
model.predict(X_test)
```

## What the experiments show

Full numbers: [docs/results.md](docs/results.md). Reproduce with `python scripts/experiments.py` (~2 min).

**1. Initialisation decides whether a deep net trains at all.** Five hidden layers, plain SGD:

![initialisation](docs/initialisation.png)

- *ReLU + N(0, 1) weights* explodes: activations grow layer by layer until they overflow, and the net is stuck
  at 10 % (chance). He or Xavier scaling trains to 96.5 %.
- *Sigmoid* behaves the other way round. With small Xavier/He weights, every sigmoid sits near 0.5 and its
  derivative is at most 0.25, so the gradient shrinks about 4× per layer and SGD barely moves in 60 epochs.
  Larger N(0, 1) weights train (95 %). This **vanishing gradient** problem is why ReLU replaced sigmoid in
  hidden layers.

**2. Mini-batch gradients get better like 1/√B.** I measured how far a mini-batch gradient is from the
full-batch gradient. The log-log slope is **−0.48**, close to the −0.5 expected for averaging independent
samples. A batch of 1 points almost randomly (cosine similarity 0.08); a batch of 256 agrees at 0.86.

![gradient noise](docs/gradient_noise.png)

**3. Optimisers.** Momentum reaches its best validation loss fastest (epoch 9) but then overfits. Adam reaches
the lowest loss overall. Plain SGD gets there slowly.

![optimisers](docs/optimisers.png)

**4. Sanity check against libraries (held-out test set, 360 images):**

| Model | Test accuracy |
|---|---:|
| **this library**: ReLU 128-64, He init, Adam, L2, early stopping | **96.9 %** |
| scikit-learn `MLPClassifier`, same architecture | 96.7 % |
| logistic regression | 96.7 % |

The from-scratch net matches scikit-learn. Logistic regression is just as good here: 8×8 digits are close to
linearly separable, so this dataset is a correctness check, not a showcase for depth.

![mistakes](docs/mistakes.png)

## Implementation notes

| File | Contents |
|---|---|
| `net.py` | `MLP` with `forward`, `backward` (softmax + cross-entropy gradient `(p − y)/n`, then the chain rule layer by layer), `numerical_gradient` for checking |
| `functions.py` | sigmoid / tanh / ReLU and derivatives, numerically stable softmax, cross-entropy, one-hot |
| `optim.py` | SGD, Momentum, Adam (with bias correction); all update the parameter arrays in place |
| `train.py` | shuffled mini-batches, per-epoch train/val metrics, early stopping that restores the best weights |

Tests (`pytest`, < 1 s): backprop vs. numerical gradient for every activation, with and without L2;
softmax stability with logits around 1000; each optimiser learns XOR; initialisation scales; early stopping
restores the best weights.

## License

MIT, see [LICENSE](LICENSE).
