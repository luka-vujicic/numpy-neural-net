Dataset: scikit-learn digits, split 64 % train / 16 % validation / 20 % test (stratified, seed 0).

## Weight initialisation (5 hidden layers x 64, SGD lr 0.05, 60 epochs)

| activation | init | val accuracy |
|---|---|---:|
| relu | normal | 0.101 |
| relu | xavier | 0.965 |
| relu | he | 0.965 |
| sigmoid | normal | 0.951 |
| sigmoid | xavier | 0.101 |
| sigmoid | he | 0.101 |

## Optimisers (ReLU 128-64, batch 32)

| optimiser | best epoch | val loss | val accuracy |
|---|---:|---:|---:|
| SGD lr=0.05 | 34 | 0.149 | 0.962 |
| Momentum lr=0.05 | 9 | 0.155 | 0.958 |
| Adam lr=1e-3 | 26 | 0.128 | 0.969 |

## Mini-batch gradient noise

Log-log slope of relative error vs. batch size for B ≤ 32: **-0.48** (theory for independent samples: −0.5). Cosine similarity rises from 0.08 at B=1 to 0.86 at B=256.

## Final model on the held-out test set (360 images)

| model | test accuracy |
|---|---:|
| **this library**: ReLU 128-64, He init, Adam, L2, early stopping (stopped at epoch 46) | **0.969** |
| scikit-learn MLPClassifier, same architecture | 0.967 |
| logistic regression baseline | 0.967 |
