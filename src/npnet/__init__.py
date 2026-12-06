"""A small multilayer perceptron written from scratch in NumPy."""

from .net import MLP
from .optim import SGD, Adam, Momentum
from .train import fit

__all__ = ["MLP", "SGD", "Momentum", "Adam", "fit"]
__version__ = "1.0.0"
