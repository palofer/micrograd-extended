# micrograd — A Tiny Scalar Autograd Engine (with a bite! :))

A from-scratch implementation of a scalar-valued reverse-mode automatic differentiation engine and a minimal neural networks library built on top of it. The engine operates on individual scalars — every neuron is decomposed into its raw additions and multiplications — yet this is enough to train deep networks for binary classification, as the notebooks demonstrate.

---

## Project Motivation

Modern deep learning libraries like PyTorch abstract away the mechanics of backpropagation so cleanly that it can feel like magic. The goal of this project was to demystify that magic by implementing the Chain Rule from first principles, node by node, without any shortcuts.

Rather than trusting a `.backward()` call I didn't fully understand, I wanted to know *exactly* what happens when gradients flow through a computation graph. This repo is the result of that deep-dive.

---

## Core Logic — the `Value` Primitive

At the heart of micrograd is the `Value` class. Each `Value` wraps a scalar `data` and tracks a `grad` — the derivative of the final output with respect to that node. Every arithmetic operation between `Value` objects produces a new child node and registers a `_backward` closure that knows how to push gradients back to its parents.

Together these nodes form a **Directed Acyclic Graph (DAG)**. Calling `.backward()` on a scalar output triggers a topological sort of the graph and a single reverse pass where each node applies the Chain Rule locally:

$$\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}$$

Each node multiplies the gradient flowing *into* it (from its child) with its own local derivative and accumulates the result into its parent's `.grad`. That's the entirety of backpropagation — applied recursively across the graph.

---

## Key Features

- **Scalar autograd core** — reverse-mode AD over a dynamically built DAG, roughly 100 lines of code.
- **Basic arithmetic** — `+`, `-`, `*`, `/`, and `**` are all differentiable.
- **Activation functions** — `relu()` and `tanh()` implemented as `Value` methods, with correct gradients.
- **MLP (Multi-Layer Perceptron)** — a PyTorch-like API (`Neuron`, `Layer`, `MLP`) built entirely from `Value` primitives.
- **Computation graph visualization** — `draw_dot` renders the full forward/backward graph via Graphviz (see `trace_graph.ipynb`).

---

## Personal Touch

Beyond the core tutorial, I extended the engine by implementing a **Sigmoid activation function** and a **Mean Squared Error (MSE) loss class** to provide more options for training. These additions meant deriving and coding their backward passes by hand — a great exercise in applying the Chain Rule to non-trivial composite functions.

Interactive notebooks (`demo.ipynb`, `trace_graph.ipynb`) walk through training and graph visualization end to end.

---

## Development Setup

This is a personal learning project, not a published package. To run it locally:

```bash
git clone https://github.com/your-username/micrograd.git
cd micrograd
pip install -r requirements.txt
```

---

## Quick Start

Initialize `Value` objects, compose them into an expression, and call `.backward()` to populate every `.grad` in the graph:

```python
from micrograd.engine import Value

a = Value(-4.0)
b = Value(2.0)
c = a + b
d = a * b + b**3
c += c + 1
c += 1 + c + (-a)
d += d * 2 + (b + a).relu()
d += 3 * d + (b - a).relu()
e = c - d
f = e**2
g = f / 2.0
g += 10.0 / f

print(f'{g.data:.4f}')   # 24.7041 — forward pass result
g.backward()
print(f'{a.grad:.4f}')   # 138.8338 — dg/da
print(f'{b.grad:.4f}')   # 645.5773 — dg/db
```

---

## Training a Neural Net

`demo.ipynb` trains a 2-layer MLP binary classifier on the `make_moons` dataset using an SVM-style max-margin loss and SGD. The resulting decision boundary:

![Decision boundary on moon dataset](moon_mlp.png)

---

## Tracing / Visualization

`trace_graph.ipynb` renders the full computation graph using Graphviz. Each node shows its `data` (left) and `grad` (right) after the backward pass. Example for a simple 2D neuron:

```python
from micrograd import nn
from micrograd.engine import Value

n = nn.Neuron(2)
x = [Value(1.0), Value(-2.0)]
y = n(x)
dot = draw_dot(y)
```

![Computation graph of a 2D neuron](gout.svg)

---

## Running Tests

Unit tests verify gradients against PyTorch as a reference implementation. Install [PyTorch](https://pytorch.org/) first, then:

```bash
python -m pytest
```

---

## Credits

This project was built as a hands-on exercise following Andrej Karpathy's **"Neural Networks: Zero to Hero"** series. The clarity and depth of his pedagogical approach made implementing backpropagation from scratch both approachable and genuinely illuminating — highly recommended for anyone who wants to truly understand how neural networks learn.

