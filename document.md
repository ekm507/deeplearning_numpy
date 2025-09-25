# Developer Documentation for `deeplearn_numpy`

## Overview

`deeplearn_numpy` is a **NumPy-only deep learning mini-framework** packaged in a single file. It provides:

* **Layers**: Dense, Conv2D (via `im2col`), pooling, Dropout, Flatten, BatchNorm.
* **Activations**: ReLU, Sigmoid, Tanh, LeakyReLU, Softmax.
* **Losses**: MSE, CrossEntropy, BinaryCrossEntropy.
* **Optimizers**: SGD (with momentum/nesterov), Adam.
* **Metrics**: accuracy, binary accuracy, top-k accuracy.
* **Utilities**: Weight initializers, regularization (L1/L2), save/load (weights & config).
* **Model API**: Sequential composition, training loop (`fit`), evaluation, prediction.

This framework is **self-contained** and requires only NumPy.

---

## Core Concepts

### 1. Parameters

* Defined by the `Parameter` class.
* Encapsulates:

  * `.data`: weight values (NumPy array).
  * `.grad`: gradient buffer.
* Supports `zero_grad()`.

### 2. Registries

The framework is **registry-driven** for extensibility:

* `LAYER_REGISTRY` – core layers.
* `ACTIVATION_REGISTRY` – activations.
* `INITIALIZER_REGISTRY` – weight initialization.
* `LOSS_REGISTRY` – loss functions.
* `OPTIMIZER_REGISTRY` – optimizers.

You can **add custom components** via decorators:

```python
@register_layer("MyLayer")
class MyLayer(Layer):
    ...
```

### 3. Layers

All layers subclass `Layer` and implement:

* `build(input_shape)`: infers output shape & initializes parameters.
* `forward(x)`: computes outputs.
* `backward(dy)`: computes gradients.

Available layers:

* `Dense`, `Conv2D`, `MaxPool2D`, `AvgPool2D`
* `Flatten`, `Dropout`, `BatchNorm`
* Activations (as layers): ReLU, Sigmoid, Tanh, LeakyReLU, Softmax.

### 4. Losses

Loss functions inherit from `Loss` and implement:

* `forward(y_pred, y_true) → float`
* `backward() → ndarray`

Included:

* `MSELoss`
* `CrossEntropyLoss` (supports logits or probabilities)
* `BinaryCrossEntropy`

### 5. Optimizers

Optimizers inherit from `Optimizer` and implement:

* `step(params)`: updates parameters.
* `zero_grad(params)`: resets gradients.

Available:

* `SGD(lr, momentum, nesterov, weight_decay)`
* `Adam(lr, beta1, beta2, eps, weight_decay)`

### 6. Model

The `Model` class is the high-level API:

* Takes a list of `Layer` objects.
* Provides:

  * `fit(x, y, epochs, batch_size, shuffle, verbose)`
  * `evaluate(x, y)`
  * `predict(x)`
  * `save_weights(path)` / `load_weights(path)`

It supports:

* Regularization (`l1`, `l2`)
* Callbacks (`on_train_begin`, `on_epoch_end`, etc.)
* Metrics calculation.

### 7. Configuration API

Models can be built declaratively from a JSON-like dictionary via `build_model_from_config(config)`.

Example config:

```python
config = {
    "input_shape": [64, 20],
    "layers": [
        {"type": "Dense", "units": 32, "activation": "relu"},
        {"type": "Dropout", "rate": 0.1},
        {"type": "Dense", "units": 5}  # output layer
    ],
    "loss": "cross_entropy",
    "optimizer": {"type": "Adam", "lr": 1e-2},
    "metrics": ["accuracy"],
    "regularization": {"l2": 1e-4}
}
```

---

## Usage Examples

### Basic Example

```python
from deeplearn_numpy import build_model_from_config

# Define model
model = build_model_from_config(config)

# Train
model.fit(x_train, y_train, epochs=10, batch_size=32)

# Evaluate
metrics = model.evaluate(x_test, y_test)
print("Evaluation:", metrics)

# Predict
predictions = model.predict(x_new)
```

### Saving & Loading

```python
model.save_weights("weights.npz")
model.load_weights("weights.npz")
```

---

## Extending the Framework

### Adding a Custom Layer

```python
@register_layer("CustomLayer")
class CustomLayer(Layer):
    def build(self, input_shape):
        # initialize weights
        ...
        return output_shape
    
    def forward(self, x):
        ...
    
    def backward(self, dy):
        ...
```

### Adding a Custom Loss

```python
@register_loss("my_loss")
class MyLoss(Loss):
    def forward(self, y_pred, y_true):
        return ...
    def backward(self):
        return ...
```

### Adding a Custom Optimizer

```python
@register_optimizer("MyOpt")
class MyOptimizer(Optimizer):
    def step(self, params):
        ...
```

---

## Design Philosophy

* **Minimal dependency**: Pure NumPy implementation.
* **Transparency**: Exposes the mechanics of forward/backward passes.
* **Flexibility**: Easily extendable via registries.
* **Educational**: Suitable for learning the internals of deep learning.

---

## Limitations

* CPU-only (no GPU acceleration).
* No automatic differentiation (gradients coded manually).
* Lacks advanced layers (RNNs, Transformers).
* No dataset/loader utilities.

