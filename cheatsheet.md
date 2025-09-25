# 📝 deeplearn_numpy Cheat Sheet

> **A NumPy-only Deep Learning Mini-Framework**
> Quick reference for building, training, saving, and loading models.

---

## ⚡ Quick Start

```python
from deeplearn_numpy import build_model_from_config

config = {
  "input_shape": [64, 20],
  "layers": [
    {"type": "Dense", "units": 32, "activation": "relu"},
    {"type": "Dropout", "rate": 0.1},
    {"type": "Dense", "units": 5}
  ],
  "loss": "cross_entropy",
  "optimizer": {"type": "Adam", "lr": 1e-2},
  "metrics": ["accuracy"]
}

model = build_model_from_config(config)
model.fit(x_train, y_train, epochs=10, batch_size=32)
res = model.evaluate(x_test, y_test)
print(res)
```

---

## 🔹 Layers

| Layer     | Example                                                |
| --------- | ------------------------------------------------------ |
| Dense     | `{"type": "Dense", "units": 64, "activation": "relu"}` |
| Conv2D    | `{"type": "Conv2D", "filters": 32, "kernel_size": 3}`  |
| MaxPool2D | `{"type": "MaxPool2D", "pool_size": 2}`                |
| AvgPool2D | `{"type": "AvgPool2D", "pool_size": 2}`                |
| Flatten   | `{"type": "Flatten"}`                                  |
| Dropout   | `{"type": "Dropout", "rate": 0.5}`                     |
| BatchNorm | `{"type": "BatchNorm"}`                                |

**Activations** (as separate layers too):
`relu`, `sigmoid`, `tanh`, `leaky_relu`, `softmax`

---

## 🔹 Losses

| Loss                | Config                   |
| ------------------- | ------------------------ |
| Mean Squared Error  | `"mse"`                  |
| Cross Entropy       | `"cross_entropy"`        |
| Binary CrossEntropy | `"binary_cross_entropy"` |

---

## 🔹 Optimizers

| Optimizer | Example Config                                 |
| --------- | ---------------------------------------------- |
| SGD       | `{"type": "SGD", "lr": 0.01, "momentum": 0.9}` |
| Adam      | `{"type": "Adam", "lr": 0.001}`                |

---

## 🔹 Metrics

* `"accuracy"` → multi-class
* `"binary_accuracy"` → binary
* `"top_k_accuracy"` → e.g. `"top_5"`

---

## 🔹 Saving & Loading

```python
model.save_weights("weights.npz")
model.load_weights("weights.npz")
```

---

## 🔹 Inference

```python
preds = model.predict(x_new)
```

---

## 🔹 Extending

**Custom Layer**

```python
@register_layer("MyLayer")
class MyLayer(Layer):
    ...
```

**Custom Loss**

```python
@register_loss("my_loss")
class MyLoss(Loss):
    ...
```

**Custom Optimizer**

```python
@register_optimizer("MyOpt")
class MyOpt(Optimizer):
    ...
```

