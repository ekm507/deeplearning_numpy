# 🌊 Tutorial: Regression with `deeplearn_numpy`

In this tutorial, we’ll train a neural network to **approximate a continuous function** — the sine wave.
This is different from classification: instead of predicting discrete labels (0/1), we want the network to output **continuous values**.

By the end of this lesson you’ll:

* Understand how neural networks can model continuous functions.
* Learn how **loss functions** and **activations** differ in regression vs classification.
* Visualize how training improves predictions.
* Experiment with underfitting, overfitting, and good fitting.

---

## 1. The Problem: Function Approximation

Our task: given an input $x$, predict $y = \sin(x)$.

This is a **regression task** because the output is **continuous** (real numbers).
We’ll generate data points with some noise to make it realistic.

---

## 2. Generating the Dataset

We use NumPy to generate evenly spaced `x` values between $-2\pi$ and $2\pi$, and compute their sine.
We also add small Gaussian noise so it feels like real-world data.

```python
import numpy as np
import matplotlib.pyplot as plt

# Generate data
rng = np.random.default_rng(42)
X = np.linspace(-2*np.pi, 2*np.pi, 500).reshape(-1, 1).astype(np.float32)
y_true = np.sin(X) + 0.1 * rng.standard_normal(X.shape).astype(np.float32)

# Visualize
plt.figure(figsize=(8, 4))
plt.scatter(X, y_true, s=10, alpha=0.6, label="Noisy samples")
plt.plot(X, np.sin(X), color="red", linewidth=2, label="True function (sin x)")
plt.legend()
plt.title("Training Data: y = sin(x)")
plt.show()
```

👉 You’ll see a scatter of noisy points hugging the red sine curve.

---

## 3. Building the Model

For regression, we use:

* **Input layer**: 1 feature (x coordinate).
* **Hidden layers**: Dense layers with `tanh` activations (smooth, works well for periodic functions).
* **Output layer**: 1 unit, no activation (raw continuous value).
* **Loss**: MSE (Mean Squared Error), standard for regression.
* **Optimizer**: Adam, efficient for gradient-based optimization.

```python
from deeplearn_numpy import build_model_from_config

config = {
    "input_shape": [X.shape[0], X.shape[1]],  # (N, 1)
    "layers": [
        {"type": "Dense", "units": 32, "activation": "tanh"},
        {"type": "Dense", "units": 32, "activation": "tanh"},
        {"type": "Dense", "units": 1}
    ],
    "loss": "mse",
    "optimizer": {"type": "Adam", "lr": 0.01},
    "metrics": []
}

model = build_model_from_config(config)
```

---

## 4. Initial Predictions

Before training, the model is random. Let’s see what it outputs.

```python
y_pred_init = model.predict(X)

plt.figure(figsize=(8, 4))
plt.scatter(X, y_true, s=10, alpha=0.6, label="Training data")
plt.plot(X, np.sin(X), "r", linewidth=2, label="True function")
plt.plot(X, y_pred_init, "g--", label="Initial prediction")
plt.legend()
plt.title("Initial Predictions (Untrained)")
plt.show()
```

👉 Expect a meaningless line (random initialization). That’s normal.

---

## 5. Training the Model

We train with 200 epochs and batch size 32.

```python
model.fit(X, y_true, epochs=200, batch_size=32, verbose=1)
```

As training runs:

* **MSE loss** decreases.
* Predictions get closer to the sine curve.

---

## 6. Final Predictions

Now let’s see how well it learned.

```python
y_pred = model.predict(X)

plt.figure(figsize=(8, 4))
plt.scatter(X, y_true, s=10, alpha=0.6, label="Training data")
plt.plot(X, np.sin(X), "r", linewidth=2, label="True function")
plt.plot(X, y_pred, "g", linewidth=2, label="Model prediction")
plt.legend()
plt.title("Final Predictions (Trained Model)")
plt.show()
```

👉 You’ll see the green line (model prediction) following the red sine curve closely.

---

## 7. How to Run

From the repo root, run:

```bash
python -m examples.regression.sin_regression
```

Make sure `deeplearn_numpy.py` is in the project root — examples import from there.

---

## 8. Experiments: Underfit, Overfit, and Good Fit

Neural networks are flexible, but how well they generalize depends on **capacity and regularization**.
Try tweaking these parameters:

* **Underfit (too simple)**

  * Use fewer units:

    ```json
    {"type": "Dense", "units": 4, "activation": "tanh"}
    ```
  * Use fewer epochs (e.g., 20).
    👉 Result: model outputs a wiggly straight-ish line, missing the wave.

* **Overfit (too complex)**

  * Add many layers or units (e.g., 128 units × 4 layers).
  * Train for 1000 epochs.
    👉 Result: model fits noise, curve looks jagged.

* **Good fit (balanced)**

  * Use ~2 hidden layers, 32 units each.
  * Train ~200–300 epochs.
    👉 Result: smooth approximation of sine curve, generalizes well.

---

## 9. Key Takeaways

* Neural nets can **approximate continuous nonlinear functions**, not just classifications.
* For regression:

  * Use **MSE loss**.
  * Last layer has no activation.
* **Tanh activations** are great for smooth, periodic functions.
* Play with architecture & training parameters to see underfitting, overfitting, and balanced fitting.

---

✅ Congratulations! You built a neural network that **learns the sine function** from noisy data — all using your own NumPy-based framework.

This is a powerful demonstration of how deep learning is fundamentally about **function approximation**.
