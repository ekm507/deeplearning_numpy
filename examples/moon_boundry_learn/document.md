# 🌙 Tutorial: Classifying the Moons Dataset with `deeplearn_numpy`

Welcome! In this tutorial we’ll build, train, and visualize a neural network classifier using our **NumPy-only deep learning framework**: `deeplearn_numpy`.

This lesson is designed as if I’m teaching you in a deep learning course.
We won’t just run code — we’ll talk about *why* things work, the math behind it, and how to interpret the results.

---

## 1. What Are We Trying to Solve?

Imagine we generate a **two-moons dataset**: two noisy crescent-shaped clusters of points.
This is a **binary classification problem**:

* If a point belongs to the top crescent → Class 0
* If a point belongs to the bottom crescent → Class 1

Here’s the challenge:

* If you try to separate these two moons with a **straight line (linear classifier)**, you’ll fail.
* You need a **nonlinear boundary** (a curve) — and that’s exactly what neural networks are great at.

---

## 2. Generating the Dataset

We’ll create the moons dataset **from scratch** using NumPy.

```python
import numpy as np
import matplotlib.pyplot as plt

def make_moons(n_samples=500, noise=0.1, overlap=0.5, random_state=None):
    """
    Generate a two-moons dataset with overlap control.
    """
    rng = np.random.default_rng(random_state)
    n_samples_out = n_samples // 2
    n_samples_in = n_samples - n_samples_out

    # First half-moon
    theta = np.linspace(0, np.pi, n_samples_out)
    x_outer = np.cos(theta)
    y_outer = np.sin(theta)
    outer = np.stack([x_outer, y_outer], axis=1)

    # Second half-moon
    theta = np.linspace(0, np.pi, n_samples_in)
    x_inner = 1 - np.cos(theta)
    y_inner = -np.sin(theta) - overlap
    inner = np.stack([x_inner, y_inner], axis=1)

    X = np.vstack([outer, inner])
    y = np.hstack([np.zeros(n_samples_out, dtype=np.int64),
                   np.ones(n_samples_in, dtype=np.int64)])

    X += noise * rng.standard_normal(X.shape)
    return X.astype(np.float32), y

# Create dataset
X, y = make_moons(n_samples=500, noise=0.2, overlap=0.5, random_state=42)

plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.Spectral, s=30)
plt.title("Moons Dataset")
plt.show()
```

👉 You’ll see two colorful crescents.

This dataset is **nonlinearly separable** — perfect to demonstrate deep learning.

---

## 3. Why Neural Networks?

A neural network is just a **function approximator**.

* A **Dense (fully connected) layer** computes:

  $$
  y = W \cdot x + b
  $$
* An **activation function** (like ReLU) introduces nonlinearity.
* Stacking multiple layers lets us build **compositions of functions** that can approximate complex boundaries.

For this problem:

* Input: 2D coordinates (`x, y`).
* Output: Probability of belonging to Class 0 or 1.
* Model: A small **Multi-Layer Perceptron (MLP)** with hidden layers.

---

## 4. Building the Model

We define our model using a **configuration dictionary**.

```python
from deeplearn_numpy import build_model_from_config

config = {
    "input_shape": [X.shape[0], X.shape[1]],  # (N, 2)
    "layers": [
        {"type": "Dense", "units": 16, "activation": "relu"},
        {"type": "Dense", "units": 16, "activation": "relu"},
        {"type": "Dense", "units": 2}  # logits for 2 classes
    ],
    "loss": "cross_entropy",
    "optimizer": {"type": "Adam", "lr": 0.01},
    "metrics": ["accuracy"]
}

model = build_model_from_config(config)
```

Let’s unpack this:

* **Two hidden layers** (16 units each) with **ReLU activations** → nonlinear power.
* **Output layer** with 2 neurons → logits for binary classification.
* **Loss**: Cross entropy (standard for classification).
* **Optimizer**: Adam (adaptive, efficient).
* **Metric**: Accuracy.

---

## 5. Visualizing the Decision Boundary

Before training, our model is random.
Let’s plot its **decision boundary** to see how clueless it is.

```python
def plot_decision_boundary(model, X, y, title="Decision Boundary"):
    h = 0.02
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    grid = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)

    Z = model.predict(grid, batch_size=512)
    Z = np.argmax(Z, axis=1)
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, cmap=plt.cm.Spectral, alpha=0.6)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.Spectral, s=20, edgecolors="k")
    plt.title(title)
    plt.show()

plot_decision_boundary(model, X, y, "Initial (Untrained)")
```

👉 You’ll see a messy random partition. That’s normal — weights are not trained yet.

---

## 6. Training the Model

Now let’s **fit the model**.

```python
model.fit(X, y, epochs=50, batch_size=32, verbose=1)
```

As training runs, you’ll see:

* Loss decreasing.
* Accuracy increasing.

---

## 7. After Training: Learned Boundary

Finally, let’s visualize again.

```python
plot_decision_boundary(model, X, y, "After Training")
```

👉 You’ll see a **beautiful nonlinear curve** separating the two moons.
That’s the neural net **learning the boundary**.

---

## 8. Fundamentals Recap

* **Neural networks approximate functions**.
* **Linear layers + nonlinear activations** → powerful enough to model complex shapes.
* **Cross-entropy loss** teaches the model to output high probability for the correct class.
* **Gradient descent (Adam)** adjusts weights to minimize the loss.
* **Decision boundary visualization** makes learning tangible.

---

## 9. Key Takeaways

* Neural nets aren’t magic: they just compose simple math operations.
* Without **nonlinear activations**, the model could never bend a boundary.
* Visualization helps you **see learning in action**.
* Our tiny framework, `deeplearn_numpy`, is powerful enough to teach these ideas.

---

✅ You’ve built a neural network **from scratch with NumPy** and taught it to classify nonlinear data.
This is the foundation of deep learning — everything from image classifiers to Transformers builds on the same ideas.
