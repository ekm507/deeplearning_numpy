import numpy as np
import matplotlib.pyplot as plt
from deeplearn_numpy import build_model_from_config

# 1. Generate Moons Dataset (manually with NumPy)
def make_moons(n_samples=500, noise=0.1, overlap=0.5, random_state=None):
    """
    Generate a two-moons dataset with control over overlap.

    Parameters:
    - n_samples: total number of points
    - noise: standard deviation of Gaussian noise
    - overlap: how much the second moon shifts into the first (0 = separated, 1 = heavy overlap)
    - random_state: RNG seed
    """
    rng = np.random.default_rng(random_state)
    n_samples_out = n_samples // 2
    n_samples_in = n_samples - n_samples_out

    # First half-moon
    theta = np.linspace(0, np.pi, n_samples_out)
    x_outer = np.cos(theta)
    y_outer = np.sin(theta)
    outer = np.stack([x_outer, y_outer], axis=1)

    # Second half-moon (shifted and with overlap control)
    theta = np.linspace(0, np.pi, n_samples_in)
    x_inner = 1 - np.cos(theta)
    y_inner = -np.sin(theta) - overlap
    inner = np.stack([x_inner, y_inner], axis=1)

    X = np.vstack([outer, inner])
    y = np.hstack([np.zeros(n_samples_out, dtype=np.int64),
                   np.ones(n_samples_in, dtype=np.int64)])

    # Add Gaussian noise
    X += noise * rng.standard_normal(X.shape)
    return X.astype(np.float32), y

# Create dataset
X, y = make_moons(n_samples=500, noise=0.15, random_state=42, overlap=-0.5)

# Visualize dataset
plt.figure(figsize=(6, 5))
plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.Spectral, s=30)
plt.title("Moons Dataset (Generated with NumPy)")
plt.show()

# 2. Build Model Config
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

# 3. Helper to visualize decision boundary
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


# 4. Train Model
model.fit(X, y, epochs=50, batch_size=32, verbose=1)

# 5. Plot boundary after training
plot_decision_boundary(model, X, y, "After Training")
