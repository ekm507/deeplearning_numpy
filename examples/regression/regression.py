import numpy as np
import matplotlib.pyplot as plt
from deeplearn_numpy import build_model_from_config

# 1. Generate regression dataset
rng = np.random.default_rng(42)
X = np.linspace(-2*np.pi, 2*np.pi, 500).reshape(-1, 1).astype(np.float32)
y_true = np.sin(X) + 0.1 * rng.standard_normal(X.shape).astype(np.float32)  # add a little noise

# Visualize dataset
plt.figure(figsize=(8, 4))
plt.scatter(X, y_true, s=10, alpha=0.6, label="Noisy samples")
plt.plot(X, np.sin(X), color="red", linewidth=2, label="True function (sin x)")
plt.legend()
plt.title("Training Data: y = sin(x)")
plt.show()

# 2. Build model
config = {
    "input_shape": [X.shape[0], X.shape[1]],  # (N, 1)
    "layers": [
        {"type": "Dense", "units": 5, "activation": "tanh"},
        {"type": "Dense", "units": 6, "activation": "tanh"},
        {"type": "Dense", "units": 1}  # regression output
    ],
    "loss": "mse",
    "optimizer": {"type": "Adam", "lr": 0.01},
    "metrics": []
}

model = build_model_from_config(config)

# 3. Before training: random predictions
y_pred_init = model.predict(X)
plt.figure(figsize=(8, 4))
plt.scatter(X, y_true, s=10, alpha=0.6, label="Training data")
plt.plot(X, np.sin(X), "r", linewidth=2, label="True function")
plt.plot(X, y_pred_init, "g--", label="Initial prediction")
plt.legend()
plt.title("Initial Predictions (Untrained)")
plt.show()

# 4. Train model
model.fit(X, y_true, epochs=900, batch_size=32, verbose=1)

# 5. After training: learned curve
y_pred = model.predict(X)
plt.figure(figsize=(8, 4))
plt.scatter(X, y_true, s=10, alpha=0.6, label="Training data")
# plt.plot(X, np.sin(X), "r", linewidth=2, label="True function")
plt.plot(X, y_pred, "g", linewidth=2, label="Model prediction")
plt.legend()
plt.title("Final Predictions (Trained Model)")
plt.show()
