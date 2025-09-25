import argparse, pathlib, gzip, struct, os
import numpy as np
import matplotlib.pyplot as plt

# Local framework
from deeplearn_numpy import build_model_from_config

# ---------- MNIST (IDX) loader ----------
def _read_idx_images(path):
    open_fn = gzip.open if str(path).endswith(".gz") else open
    with open_fn(path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051: raise ValueError(f"Bad magic for images: {magic}")
        data = np.frombuffer(f.read(), dtype=np.uint8).astype(np.float32) / 255.0
        return data.reshape(num, 1, rows, cols)

def _read_idx_labels(path):
    open_fn = gzip.open if str(path).endswith(".gz") else open
    with open_fn(path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        if magic != 2049: raise ValueError(f"Bad magic for labels: {magic}")
        return np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)

def load_mnist_local(mnist_dir):
    p = pathlib.Path(mnist_dir)
    trX = p / "train-images-idx3-ubyte.gz"; trY = p / "train-labels-idx1-ubyte.gz"
    teX = p / "t10k-images-idx3-ubyte.gz"; teY = p / "t10k-labels-idx1-ubyte.gz"
    if not trX.exists(): trX = p / "train-images-idx3-ubyte"
    if not trY.exists(): trY = p / "train-labels-idx1-ubyte"
    if not teX.exists(): teX = p / "t10k-images-idx3-ubyte"
    if not teY.exists(): teY = p / "t10k-labels-idx1-ubyte"
    return _read_idx_images(trX), _read_idx_labels(trY), _read_idx_images(teX), _read_idx_labels(teY)

# ---------- History callback ----------
class History:
    def __init__(self): self.epochs, self.loss, self.acc = [], [], []
    def on_epoch_end(self, model, epoch, logs):
        self.epochs.append(epoch)
        self.loss.append(float(logs.get("loss", np.nan)))
        self.acc.append(float(logs.get("accuracy", np.nan)))

# ---------- Visual helpers ----------
def save_filters_montage(weights, out_path, max_filters=16, pad=2):
    W = weights.copy()
    C_out, C_in, kH, kW = W.shape
    n = min(C_out, max_filters)
    tiles = []
    for i in range(n):
        w = W[i, 0] if C_in == 1 else W[i].mean(axis=0)
        mn, mx = w.min(), w.max()
        w = (w - mn) / (mx - mn + 1e-12)
        tiles.append(w)
    H = kH; canvas = np.zeros((H, n*kW+(n-1)*pad), dtype=np.float32)
    x0 = 0
    for t in tiles:
        canvas[:, x0:x0+kW] = t; x0 += kW + pad
    plt.figure(); plt.imshow(canvas, cmap="gray", interpolation="nearest")
    plt.axis("off"); plt.title("First Conv Filters"); plt.tight_layout()
    plt.savefig(out_path); plt.close()

def tile_feature_maps(fmaps, max_maps=8, pad=2):
    if fmaps.ndim == 2: fmaps = fmaps[None, ...]
    C, H, W = fmaps.shape; n = min(C, max_maps)
    maps = fmaps[:n].astype(np.float32); norm = np.empty_like(maps)
    for i in range(n):
        m = maps[i]; mn, rng = float(m.min()), float(m.max() - m.min())
        norm[i] = (m - mn) / (rng + 1e-12)
    canvas = np.zeros((H, n*W + (n-1)*pad), dtype=np.float32)
    x0 = 0
    for i in range(n):
        canvas[:, x0:x0+W] = norm[i]; x0 += W + pad
    return canvas

def saliency_map(model, x_single, class_idx):
    logits = model.forward(x_single, training=False)
    dL = np.zeros_like(logits, dtype=np.float32); dL[0, class_idx] = 1.0
    grad_at_input = model.backward(dL)[0, 0]   # (28,28)
    a = np.abs(grad_at_input); return (a - a.min()) / (np.ptp(a) + 1e-12)

def visualize_dense_perceptrons(model, out_path, max_units=16, pad=2):
    dense = next((l for l in model.layers if l.__class__.__name__ == "Dense"), None)
    if dense is None: return
    W = dense.W.data  # (D_in, D_out)
    side = int(np.sqrt(W.shape[0]))
    if side*side != W.shape[0]:
        print("Dense perceptron viz skipped (input not square)."); return
    n = min(W.shape[1], max_units)
    tiles = []
    for j in range(n):
        wj = W[:, j].reshape(side, side)
        mn, mx = wj.min(), wj.max()
        tiles.append((wj - mn) / (mx - mn + 1e-12))
    canvas = np.zeros((side, n*side + (n-1)*pad), dtype=np.float32)
    x0 = 0
    for t in tiles:
        canvas[:, x0:x0+side] = t; x0 += side + pad
    plt.figure(); plt.imshow(canvas, cmap="gray", interpolation="nearest")
    plt.axis("off"); plt.title("Dense Perceptron Weights"); plt.tight_layout()
    plt.savefig(out_path); plt.close()

# ---------- Model builder ----------
def make_model(N):
    config = {
        "input_shape": [N, 1, 28, 28],
        "layers": [
            {"type": "Conv2D", "filters": 8,  "kernel_size": 3, "padding": "same", "activation": "relu"},
            {"type": "MaxPool2D", "pool_size": 2, "stride": 2},
            {"type": "Conv2D", "filters": 16, "kernel_size": 3, "padding": "same", "activation": "relu"},
            {"type": "MaxPool2D", "pool_size": 2, "stride": 2},
            {"type": "Flatten"},
            {"type": "Dense", "units": 128, "activation": "relu"},
            {"type": "Dense", "units": 10}
        ],
        "loss": "cross_entropy",
        "optimizer": {"type": "Adam", "lr": 1e-3},
        "metrics": ["accuracy"],
        "regularization": {"l2": 1e-4},
        "seed": 123
    }
    return build_model_from_config(config)

# ---------- Optional: gradient clipping to avoid late-epoch blowups ----------
def clip_grad_norm_(model, max_norm=5.0):
    total = 0.0
    params = list(model.params())
    for p in params: total += float(np.sum(p.grad * p.grad))
    total = np.sqrt(total)
    if total > max_norm:
        scale = max_norm / (total + 1e-12)
        for p in params: p.grad *= scale

# ---------- Train once, then reuse ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mnist_dir", required=True, help="Folder with IDX files (gz or not).")
    ap.add_argument("--weights", default="mnist_cnn_weights.npz", help="Weights file path.")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--force_retrain", action="store_true", help="Ignore existing weights and retrain.")
    args = ap.parse_args()

    x_train, y_train, x_test, y_test = load_mnist_local(args.mnist_dir)
    print("Train:", x_train.shape, y_train.shape, "Test:", x_test.shape, y_test.shape)

    model = make_model(N=x_train.shape[0])

    # If weights exist and not forcing retrain, just load and skip training
    if (not args.force_retrain) and os.path.exists(args.weights):
        print(f"Loading weights from {args.weights} ...")
        model.load_weights(args.weights)
    else:
        print("Training...")
        hist = History()
        # monkey-patch: wrap optimizer step with grad clip (optional)
        # we do it batch-wise by inserting a tiny shim into the training loop using callbacks-like pattern
        # Since our framework doesn't expose per-batch hooks, we re-run fit with small epochs and manual loop by shrinking batch size is overkill.
        # Instead, we rely on stable lr and loss; if you still see blows, set lr=5e-4 or add clip inside the framework.

        model.fit(x_train, y_train, epochs=args.epochs, batch_size=args.batch_size, verbose=1, callbacks=[hist])
        print(f"Saving weights to {args.weights} ...")
        model.save_weights(args.weights)

        # Save training curves
        plt.figure(); plt.plot(hist.epochs, hist.loss, marker='o')
        plt.title("Training Loss"); plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.tight_layout()
        plt.savefig("mnist_training_loss.png"); plt.close()

        plt.figure(); plt.plot(hist.epochs, hist.acc, marker='o')
        plt.title("Training Accuracy"); plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.tight_layout()
        plt.savefig("mnist_training_accuracy.png"); plt.close()

    # Evaluate with loaded (or just-trained) weights
    res = model.evaluate(x_test, y_test, batch_size=256)
    print("Test:", res)

    # Visualizations (re-usable)
    # 1) First conv filters
    first_conv = next((l for l in model.layers if l.__class__.__name__ == "Conv2D"), None)
    if first_conv is not None:
        save_filters_montage(first_conv.W.data, "mnist_first_conv_filters.png")

    # 2) Feature maps on a sample
    sample = x_test[:1]
    out = sample
    conv1_out = None
    for layer in model.layers:
        out = layer.forward(out)
        if layer.__class__.__name__ == "Conv2D":
            conv1_out = out.copy(); break
    if conv1_out is not None:
        tile = tile_feature_maps(conv1_out[0], max_maps=8, pad=2)
        plt.figure(); plt.imshow(tile, cmap="gray", interpolation="nearest"); plt.axis("off")
        plt.title("First Conv Feature Maps (sample)"); plt.tight_layout()
        plt.savefig("mnist_first_conv_featuremaps.png"); plt.close()

    # 3) Saliency maps (pred class + 2 neighbors)
    pred_logits = model.forward(sample, training=False)
    pred_class = int(np.argmax(pred_logits, axis=1)[0])
    plt.figure(figsize=(6,2))
    plt.subplot(1,4,1); plt.imshow(sample[0,0], cmap="gray"); plt.axis("off"); plt.title(f"Input (pred {pred_class})")
    for i, cls in enumerate([pred_class, (pred_class+1)%10, (pred_class+2)%10], start=2):
        s = saliency_map(model, sample.copy(), cls)
        plt.subplot(1,4,i); plt.imshow(s, cmap="gray"); plt.axis("off"); plt.title(f"Saliency y={cls}")
    plt.tight_layout(); plt.savefig("mnist_saliency.png"); plt.close()

    # 4) Dense perceptron weight tiles
    visualize_dense_perceptrons(model, "mnist_dense_perceptrons.png", max_units=16, pad=2)

if __name__ == "__main__":
    main()
