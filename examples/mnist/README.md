Here’s a **comprehensive `README.md`** tailored for your `mnist_train_viz.py` example. It introduces the project, explains why it matters, shows how to prepare the dataset, and demonstrates how to run training, saving/loading weights, and generating visualizations.

---

# 🖼️ MNIST CNN with Visualizations using `deeplearn_numpy`

This example trains a **Convolutional Neural Network (CNN)** on the **MNIST dataset** (handwritten digits 0–9) using the [deeplearn_numpy](../../deeplearn_numpy.py) framework.

It goes beyond simple training by also producing **visual insights** into the learned network:

* Filters in the first convolutional layer.
* Feature maps for a sample digit.
* Saliency maps (which pixels matter most for predictions).
* Dense perceptron weight visualizations.
* Training curves for loss and accuracy.

---

## 📖 Why This Example?

The MNIST dataset is the *“Hello World”* of computer vision:

* **28×28 grayscale digits** → easy to process.
* **70,000 samples** → large enough to train meaningful models, small enough to run on CPU.
* Demonstrates **how convolutional networks learn spatial features** instead of treating pixels independently.

This example not only achieves strong accuracy but also teaches you to *look inside the model*.

---

## 🏗️ Model Architecture

The model is built with `make_model(N)`:

```python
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
```

👉 Two convolutional layers for feature extraction, followed by dense layers for classification.

---

## 📂 Dataset Preparation

The script expects **MNIST IDX files** in a local folder.
You can download them via **shell** or **Python**.

### Option A: Shell

```bash
mkdir -p data/mnist
cd data/mnist
wget http://yann.lecun.com/exdb/mnist/train-images-idx3-ubyte.gz
wget http://yann.lecun.com/exdb/mnist/train-labels-idx1-ubyte.gz
wget http://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz
wget http://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz
```

### Option B: Python

```python
import urllib.request, gzip, os

url_base = "http://yann.lecun.com/exdb/mnist/"
files = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz"
]

os.makedirs("data/mnist", exist_ok=True)

for fname in files:
    url = url_base + fname
    path = os.path.join("data/mnist", fname)
    if not os.path.exists(path.replace(".gz", "")):
        print("Downloading", fname)
        urllib.request.urlretrieve(url, path)
        with gzip.open(path, "rb") as f_in, open(path[:-3], "wb") as f_out:
            f_out.write(f_in.read())
```

---

## ▶️ Running the Script

From the repository root:

### 1. Train and Save Weights

```bash
python -m examples.mnist_train_viz --mnist_dir data/mnist --epochs 5 --batch_size 128
```

* Trains the CNN for 5 epochs.
* Saves weights to `mnist_cnn_weights.npz`.
* Exports training curves (`mnist_training_loss.png`, `mnist_training_accuracy.png`).
* Generates visualizations of filters, feature maps, saliency, and dense weights.

### 2. Reuse Saved Weights

Once weights are saved, you can run inference directly:

```bash
python -m examples.mnist_train_viz --mnist_dir data/mnist
```

The script will detect `mnist_cnn_weights.npz` and load it instead of retraining.

### 3. Force Retrain (ignore existing weights)

```bash
python -m examples.mnist_train_viz --mnist_dir data/mnist --force_retrain
```

---

## 📊 Outputs

The script produces the following artifacts:

* **mnist_cnn_weights.npz** → Saved trained model weights.
* **mnist_training_loss.png** → Loss curve over epochs.
* **mnist_training_accuracy.png** → Accuracy curve over epochs.
* **mnist_first_conv_filters.png** → Learned filters of the first Conv2D layer.
* **mnist_first_conv_featuremaps.png** → Feature maps for a sample digit.
* **mnist_saliency.png** → Saliency maps for the predicted digit and nearby classes.
* **mnist_dense_perceptrons.png** → Visualization of dense layer perceptron weights.

These outputs make it easy to evaluate not just the performance, but also *what the network learned*.

---

## what to do next
there is another script called `mnist_webapp.py` that you can run after training to have a nice visual interface to interact with the trained model through a web browser.

have the `deeplearn_numpy.py` file either installed or downloaded into the same folder. then run it using `streamlit` with the following command:
```bash
streamlit run mnist_webapp2.py
```

## 🎓 Learning Outcomes

By running this example, you’ll learn:

* How to build and train a CNN with just NumPy.
* How convolution and pooling layers extract spatial features.
* How to save and load model weights for reuse.
* How to visualize filters, feature maps, and saliency to interpret a trained network.

---

## 📜 License

GPLv3
