# mnist_webapp.py — Real-time MNIST drawing & compact network viz (NumPy-only)
# - BLAS threads set in-program (before numpy import)
# - Three-panel layout: Left (wide; two sub-columns) | Middle (canvas) | Right (plots)
# - Pen size slider, eraser, clear
# - Synchronous (no background threads) → visuals always up to date
# - Compact activation grids (max 10 maps, 4 columns), small images

# --------------------
# BLAS threads BEFORE importing numpy
# --------------------
import os
_THREADS = "8"  # tune for your box; "1" = single-thread
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(k, _THREADS)

# --------------------
# Imports
# --------------------
from math import ceil
import numpy as np
from PIL import Image
import streamlit as st
from streamlit_drawable_canvas import st_canvas
from matplotlib import cm  # for fast colormapping without mpl figures
from deeplearn_numpy import build_model_from_config

# --------------------
# Streamlit page
# --------------------
st.set_page_config(layout="wide", initial_sidebar_state="collapsed")

# --------------------
# Cache model (built once; weights loaded once)
# --------------------
@st.cache_resource
def get_model():
    config = {
        "input_shape": [1, 1, 28, 28],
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
    }
    m = build_model_from_config(config)
    wpath = "mnist_cnn_weights.npz"
    if not os.path.exists(wpath):
        st.error(f"Missing weights file: {wpath}. Train once, then refresh.")
        st.stop()
    m.load_weights(wpath)
    return m

model = get_model()

# --------------------
# Session state
# --------------------
if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0
if "last_object_count" not in st.session_state:
    st.session_state.last_object_count = -1  # helps force reruns during drawing

# --------------------
# Helpers (no matplotlib figures; return RGBA tiles for st.image)
# --------------------
def norm01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    mn, mx = float(x.min()), float(x.max())
    return (x - mn) / (mx - mn + 1e-12)

def apply_cmap(gray01: np.ndarray, cmap="inferno") -> np.ndarray:
    """gray01: (H,W) or (N,H,W) in [0,1] -> uint8 RGBA."""
    m = cm.get_cmap(cmap)
    if gray01.ndim == 2:
        return (m(gray01) * 255).astype(np.uint8)
    elif gray01.ndim == 3:
        return (m(gray01) * 255).astype(np.uint8)
    raise ValueError("apply_cmap expects 2D or 3D")

def tile_feature_maps(fmaps: np.ndarray, max_maps=10, n_cols=4, pad=1, cmap="inferno") -> np.ndarray:
    """fmaps: (C,H,W) -> single RGBA tile (H_t, W_t, 4)."""
    C, H, W = fmaps.shape
    n = min(C, max_maps)
    n_rows = int(ceil(n / n_cols))
    # normalize each map separately
    maps = np.empty((n, H, W), dtype=np.float32)
    for i in range(n):
        maps[i] = norm01(fmaps[i])
    maps_rgba = apply_cmap(maps, cmap=cmap)  # (n,H,W,4)
    tile_h = n_rows * H + (n_rows - 1) * pad
    tile_w = n_cols * W + (n_cols - 1) * pad
    canvas = np.zeros((tile_h, tile_w, 4), dtype=np.uint8)
    idx = 0
    for r in range(n_rows):
        for c in range(n_cols):
            if idx >= n:
                break
            y0 = r * (H + pad)
            x0 = c * (W + pad)
            canvas[y0:y0+H, x0:x0+W] = maps_rgba[idx]
            idx += 1
    return canvas

def dense_vector_heat(vec: np.ndarray, cmap="inferno") -> np.ndarray:
    """vec: (D,) -> near-square heatmap (H,W,4)."""
    D = vec.shape[0]
    side = int(np.ceil(np.sqrt(D)))
    pad = np.zeros(side*side, dtype=np.float32)
    pad[:D] = vec.astype(np.float32)
    mat = pad.reshape(side, side)
    return apply_cmap(norm01(mat), cmap=cmap)

# --------------------
# Layout: Left (2x width; split into two subcolumns) | Middle | Right
# --------------------
col_left, col_main, col_right = st.columns([2, 1, 1])

# --------------------
# Middle: canvas + controls + prediction
# --------------------
with col_main:
    st.header("Draw a digit")

    ctrl1, ctrl2 = st.columns([1, 1])
    with ctrl1:
        tool = st.radio("Tool", ["Pen", "Eraser"], horizontal=True)
    with ctrl2:
        pen_size = st.slider("Pen size", 4, 40, 12, 1)

    if st.button("Clear"):
        st.session_state.canvas_key += 1
        st.rerun()

    stroke_color = "#FFFFFF" if tool == "Pen" else "#000000"

    canvas_result = st_canvas(
        fill_color="black",
        stroke_width=pen_size,
        stroke_color=stroke_color,
        background_color="black",
        width=280,
        height=280,
        drawing_mode="freedraw",
        key=f"canvas_{st.session_state.canvas_key}",
        display_toolbar=True,
        update_streamlit=True,   # tells the component to push updates while drawing
    )

    x = None
    json_objects = 0
    if canvas_result.image_data is not None:
        # Downsample to 28x28 grayscale
        img = Image.fromarray((canvas_result.image_data[:, :, 0]).astype(np.uint8))
        img = img.resize((28, 28), Image.Resampling.LANCZOS)
        arr28 = np.array(img).astype(np.float32) / 255.0
        x = arr28[None, None, :, :]

        # Quick forward for live prediction
        logits = model.forward(x, training=False)
        exps = np.exp(logits - np.max(logits))
        probs = exps / np.sum(exps)
        pred = int(np.argmax(probs))

        st.subheader(f"Prediction: {pred}")
        st.bar_chart(probs[0])

        # get object count (helps detect stroke-in-progress on some setups)
        if canvas_result.json_data is not None and "objects" in canvas_result.json_data:
            json_objects = len(canvas_result.json_data["objects"])

# --------------------
# Compute all visuals synchronously (always fresh)
# --------------------
layer_tiles = []
saliency_rgba = None
dense_proto_rgba = None

if x is not None:
    # Forward through all layers, collect activations
    outs = []
    y = x
    for layer in model.layers:
        y = layer.forward(y)
        outs.append((layer.__class__.__name__, y.copy()))

    # Layer tiles (exclude input)
    for name, y in outs:
        a = y[0]  # drop batch
        if a.ndim == 3:      # conv/pool
            tile = tile_feature_maps(a, max_maps=10, n_cols=4, pad=1, cmap="inferno")
            layer_tiles.append((name, tile))
        elif a.ndim == 1:    # dense
            tile = dense_vector_heat(a, cmap="inferno")
            layer_tiles.append((name, tile))

    # Saliency for predicted class
    dL = np.zeros_like(outs[-1][1], dtype=np.float32)
    dL[0, pred] = 1.0
    grad_in = model.backward(dL)[0, 0]
    saliency_rgba = apply_cmap(norm01(np.abs(grad_in)), cmap="gray")

    # Dense prototypes (first Dense layer), 2x4 mosaic
    dense = next((l for l in model.layers if l.__class__.__name__ == "Dense"), None)
    if dense is not None:
        W = dense.W.data
        D_in, D_out = W.shape
        side = int(np.sqrt(D_in))
        if side * side == D_in:
            n = min(8, D_out)
            pad_px = 1
            mosaic = np.zeros((side*2 + pad_px, side*4 + 3*pad_px), dtype=np.float32)
            # find first Dense activation vector
            dense_idx = next(i for i, (nme, _) in enumerate(outs) if nme == "Dense")
            # acts_dense = outs[dense_idx][1][0]  # available if you want numeric overlays
            idx = 0
            for r in range(2):
                for c in range(4):
                    if idx >= n:
                        break
                    wj = W[:, idx].reshape(side, side)
                    wj = norm01(wj)
                    y0 = r*(side + pad_px)
                    x0 = c*(side + pad_px)
                    mosaic[y0:y0+side, x0:x0+side] = wj
                    idx += 1
            dense_proto_rgba = apply_cmap(mosaic, cmap="gray")

# --------------------
# Left: activations (two sub-columns)
# --------------------
with col_left:
    if x is not None:
        st.header("Activations")
        num_of_left_columns = 4
        cols = st.columns(num_of_left_columns)
        for i, (name, tile) in enumerate(layer_tiles):
            cols[i % num_of_left_columns].markdown(f"**{name}**")
            cols[i % num_of_left_columns].image(tile, use_container_width=True)

# --------------------
# Right: saliency + dense prototypes
# --------------------
with col_right:
    if saliency_rgba is not None:
        st.header("Plots")
        st.markdown("**Saliency (predicted class)**")
        st.image(saliency_rgba, use_container_width=True)
        if dense_proto_rgba is not None:
            st.markdown("**Dense prototypes**")
            st.image(dense_proto_rgba, use_container_width=True)

# --------------------
# (Optional) Force quick reruns while drawing
# --------------------
# Some setups only emit a rerun at stroke end; this helps refresh mid-stroke by watching object count.
if canvas_result is not None and canvas_result.json_data is not None:
    obj_count = len(canvas_result.json_data.get("objects", []))
    if obj_count != st.session_state.last_object_count:
        st.session_state.last_object_count = obj_count
        # No need to call st.experimental_rerun() explicitly; the canvas should already trigger reruns.
        # Leaving this hook here for clarity; uncomment if your setup still doesn't refresh fast enough.
        # st.experimental_rerun()
