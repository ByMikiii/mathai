# MATHAI assignment

## Part 1: Backpropagation code

### 1. Prepare the input image

`example.png` is a grid of handwritten characters and for input [`3, 6, H, Q, S, M, B, 5, O, E`] it looks like this:

<p align="center">
  <img src="example.png" alt="Example handwritten-character grid" width="450">
</p>

### 2. Set up and convert the image

From the project directory, create and activate a virtual environment, install the
requirements, then run the converter:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python convert.py example.png
```

The converter uses the default 10 rows, 10 columns, and labels above. By default it saves each
cropped character as a centered, grayscale 28 × 28 PNG in `converted/<char>/<1-10>.png`.
It also creates `converted/dataset.npz`, containing the image data and labels for
training.

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `source` | Yes | — | Path to the input PNG grid. |
| `--output` | No | `converted` | Folder for converted images. |
| `--rows` | No | `10` | Number of character rows/classes. |
| `--columns` | No | `10` | Number of samples in each row. |
| `--labels` | No | `3 6 H Q S M B 5 O E` | Labels for rows, top to bottom. |
| `--npz` | No | `<output>/dataset.npz` | Path for the dataset archive. |

Example using all converter arguments:

```bash
python convert.py example.png --output converted --rows 10 --columns 10 \
  --labels 3 6 H Q S M B 5 O E --npz converted/dataset.npz
```

### 3. Train and evaluate

`main.py` needs the `.npz` dataset created by the converter to run:

```bash
python main.py
```

It trains the model, shows train/test loss and accuracy, and lists incorrect test
predictions.

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--npz` | No | `converted/dataset.npz` | Dataset archive created by the converter. |

Example using the dataset path:

```bash
python main.py --npz converted/dataset.npz
```

## Part 2: Handwritten calculation

The handwritten solution is provided in [handwritten.pdf](handwritten.pdf).

The handwritten calculation uses the 4–2–1 network from the assignment: four inputs,
two sigmoid hidden neurons, and one linear output. The loss is mean squared error.

| Parameter | Value |
| --- | --- |
| Inputs `x` | `(0.60, 0.50, 0.40, 0.20)` |
| Weights `W`, row 1 (to `h1`) | `(-0.40, 0.50, 0.30, -0.60)` |
| Weights `W`, row 2 (to `h2`) | `(-0.60, 0.50, -0.50, 0.40)` |
| Biases `b = (b1, b2)` | `(-0.04, 0.12)` |
| Output weights `v = (v1, v2)` | `(0.40, 0.10)` |
| Output bias `c` | `0.1` |
| Learning rate `α` | `0.05` |
| Target `y` | `0.2` |

Use the same input, target, and learning rate for both epochs; carry the updated
parameters from epoch 1 into epoch 2.
