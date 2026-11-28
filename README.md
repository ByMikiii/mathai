# mathai

## Part 1: Backpropagation code

The character labels, in order, are [`3`, `6`, `H`, `Q`, `S`, `M`, `B`, `5`, `O`, `E`]. `convert.py` takes a PNG image containing a grid of handwritten characters and
splits it into one class directory per row and one image per column. It converts each
cell to grayscale, crops and centers the character, and saves it on a white 28 × 28
pixel background. For example, a 10 × 10 grid produces files such as
`converted/H/1.png` through `converted/H/10.png`.

Run the converter with:

```bash
python convert.py handwriting.png --output converted \
  --rows 10 --columns 10 --labels 3 6 H Q S M B 5 O E
```

| Argument | Default | Description |
| --- | --- | --- |
| `source` | `---` (required) | Path to the source PNG grid. |
| `--output` | `converted` | Output directory for the class folders and images. |
| `--rows` | `10` | Number of character rows/classes in the sheet. |
| `--columns` | `10` | Number of samples in each row. |
| `--labels` | `3 6 H Q S M B 5 O E` | One folder label per row, from top to bottom. |
| `--npz` | `<output>/dataset.npz` | Output path for a compressed NumPy archive. By default it is created in the output directory. The archive contains flattened normalized images `X` (ink 1, background 0), 10-component one-hot targets `y`, the ordered `labels`, and `image_shape`. |

Each cell is converted into a 28 × 28 PNG, saved as
`<output>/<label>/<column>.png`.

## Part 2: Handwritten calculation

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