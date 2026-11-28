# standard libs
import argparse
from pathlib import Path

# logic
import numpy as np

EPOCHS = 300
LEARNING_RATE = 0.1
SEED = 42
TRAIN_RATIO = 0.8
TEST_RATIO = 1 - TRAIN_RATIO


def load_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"dataset '{path}' wasnt found")

    with np.load(path, allow_pickle=False) as dataset:
        required = {"X", "y", "labels"}
        if required - set(dataset.files):
            raise ValueError("dataset doesnt follow required structure")

        X = dataset["X"]
        y = dataset["y"]
        labels = dataset["labels"]

    return X, y, labels


# forward propagation


# loss function


def main() -> None:
    parser = argparse.ArgumentParser(
        description="backpropagation for handwritten letetrs"
    )
    parser.add_argument(
        "--npz",
        type=Path,
        default=Path("converted/dataset.npz"),
        help="dataset archive path (default: converted/dataset.npz)",
    )
    args = parser.parse_args()

    np.random.seed(SEED)
    X, y, labels = load_dataset(args.npz)
    print(f"loaded {X.shape[0]} images from {labels.size} letters ('{args.npz}')")


if __name__ == "__main__":
    main()
