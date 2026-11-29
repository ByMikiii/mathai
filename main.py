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
HIDDEN_LAYER_SIZE = 32
OUTPUT_LAYER_SIZE = 10


# keeping types wanst very smart idea :^) spent too much time and in the end its less readable :(((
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


def split_dataset(
    X: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    class_ids = np.argmax(y, axis=1)
    train_data = []
    test_data = []

    for class_id in range(y.shape[1]):
        data = np.flatnonzero(class_ids == class_id)
        rng.shuffle(data)
        split = int(len(data) * TRAIN_RATIO)
        train_data.extend(data[:split])
        test_data.extend(data[split:])

    return (
        X[train_data],
        X[test_data],
        y[train_data],
        y[test_data],
    )


def init_parameters(
    input_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    w1 = np.random.randn(input_size, HIDDEN_LAYER_SIZE)
    w2 = np.random.randn(HIDDEN_LAYER_SIZE, OUTPUT_LAYER_SIZE)
    b1 = np.zeros(HIDDEN_LAYER_SIZE)
    b2 = np.zeros(OUTPUT_LAYER_SIZE)
    return w1, b1, w2, b2


# forward propagation
def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def softmax(z: np.ndarray) -> np.ndarray:
    # potential overflow so subtract max val from all other
    z = z - np.max(z)
    denominator = 0
    for value in z:
        denominator += np.exp(value)

    probabilities = np.zeros_like(z, dtype=float)
    for index, value in enumerate(z):
        probabilities[index] = np.exp(value) / denominator

    return probabilities


def forward(
    x: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # matrix multi
    h1 = sigmoid(np.dot(x, w1) + b1)
    y_hat = softmax(np.dot(h1, w2) + b2)
    return h1, y_hat


# loss function
def cross_entropy_loss(y: np.ndarray, y_hat: np.ndarray) -> float:
    loss = 0
    for j in range(len(y)):
        loss -= y[j] * np.log(max(y_hat[j], 1e-15))
    return loss


def sgd(
    x: np.ndarray,
    y: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h1, y_hat = forward(x, w1, b1, w2, b2)

    dz2 = y_hat - y
    dw2 = np.outer(h1, dz2)
    db2 = dz2
    dz1 = np.dot(w2, dz2) * h1 * (1 - h1)
    dw1 = np.outer(x, dz1)
    db1 = dz1

    w1 = w1 - LEARNING_RATE * dw1
    b1 = b1 - LEARNING_RATE * db1
    w2 = w2 - LEARNING_RATE * dw2
    b2 = b2 - LEARNING_RATE * db2
    return w1, b1, w2, b2


def train(
    X: np.ndarray,
    y: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)

    for epoch in range(EPOCHS):
        data = np.arange(len(X))
        rng.shuffle(data)
        for index in data:
            w1, b1, w2, b2 = sgd(X[index], y[index], w1, b1, w2, b2)

        total_loss = 0.0
        for index, x in enumerate(X):
            _, y_hat = forward(x, w1, b1, w2, b2)
            total_loss += cross_entropy_loss(y[index], y_hat)
        if (epoch + 1) % 25 == 0:
            print(f"epoch {epoch + 1}/{EPOCHS}- train loss {total_loss / len(X)}")

    return w1, b1, w2, b2


def evaluate(
    X: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> tuple[float, float, int, list[str], list[str]]:
    total_loss = 0
    correct = 0
    expected_letters = []
    predicted_letters = []

    for index, x in enumerate(X):
        _, y_hat = forward(x, w1, b1, w2, b2)
        total_loss += cross_entropy_loss(y[index], y_hat)
        predicted_index = int(np.argmax(y_hat))
        expected_index = int(np.argmax(y[index]))
        correct += predicted_index == expected_index
        if predicted_index != expected_index:
            expected_letters.append(str(labels[expected_index]))
            predicted_letters.append(str(labels[predicted_index]))

    return (
        total_loss / len(X),
        correct / len(X),
        correct,
        expected_letters,
        predicted_letters,
    )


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
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    w1, b1, w2, b2 = init_parameters(X.shape[1])
    print(f"loaded {X.shape[0]} images from {labels.size} letters ('{args.npz}')")
    print(
        f"split- for X {len(X_train)} train/{len(X_test)} test, for y {len(y_train)} train/{len(y_test)} test"
    )
    print(f"init w & b- w1 {w1.shape}, b1 {b1.shape}, w2 {w2.shape}, b2 {b2.shape}")

    w1, b1, w2, b2 = train(X_train, y_train, w1, b1, w2, b2)
    train_loss, train_accuracy, train_correct, _, _ = evaluate(
        X_train, y_train, labels, w1, b1, w2, b2
    )
    test_loss, test_accuracy, test_correct, expected_letters, predicted_letters = (
        evaluate(X_test, y_test, labels, w1, b1, w2, b2)
    )

    print(
        f"train- loss {train_loss}, accuracy {train_accuracy:.2%} "
        f"({train_correct}/{len(X_train)})"
    )
    print(
        f"test- loss {test_loss}, accuracy {test_accuracy:.2%} "
        f"({test_correct}/{len(X_test)})"
    )
    for expected_letter, predicted_letter in zip(expected_letters, predicted_letters):
        print(f"expected/predicted- {expected_letter} -> {predicted_letter}")


if __name__ == "__main__":
    main()
