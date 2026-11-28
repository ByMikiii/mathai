import argparse
from pathlib import Path

from PIL import Image, ImageOps

DEFAULT_LABELS = ("3", "6", "H", "Q", "S", "M", "B", "5", "O", "E")
DEFAULT_LETTER_SIZE = 20
DEFAULT_WIDTH = 28
DEFAULT_HEIGHT = 28
BACKGROUND_THRESHOLD = 200


def convert_cell(cell: Image.Image) -> Image.Image:
    grayscale = ImageOps.grayscale(cell)

    # grayscale isnt working properly when the background is not purely white (255), so apply treshold to spllit between black & white
    grayscale = grayscale.point(
        lambda value: 255 if value >= BACKGROUND_THRESHOLD else value
    )

    # this mask finds the letter
    foreground = grayscale.point(
        lambda value: 255 if value < BACKGROUND_THRESHOLD else 0
    )
    bbox = foreground.getbbox()

    if bbox is None:
        glyph = Image.new("L", (1, 1), 0)
    else:
        # little padding to prevent cutting off edge of letter
        padding = 2
        bbox = (
            max(0, bbox[0] - padding),
            max(0, bbox[1] - padding),
            min(grayscale.width, bbox[2] + padding),
            min(grayscale.height, bbox[3] + padding),
        )
        glyph = grayscale.crop(bbox)
        # fit the letter in 20x20
        glyph.thumbnail((DEFAULT_LETTER_SIZE, DEFAULT_LETTER_SIZE), Image.Resampling.LANCZOS)

    # fit 20x20 letter inside 28x28 image
    result = Image.new("L", (DEFAULT_WIDTH, DEFAULT_HEIGHT), 255)
    result.paste(glyph, ((DEFAULT_WIDTH - glyph.width) // 2, (DEFAULT_HEIGHT - glyph.height) // 2))
    return result


def convert(
    source: Path,
    output: Path,
    labels: tuple[str, ...],
    rows: int,
    columns: int,
) -> None:
    if rows < 1 or columns < 1:
        raise ValueError("rows and columns must be > 0")
    if len(labels) != rows:
        raise ValueError(
            f"expected {rows} labels, not {len(labels)}."
        )

    with Image.open(source) as sheet:
        sheet = ImageOps.grayscale(sheet)
        width, height = sheet.size

        # each row is one class & each is one sample
        for row, label in enumerate(labels):
            class_directory = output / label
            class_directory.mkdir(parents=True, exist_ok=True)

            for column in range(columns):
                # calculate each boundary so leftover pxls are included
                left = round(column * width / columns)
                top = round(row * height / rows)
                right = round((column + 1) * width / columns)
                bottom = round((row + 1) * height / rows)
                converted = convert_cell(sheet.crop((left, top, right, bottom)))
                converted.save(class_directory / f"{column + 1}.png")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="split grid from .png into class directories."
    )
    parser.add_argument("source", type=Path, help="path to .png")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("converted"),
        help="output directory (default- converted)",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=10,
        help="number of character rows in the sheet (default- 10)",
    )
    parser.add_argument(
        "--columns",
        type=int,
        default=10,
        help="number of cols in each row (default- 10)",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        metavar="LABEL",
        help="one label per row, from top to bottom (default: $DEFAULT_LABELS)",
    )
    args = parser.parse_args()

    # use the original labels if no arg
    labels = args.labels
    if labels is None:
        labels = list(DEFAULT_LABELS)

    try:
        convert(
            args.source,
            args.output,
            tuple(labels),
            rows=args.rows,
            columns=args.columns,
        )
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
