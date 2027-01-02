
from pathlib import Path

import pandas as pd


DATA_DIR = Path("Genre Classification Dataset")


def _load_file(filename: str, columns: list[str]) -> pd.DataFrame:
    """
    Load a dataset text file using the ::: delimiter.
    The final field (plot) can contain additional delimiters.
    """
    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    rows = []

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.rstrip("\r\n")

            if not line.strip():
                continue

            parts = line.split(" ::: ", len(columns) - 1)

            if len(parts) != len(columns):
                raise ValueError(
                    f"Invalid format in {filename}, line {line_number}. "
                    f"Expected {len(columns)} fields, got {len(parts)}."
                )

            rows.append([part.strip() for part in parts])

    return pd.DataFrame(rows, columns=columns)


def load_training_data() -> pd.DataFrame:
    """Load labelled training data."""
    return _load_file(
        "train_data.txt",
        ["id", "title", "genre", "plot"]
    )


def load_test_data() -> pd.DataFrame:
    """Load unlabelled test data."""
    return _load_file(
        "test_data.txt",
        ["id", "title", "plot"]
    )


def load_test_solution() -> pd.DataFrame:
    """Load labelled test data for final evaluation."""
    return _load_file(
        "test_data_solution.txt",
        ["id", "title", "genre", "plot"]
    )
