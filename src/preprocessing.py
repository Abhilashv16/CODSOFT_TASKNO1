
import pandas as pd


def combine_title_and_plot(data: pd.DataFrame) -> list[str]:
    """
    Combine movie titles and plot descriptions into a single text input.

    Returns:
        List of combined movie text strings.
    """
    required_columns = {"title", "plot"}

    if not required_columns.issubset(data.columns):
        missing = required_columns - set(data.columns)
        raise ValueError(f"Missing required columns: {missing}")

    titles = data["title"].fillna("").astype(str).str.strip()
    plots = data["plot"].fillna("").astype(str).str.strip()

    combined_text = titles + " " + plots

    return combined_text.str.strip().tolist()
