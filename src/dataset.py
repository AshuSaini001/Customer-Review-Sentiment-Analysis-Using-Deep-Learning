"""Dataset loading, inspection, and standardization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATASET_PATH = PROJECT_ROOT / "customer-reviews.csv"
PREPARED_DATASET_PATH = PROJECT_ROOT / "dataset" / "customer_reviews.csv"


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect review dataset schema, data quality, class balance, and length stats."""
    required_cols = {"review", "sentiment"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    review_series = df["review"]
    sentiment_series = df["sentiment"]

    missing_reviews = int(review_series.isna().sum())
    missing_sentiments = int(sentiment_series.isna().sum())
    empty_reviews = int((review_series.fillna("").astype(str).str.strip() == "").sum())
    exact_duplicates = int(df.duplicated().sum())
    duplicate_reviews = int(review_series.duplicated().sum())

    normalized_labels = sentiment_series.dropna().astype(str).str.strip().str.lower()
    class_counts = {str(k): int(v) for k, v in normalized_labels.value_counts().items()}

    word_counts = review_series.dropna().astype(str).str.split().str.len()
    length_stats = {
        "min_words": int(word_counts.min()) if len(word_counts) else 0,
        "mean_words": round(float(word_counts.mean()), 2) if len(word_counts) else 0.0,
        "median_words": int(word_counts.median()) if len(word_counts) else 0,
        "p95_words": int(word_counts.quantile(0.95)) if len(word_counts) else 0,
        "p99_words": int(word_counts.quantile(0.99)) if len(word_counts) else 0,
        "max_words": int(word_counts.max()) if len(word_counts) else 0,
    }

    summary: dict[str, Any] = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_reviews": missing_reviews,
        "missing_sentiments": missing_sentiments,
        "empty_reviews": empty_reviews,
        "exact_duplicates": exact_duplicates,
        "duplicate_reviews": duplicate_reviews,
        "class_counts": class_counts,
        "num_classes": len(class_counts),
        "length_stats": length_stats,
    }
    if "language" in df.columns:
        summary["languages"] = {
            str(k): int(v) for k, v in df["language"].value_counts(dropna=False).items()
        }
    return summary


def prepare_dataset(
    source_path: str | Path = RAW_DATASET_PATH,
    output_path: str | Path = PREPARED_DATASET_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw CSV, validate and standardize to (review, sentiment), and save."""
    source = Path(source_path)
    if not source.exists():
        raise FileNotFoundError(f"Source dataset not found: {source}")

    raw_df = pd.read_csv(source)
    raw_summary = inspect_dataset(raw_df)

    # Restrict to English if a language column is present with mixed languages
    df = raw_df.copy()
    if "language" in df.columns:
        df = df[df["language"].astype(str).str.strip().str.lower() == "english"]

    prepared = pd.DataFrame(
        {
            "review": df["review"].astype(str).str.strip(),
            "sentiment": df["sentiment"].astype(str).str.strip().str.lower(),
        }
    )

    # Drop any missing/empty reviews or invalid labels and duplicate review rows
    prepared = prepared[
        prepared["review"].notna()
        & (prepared["review"] != "")
        & (prepared["review"].str.lower() != "nan")
        & prepared["sentiment"].isin({"positive", "negative", "neutral"})
    ]
    prepared = prepared.drop_duplicates(subset=["review"]).reset_index(drop=True)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(out, index=False)

    prepared_summary = inspect_dataset(prepared)
    return prepared, {"raw": raw_summary, "prepared": prepared_summary}


def load_dataset(path: str | Path = PREPARED_DATASET_PATH) -> pd.DataFrame:
    """Load the standardized two-column (review, sentiment) dataset."""
    csv_path = Path(path)
    if not csv_path.exists():
        df, _ = prepare_dataset(RAW_DATASET_PATH, csv_path)
        return df
    df = pd.read_csv(csv_path)
    inspect_dataset(df)
    return df


if __name__ == "__main__":
    df_out, report = prepare_dataset()
    print("Prepared dataset saved to:", PREPARED_DATASET_PATH)
    print("Raw summary:", report["raw"])
    print("Prepared summary:", report["prepared"])
    print("\nSample rows:")
    print(df_out.head(5).to_string(index=False))
