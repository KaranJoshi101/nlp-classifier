"""Exploratory analysis helpers for the disaster tweet dataset."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer

from .preprocessing import preprocess_series


def add_text_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with reproducible text-length features."""

    result = frame.copy()
    text = result["text"].fillna("").astype(str)
    result["text_length"] = text.str.len()
    result["word_count"] = text.str.split().str.len()
    return result


def class_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize target counts and percentages."""

    counts = frame["target"].value_counts(dropna=False).sort_index()
    return pd.DataFrame(
        {"count": counts, "percentage": (counts / len(frame) * 100).round(2)}
    )


def most_frequent_ngrams(
    texts: Iterable[str], *, ngram_range: tuple[int, int] = (1, 1), top_n: int = 20
) -> pd.DataFrame:
    """Return the most frequent n-grams from a collection of texts."""

    vectorizer = CountVectorizer(
        preprocessor=lambda value: preprocess_series([value]).iloc[0],
        tokenizer=None,
        token_pattern=r"(?u)\b\w[\w']+\b",
        ngram_range=ngram_range,
        min_df=1,
    )
    matrix = vectorizer.fit_transform(texts)
    counts = matrix.sum(axis=0).A1
    terms = vectorizer.get_feature_names_out()
    result = pd.DataFrame({"ngram": terms, "count": counts})
    return result.sort_values(["count", "ngram"], ascending=[False, True]).head(top_n)


def save_eda_figures(
    frame: pd.DataFrame, output_directory: str | Path
) -> list[Path]:
    """Save core EDA plots and return the generated paths."""

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    data = add_text_features(frame)
    sns.set_theme(style="whitegrid")
    paths: list[Path] = []

    class_path = output / "target_distribution.png"
    plt.figure(figsize=(6, 4))
    sns.countplot(data=data, x="target", hue="target", legend=False)
    plt.title("Distribution of Disaster Tweet Labels")
    plt.xlabel("Target (1 = real disaster)")
    plt.ylabel("Number of tweets")
    plt.tight_layout()
    plt.savefig(class_path, dpi=150)
    plt.close()
    paths.append(class_path)

    length_path = output / "tweet_length_by_class.png"
    plt.figure(figsize=(8, 5))
    sns.histplot(
        data=data,
        x="text_length",
        hue="target",
        bins=40,
        element="step",
        stat="density",
        common_norm=False,
    )
    plt.title("Tweet Character Length by Class")
    plt.xlabel("Characters")
    plt.ylabel("Density")
    plt.tight_layout()
    plt.savefig(length_path, dpi=150)
    plt.close()
    paths.append(length_path)

    return paths
