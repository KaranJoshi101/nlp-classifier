import pandas as pd

from src.preprocessing import preprocess_series, preprocess_text


def test_preprocess_text_handles_missing_values_and_preserves_negation():
    assert preprocess_text(None) == ""
    assert preprocess_text(float("nan")) == ""
    assert "not safe" in preprocess_text("  NOT   safe  ").lower()


def test_preprocess_text_replaces_urls_mentions_and_retains_hashtag_word():
    result = preprocess_text("@user Visit https://example.com #earthquake")
    assert "USER" in result
    assert "URL" in result
    assert "earthquake" in result
    assert "#" not in result


def test_preprocess_series_preserves_index():
    values = pd.Series(["one", None], index=["a", "b"])
    result = preprocess_series(values)
    assert list(result.index) == ["a", "b"]
    assert result.loc["b"] == ""
