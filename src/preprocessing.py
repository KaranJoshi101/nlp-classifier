"""Text preprocessing shared by training, evaluation, and inference."""

from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<!\w)@\w+")
_WHITESPACE_RE = re.compile(r"\s+")
_REPEATED_PUNCTUATION_RE = re.compile(r"([!?.,])\1{2,}")


def preprocess_text(text: object, *, extensive: bool = False) -> str:
    """Normalize one tweet without discarding useful disaster-related signals.

    URLs and user mentions are represented by stable tokens. Hashtag markers are
    removed while retaining the hashtag's word, and negations are preserved.
    ``extensive=True`` additionally lowercases and limits repeated punctuation.
    """

    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    value = str(text)
    value = _URL_RE.sub(" URL ", value)
    value = _MENTION_RE.sub(" USER ", value)
    value = value.replace("#", "")
    value = _WHITESPACE_RE.sub(" ", value).strip()

    if extensive:
        value = value.lower()
        value = _REPEATED_PUNCTUATION_RE.sub(r"\1\1", value)

    return value


def preprocess_series(
    texts: Iterable[object] | pd.Series, *, extensive: bool = False
) -> pd.Series:
    """Apply :func:`preprocess_text` while preserving a pandas index."""

    series = texts if isinstance(texts, pd.Series) else pd.Series(texts)
    return series.map(lambda value: preprocess_text(value, extensive=extensive))
