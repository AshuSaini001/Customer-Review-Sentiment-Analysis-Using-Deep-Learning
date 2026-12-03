"""Reusable text cleaning and negation-preserving preprocessing utilities."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Iterable

import pandas as pd
from nltk.corpus import stopwords

# Negation and sentiment-reversing words that must NOT be stripped as stopwords.
NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "nor",
        "neither",
        "never",
        "none",
        "nothing",
        "nowhere",
        "hardly",
        "barely",
        "scarcely",
        "cannot",
        "without",
        "but",
        "however",
        "although",
        "though",
        "yet",
    }
)

# Common contractions expanded before punctuation removal so negations are preserved.
CONTRACTIONS: dict[str, str] = {
    "ain't": "is not",
    "aren't": "are not",
    "can't": "can not",
    "cannot": "can not",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "isn't": "is not",
    "mightn't": "might not",
    "mustn't": "must not",
    "needn't": "need not",
    "shan't": "shall not",
    "shouldn't": "should not",
    "wasn't": "was not",
    "weren't": "were not",
    "won't": "will not",
    "wouldn't": "would not",
    "i'm": "i am",
    "i've": "i have",
    "i'll": "i will",
    "i'd": "i would",
    "you're": "you are",
    "you've": "you have",
    "you'll": "you will",
    "you'd": "you would",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "they're": "they are",
    "they've": "they have",
    "we're": "we are",
    "we've": "we have",
    "he's": "he is",
    "she's": "she is",
    "what's": "what is",
    "who's": "who is",
    "let's": "let us",
}

_HTML_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_CONTRACTION_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(CONTRACTIONS, key=len, reverse=True)) + r")\b"
)
_GENERIC_NT_RE = re.compile(r"\b([a-z]+)n't\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")


@lru_cache(maxsize=2)
def get_stopwords(preserve_negations: bool = True) -> frozenset[str]:
    """Return English stopwords, optionally preserving negation words."""
    base_words = set(stopwords.words("english"))
    if preserve_negations:
        base_words -= NEGATION_WORDS
    return frozenset(base_words)


def _expand_contractions(text: str) -> str:
    """Expand common English contractions, keeping negations intact."""
    text = _CONTRACTION_RE.sub(lambda m: CONTRACTIONS[m.group(0)], text)
    return _GENERIC_NT_RE.sub(r"\1 not", text)


def clean_text(
    text: Any,
    remove_stopwords: bool = True,
    preserve_negations: bool = True,
) -> str:
    """Clean and normalize a single customer review string."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    cleaned = str(text).strip().lower()
    if not cleaned or cleaned == "nan":
        return ""

    cleaned = cleaned.replace("’", "'").replace("‘", "'")
    cleaned = _HTML_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _expand_contractions(cleaned)
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    if not cleaned:
        return ""

    if remove_stopwords:
        stop_set = get_stopwords(preserve_negations=preserve_negations)
        tokens = [tok for tok in cleaned.split() if tok not in stop_set]
        cleaned = " ".join(tokens)

    return cleaned


def preprocess_series(
    texts: Iterable[Any],
    remove_stopwords: bool = True,
    preserve_negations: bool = True,
) -> list[str]:
    """Clean an iterable of review strings using identical rules."""
    return [
        clean_text(
            item,
            remove_stopwords=remove_stopwords,
            preserve_negations=preserve_negations,
        )
        for item in texts
    ]


if __name__ == "__main__":
    samples = [
        "<p>This product is NOT good at all! Never buying again.</p>",
        "I don't think I'll purchase it again. http://example.com 😤",
        "It wasn't worth the money, but the shipping was fast.",
        "   ",
        None,
    ]
    for s in samples:
        print(f"RAW: {s!r}\n -> CLEAN: {clean_text(s)!r}")
