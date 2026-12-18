"""Text preprocessing and lexical overlap helpers (zero runtime NLTK downloads)."""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Iterable

DEFAULT_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
        "and", "or", "but", "if", "it", "this", "that", "i", "you", "do",
        "does", "did", "can", "could", "would", "should", "will", "have", "has",
    }
)


def load_stopwords(path: Path | str | None = None) -> set[str]:
    """Load stopwords from pickle if available, else fall back to built-in set."""
    if path is not None:
        p = Path(path)
        if p.exists():
            with p.open("rb") as f:
                words = pickle.load(f)
            return {str(w).lower().strip() for w in words}
    return set(DEFAULT_STOPWORDS)


def clean_text(text: str, stopwords: Iterable[str] | None = None) -> str:
    """Clean question text matching the training notebook's normalization rules."""
    if text is None:
        return ""
    s = str(text).lower()
    s = re.sub(r"\[math\].*?\[/math\]", " mathcontent ", s)
    s = re.sub(r"https?://\S+|www\.\S+", " url ", s)
    s = re.sub(r"[^a-z\s]", " ", s)

    tokens = re.findall(r"\b[a-z]+\b", s)
    sw = set(stopwords) if stopwords is not None else DEFAULT_STOPWORDS
    filtered = [tok for tok in tokens if tok not in sw]
    return " ".join(filtered)


def compute_lexical_overlap(q1_clean: str, q2_clean: str) -> dict[str, object]:
    """Compute interpretable shared-token and Jaccard overlap statistics."""
    set1 = set(q1_clean.split())
    set2 = set(q2_clean.split())
    shared = sorted(set1 & set2)
    union = set1 | set2
    jaccard = (len(shared) / len(union)) if union else 0.0

    return {
        "shared_words": shared,
        "shared_count": len(shared),
        "jaccard_similarity": round(jaccard, 4),
        "jaccard_percentage": round(jaccard * 100.0, 1),
    }
