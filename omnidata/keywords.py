"""BM25 keyword scoring: finds exact terms and numbers that embeddings tend to blur."""

import math
import re
from collections import Counter
from collections.abc import Sequence

K1, B = 1.2, 0.75


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class KeywordIndex:
    def __init__(self, texts: Sequence[str]):
        self._counts = [Counter(tokenize(text)) for text in texts]
        self._lengths = [counts.total() for counts in self._counts]
        self._average = sum(self._lengths) / len(self._lengths) if self._lengths else 0
        self._documents_with = Counter(term for counts in self._counts for term in counts)

    def rank(self, query: str, limit: int) -> list[int]:
        """Positions of the best matching texts, best first. Texts without a match are left out."""
        scores: Counter[int] = Counter()
        for term in set(tokenize(query)):
            found_in = self._documents_with.get(term, 0)
            if not found_in:
                continue
            rarity = math.log(1 + (len(self._counts) - found_in + 0.5) / (found_in + 0.5))
            for position, counts in enumerate(self._counts):
                if frequency := counts.get(term, 0):
                    length = 1 - B + B * self._lengths[position] / self._average
                    scores[position] += rarity * frequency * (K1 + 1) / (frequency + K1 * length)
        return [position for position, _ in scores.most_common(limit)]
