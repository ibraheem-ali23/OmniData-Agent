import os
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    documents = tmp_path / "documents"
    documents.mkdir()
    pd.DataFrame(
        {
            "age": [40, 55, 61, 70],
            "sex": [0, 1, 1, 0],
            "chol": [250, 251, 300, 180],
            " oldpeak ": [2.0, 2.0, 0.5, 1.0],
        }
    ).to_csv(documents / "heart.csv", index=False)
    return documents


@pytest.fixture
def write():
    """Write a file and give it a new timestamp, even on filesystems with coarse clocks."""
    clock = iter(range(2_000_000_000, 2_100_000_000))

    def _write(path: Path, text: str) -> None:
        path.write_text(text, encoding="utf-8")
        stamp = next(clock)
        os.utime(path, (stamp, stamp))

    return _write


def fake_embed(texts, is_query=False):
    """Bag of letters: enough for similar strings to land close together."""
    return [[text.lower().count(c) + 0.01 for c in "abcdefghijklmnopqrstuvwxyz"] for text in texts]
