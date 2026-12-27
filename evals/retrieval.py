"""Measure PDF search on its own. Needs no API key.

    python -m evals.retrieval

A question counts as found when a page that answers it is among the first five passages.
"""

import argparse
import json
from pathlib import Path

from omnidata.config import Settings
from omnidata.pdf_index import PdfIndex, sentence_transformer

HERE = Path(__file__).parent
TOP = 5


def score(search, cases: list[dict], language: str) -> str:
    found, reciprocal = 0, 0.0
    for case in cases:
        for rank, passage in enumerate(search(case[language], k=TOP), start=1):
            if passage.source == case["file"] and passage.page in case["pages"]:
                found += 1
                reciprocal += 1 / rank
                break
    return f"{found}/{len(cases)} | {reciprocal / len(cases):.2f}"


def main() -> None:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=settings.embedding_model)
    model = parser.parse_args().model
    index = PdfIndex(settings.documents_dir, settings.index_dir, sentence_transformer(model), model)
    index.refresh()
    cases = json.loads((HERE / "retrieval.json").read_text("utf-8"))
    print(f"{model}\n")
    print(f"| Question language | Search | Found in top {TOP} | MRR |")
    print("| --- | --- | --- | --- |")
    for language, name in (("en", "English"), ("ar", "Arabic")):
        print(f"| {name} | embeddings | {score(index.search_by_meaning, cases, language)} |")
        print(f"| {name} | hybrid | {score(index.search, cases, language)} |")


if __name__ == "__main__":
    main()
