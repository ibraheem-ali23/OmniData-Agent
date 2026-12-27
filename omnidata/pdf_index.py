"""Index PDF files and search them, keeping the page number of every passage.

Search is hybrid: embeddings (Chroma) find passages with a similar meaning, BM25 finds exact terms,
and reciprocal rank fusion merges the two rankings.
"""

import hashlib
import threading
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from omnidata.keywords import KeywordIndex

ADD_BATCH = 256
CANDIDATES = 30  # how many passages each method proposes before the rankings are merged
RANK_OFFSET = 60  # the usual constant in reciprocal rank fusion


class Embedder(Protocol):
    def __call__(self, texts: Sequence[str], is_query: bool = False) -> list[list[float]]: ...


@dataclass(frozen=True)
class Passage:
    source: str
    page: int
    text: str


def sentence_transformer(model_name: str) -> Embedder:
    """Load a local embedding model (downloaded on first use, then cached)."""
    from sentence_transformers import SentenceTransformer  # slow import, only needed here

    model = SentenceTransformer(model_name)
    # The E5 family was trained with these markers and searches badly without them.
    query_mark, passage_mark = ("query: ", "passage: ") if "e5" in model_name.lower() else ("", "")

    def embed(texts: Sequence[str], is_query: bool = False) -> list[list[float]]:
        mark = query_mark if is_query else passage_mark
        return model.encode([mark + text for text in texts], normalize_embeddings=True).tolist()

    return embed


def read_pages(path: Path) -> list[str]:
    return [page.extract_text() or "" for page in PdfReader(path).pages]


class PdfIndex:
    """A persistent vector index that follows the PDF files in a folder."""

    def __init__(self, folder: Path, index_dir: Path, embed: Embedder, model_name: str):
        self.folder = Path(folder)
        self.embed = embed
        self.errors: dict[str, str] = {}
        self._lock = threading.Lock()
        self._fingerprint: tuple | None = None
        self._passages: dict[str, Passage] = {}
        self._ids: list[str] = []
        self._keywords = KeywordIndex([])
        self._splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)

        Path(index_dir).mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(
            path=str(index_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )
        # Vectors from different models are not comparable, so each model gets its own collection.
        suffix = hashlib.sha256(model_name.encode()).hexdigest()[:12]
        self._collection = client.get_or_create_collection(
            f"pdf_{suffix}", metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def refresh(self) -> None:
        """Index new or changed PDFs and drop deleted ones; unchanged files are left alone."""
        with self._lock:
            files = sorted(p for p in self.folder.glob("*") if p.suffix.lower() == ".pdf")
            fingerprint = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in files)
            if fingerprint == self._fingerprint:
                return

            wanted = {_file_id(path): path for path in files}
            stored = self._collection.get(include=["metadatas"])["metadatas"] or []
            # A file is only trusted if all of its chunks arrived, in case indexing was cut short.
            counts: dict[str, int] = {}
            totals: dict[str, int] = {}
            for meta in stored:
                counts[meta["file_id"]] = counts.get(meta["file_id"], 0) + 1
                totals[meta["file_id"]] = meta["chunks"]
            complete = {f for f in counts if counts[f] == totals[f]}

            for file_id in counts.keys() - (wanted.keys() & complete):
                self._collection.delete(where={"file_id": file_id})

            errors: dict[str, str] = {}
            for file_id in wanted.keys() - complete:
                path = wanted[file_id]
                try:
                    if not self._add(file_id, path):
                        errors[path.name] = "No text found (it may be a scanned PDF)."
                except Exception as exc:  # one broken file must not hide the others
                    errors[path.name] = str(exc)
            self.errors = errors

            rows = self._collection.get(include=["documents", "metadatas"])
            self._passages = {
                chunk_id: Passage(source=meta["source"], page=meta["page"], text=text)
                for chunk_id, text, meta in zip(
                    rows["ids"], rows["documents"], rows["metadatas"], strict=True
                )
            }
            self._ids = list(self._passages)
            self._keywords = KeywordIndex([p.text for p in self._passages.values()])
            self._fingerprint = fingerprint

    def file_names(self) -> list[str]:
        """Names of the PDFs that can actually be searched."""
        names = [name for name, *_ in self._fingerprint or ()]
        return [name for name in names if name not in self.errors]

    def pages(self) -> dict[str, int]:
        """How many pages with text each searchable PDF has."""
        found = {(passage.source, passage.page) for passage in self._passages.values()}
        return dict(sorted(Counter(source for source, _ in found).items()))

    def search(self, query: str, k: int = 5) -> list[Passage]:
        by_meaning = self._rank_by_meaning(query, CANDIDATES)
        by_keywords = [self._ids[i] for i in self._keywords.rank(query, CANDIDATES)]
        scores: dict[str, float] = {}
        for ranking in (by_meaning, by_keywords):
            for rank, chunk_id in enumerate(ranking):
                scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (RANK_OFFSET + rank)
        best = sorted(scores, key=scores.get, reverse=True)[:k]
        return [self._passages[chunk_id] for chunk_id in best]

    def search_by_meaning(self, query: str, k: int = 5) -> list[Passage]:
        """Embeddings only; used to measure what the keyword ranking adds."""
        return [self._passages[chunk_id] for chunk_id in self._rank_by_meaning(query, k)]

    def _rank_by_meaning(self, query: str, limit: int) -> list[str]:
        if not self._ids:
            return []
        found = self._collection.query(
            query_embeddings=self.embed([query], is_query=True),
            n_results=min(limit, len(self._ids)),
            include=[],
        )
        return found["ids"][0]

    def _add(self, file_id: str, path: Path) -> int:
        chunks = [
            (number, chunk)
            for number, text in enumerate(read_pages(path), start=1)
            for chunk in self._splitter.split_text(text)
        ]
        for start in range(0, len(chunks), ADD_BATCH):
            batch = chunks[start : start + ADD_BATCH]
            texts = [text for _, text in batch]
            self._collection.add(
                ids=[f"{file_id}:{start + i}" for i in range(len(batch))],
                documents=texts,
                embeddings=self.embed(texts),
                metadatas=[
                    {
                        "file_id": file_id,
                        "source": path.name,
                        "page": number,
                        "chunks": len(chunks),
                    }
                    for number, _ in batch
                ],
            )
        return len(chunks)


def _file_id(path: Path) -> str:
    """Identify a file by name and content, so touching it does not trigger a re-index."""
    digest = hashlib.sha256(path.name.encode())
    digest.update(path.read_bytes())
    return digest.hexdigest()[:24]
