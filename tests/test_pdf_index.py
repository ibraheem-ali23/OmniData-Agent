import pytest
from conftest import fake_embed

from omnidata import pdf_index
from omnidata.pdf_index import PdfIndex


@pytest.fixture
def make_index(folder, tmp_path, monkeypatch):
    """Build indexes over text files that stand in for PDFs, with pages split by '|'."""
    embedded = []
    monkeypatch.setattr(pdf_index, "read_pages", lambda p: p.read_text("utf-8").split("|"))

    def embed(texts, is_query=False):
        embedded.extend(texts)
        return fake_embed(texts)

    def make(model_name="fake"):
        return PdfIndex(folder, tmp_path / "index", embed, model_name)

    make.embedded = embedded
    return make


def test_results_carry_file_and_page(make_index, folder, write):
    write(folder / "guide.pdf", "zzzz zzzz|heart rate|qqqq")
    index = make_index()
    index.refresh()
    passage = index.search("heart rate", k=1)[0]
    assert (passage.source, passage.page, passage.text) == ("guide.pdf", 2, "heart rate")


def test_changed_and_deleted_files_leave_nothing_behind(make_index, folder, write):
    guide = folder / "guide.pdf"
    write(guide, "old text")
    index = make_index()
    index.refresh()
    write(guide, "new text")
    index.refresh()
    assert [p.text for p in index.search("text")] == ["new text"]

    guide.unlink()
    index.refresh()
    assert index.search("text") == []


def test_unchanged_files_are_not_embedded_again(make_index, folder, write):
    write(folder / "guide.pdf", "some text")
    make_index().refresh()
    make_index.embedded.clear()
    make_index().refresh()  # a new process opening the same index
    assert make_index.embedded == []


def test_interrupted_indexing_is_repaired(make_index, folder, write):
    write(folder / "guide.pdf", "one|two|three")
    index = make_index()
    index.refresh()
    first = index._collection.get()["ids"][0]
    index._collection.delete(ids=[first])

    reopened = make_index()
    reopened.refresh()
    assert {p.page for p in reopened.search("one")} == {1, 2, 3}


def test_each_embedding_model_has_its_own_index(make_index, folder, write):
    write(folder / "guide.pdf", "some text")
    make_index("model-a").refresh()
    other = make_index("model-b")
    assert other.search("text") == []
    other.refresh()
    assert len(other.search("text")) == 1


def test_scanned_pdf_is_reported(make_index, folder, write):
    write(folder / "scan.pdf", "")
    index = make_index()
    index.refresh()
    assert "scanned" in index.errors["scan.pdf"]
    assert index.file_names() == []
