import pytest

from omnidata.keywords import KeywordIndex
from omnidata.verify import cited_pages, find_problems


@pytest.mark.parametrize(
    ("text", "pages"),
    [
        ("Start at 140 (guide.pdf, p. 9).", {9}),
        ("See pages 9-10 and 28.", {9, 10, 28}),
        ("يبدأ العلاج عند 140 (ص. ٩، 19)", {9, 19}),
        ("حسب الصفحة 30", {30}),
        ("map. 12 patients", set()),
    ],
)
def test_cited_pages(text, pages):
    assert cited_pages(text) == pages


@pytest.mark.parametrize(
    "answer",
    [
        "There are **126** patients.",
        "عددهم ١٢٦ مريض",
        "The average is 246.3 (p. 9).",
        "That is 41.6% of them.",
        "1. First\n2. Second\n12. Twelfth: 1,234 rows in heart2024.csv",
        "It uses 3 groups.",
    ],
)
def test_supported_answers_pass(answer):
    evidence = ["n\n126\n", "avg\n246.264\n", "share\n0.41584\n", "total 1234"]
    assert find_problems(answer, evidence, {9}) == []


@pytest.mark.parametrize(
    "answer", ["There are 127 patients.", "The average is 246.4", "About 42.6%"]
)
def test_invented_numbers_are_caught(answer):
    problems = find_problems(answer, ["126", "246.264", "0.41584"], set())
    assert "not in any tool result" in problems[0]


def test_invented_page_is_caught():
    assert "[12]" in find_problems("Start at 140 (p. 9, 12)", ["140"], {9})[0]


def test_keyword_index_prefers_rare_exact_terms():
    index = KeywordIndex(["blood pressure and salt", "blood pressure 140 mmHg", "cholesterol"])
    assert index.rank("pressure 140", limit=5) == [1, 0]
    assert index.rank("unknown", limit=5) == []
    assert KeywordIndex([]).rank("x", limit=5) == []


def test_numbers_in_adjacent_table_cells_are_read_separately():
    evidence = ["reached,total,share\n50,303,16.5"]
    assert find_problems("50 of 303 patients (16.5%)", evidence, set()) == []
    assert find_problems("1,234 rows", ["1,234"], set()) == []
    assert "51" in find_problems("51 of 303 patients", evidence, set())[0]
