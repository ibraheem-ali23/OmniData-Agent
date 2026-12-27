"""Run the real Streamlit script with a stand-in agent, so no model or API key is needed."""

import textwrap
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import omnidata.agent
from omnidata.agent import Answer, Step
from omnidata.charts import Chart
from omnidata.pdf_index import Passage
from omnidata.tables import QueryResult, TableStore
from ui import style

DATA = QueryResult("SELECT 1", ["sex", "chol"], [["female", 261.3], ["male", 239.3]], False)


class StandInAgent:
    def __init__(self, folder):
        self.tables = TableStore(folder)
        self.pdfs = type("Pdfs", (), {"errors": {}, "pages": lambda self: {"guide.pdf": 12}})()

    def refresh(self):
        self.tables.refresh()

    def ask(self, question, thread_id, on_step):
        on_step(Step("query_tables", "SELECT 1", None))
        if question == "fail":
            raise RuntimeError("boom")
        steps = [
            Step("search_documents", "limit", [Passage("guide.pdf", 9, "140")]),
            Step("query_tables", "SELECT nope", None),
            Step("query_tables", "SELECT 1", DATA),
            Step("create_chart", "SELECT 1", Chart("bar", "Chol", "sex", "chol", None, DATA)),
        ]
        return Answer(f"answer to {question} (guide.pdf, p. 9)", steps, corrected=["Numbers: 5."])


@pytest.fixture
def app(folder, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    script = Path(__file__).parent.parent / "app.py"
    source = script.read_text("utf-8").replace(
        "agent = get_agent(settings)", "agent = st.session_state.agent"
    )
    monkeypatch.syspath_prepend(script.parent)
    app = AppTest.from_string(source, default_timeout=30)
    app.session_state["agent"] = StandInAgent(folder)
    return app.run()


def test_question_is_answered_with_evidence_and_kept(app):
    app.chat_input[0].set_value("one").run()
    app.chat_input[0].set_value("اتنين").run()
    assert not app.exception
    text = [m.value for m in app.markdown]
    assert text.count("answer to one (guide.pdf, p. 9)") == 1
    assert "answer to اتنين (guide.pdf, p. 9)" in text
    assert "guide.pdf, p. 9" in [c.value for c in app.caption]


def test_example_buttons_ask_their_question(app):
    example = app.main.button[0]
    example.click().run()
    assert not app.exception
    assert f"answer to {example.label} (guide.pdf, p. 9)" in [m.value for m in app.markdown]


def test_errors_are_shown_and_the_chat_goes_on(app):
    app.chat_input[0].set_value("fail").run()
    assert "boom" in app.error[0].value
    app.chat_input[0].set_value("one").run()
    assert not app.error
    assert "answer to one (guide.pdf, p. 9)" in [m.value for m in app.markdown]


def test_new_chat_clears_history(app):
    app.chat_input[0].set_value("one").run()
    app.sidebar.button[0].click().run()
    assert not any("answer to one" in m.value for m in app.markdown)


def test_missing_key_is_explained(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", " ")
    monkeypatch.setattr(omnidata.agent, "create_agent", None)
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    assert "GROQ_API_KEY" in app.error[0].value


def test_trail_names_the_sources_and_the_check(monkeypatch):
    shown = []
    monkeypatch.setattr(style.st, "html", shown.append)
    search = Step("search_documents", "q", [Passage("<b>.pdf", 9, "140"), Passage("x.pdf", 3, "")])
    count = Step("query_tables", "SELECT 1", QueryResult("SELECT 1", ["n"], [[97]], False))
    style.trail(Answer("97 patients (p. 9)", [search, count, count]))
    assert "&lt;b&gt;.pdf, p. 9" in shown[0] and "x.pdf" not in shown[0]
    assert shown[0].count("</b>97<") == 1 and "Checked" in shown[0]

    style.trail(Answer("98 patients", [count], problems=["98"]))
    assert "could not be traced" in shown[1]
    style.trail(Answer("Hello"))
    assert len(shown) == 2


def test_explore_page_compares_groups():
    script = """
        from omnidata.config import ROOT
        from omnidata.tables import TableStore
        from ui import explore
        store = TableStore(ROOT / "documents")
        store.refresh()
        explore.render(store)
    """
    page = AppTest.from_string(textwrap.dedent(script), default_timeout=30).run()
    assert not page.exception and page.metric[0].value == "303"
    column, compare = page.selectbox
    column.select_index(4)
    compare.select_index(compare.options.index("target")).run()
    assert not page.exception and not page.error
    assert page.subheader[0].value == "What differs most between the two groups"
    column.select_index(2).run()  # a coded column is drawn as bars instead of a histogram
    assert not page.exception and not page.error


def test_quality_page_shows_both_versions():
    page = AppTest.from_string("from ui import quality; quality.render()", default_timeout=30)
    page.run()
    assert not page.exception
    assert [m.label for m in page.metric][0] == "Correct answers"
    assert page.metric[0].value.endswith("/30")
