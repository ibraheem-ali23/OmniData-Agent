"""Run the real Streamlit script with a stand-in agent, so no model or API key is needed."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import omnidata.agent
from omnidata.agent import Answer, Step
from omnidata.charts import Chart
from omnidata.pdf_index import Passage
from omnidata.tables import QueryResult, TableStore

DATA = QueryResult("SELECT 1", ["sex", "chol"], [["female", 261.3], ["male", 239.3]], False)


class StandInAgent:
    def __init__(self, folder):
        self.tables = TableStore(folder)
        self.pdfs = type("Pdfs", (), {"errors": {}, "file_names": lambda self: ["guide.pdf"]})()

    def refresh(self):
        self.tables.refresh()

    def ask(self, question, thread_id):
        if question == "fail":
            raise RuntimeError("boom")
        steps = [
            Step("search_documents", "limit", [Passage("guide.pdf", 9, "140")]),
            Step("query_tables", "SELECT nope", None),
            Step("query_tables", "SELECT 1", DATA),
            Step("create_chart", "SELECT 1", Chart("bar", "Chol", "sex", "chol", None, DATA)),
        ]
        return Answer(f"answer to {question}", steps, corrected=["These numbers: 5."])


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
    assert "answer to one" in text and "answer to اتنين" in text
    assert "guide.pdf, p. 9" in [c.value for c in app.caption]


def test_example_buttons_ask_their_question(app):
    example = app.main.button[0]
    example.click().run()
    assert not app.exception
    assert f"answer to {example.label}" in [m.value for m in app.markdown]


def test_errors_are_shown_and_the_chat_goes_on(app):
    app.chat_input[0].set_value("fail").run()
    assert "boom" in app.error[0].value
    app.chat_input[0].set_value("one").run()
    assert not app.error
    assert "answer to one" in [m.value for m in app.markdown]


def test_new_chat_clears_history(app):
    app.chat_input[0].set_value("one").run()
    app.sidebar.button[0].click().run()
    assert "answer to one" not in [m.value for m in app.markdown]


def test_missing_key_is_explained(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", " ")
    monkeypatch.setattr(omnidata.agent, "create_agent", None)
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    assert "GROQ_API_KEY" in app.error[0].value
