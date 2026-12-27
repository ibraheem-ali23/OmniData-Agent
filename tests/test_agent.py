import pytest
from conftest import fake_embed
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from omnidata.agent import HISTORY_TURNS, OmniDataAgent, recent_turns
from omnidata.pdf_index import PdfIndex
from omnidata.tables import TableStore


class ScriptedModel(BaseChatModel):
    """Plays back prepared replies and records what it was sent."""

    replies: list
    requests: list = []

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.requests.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"{name}-{args}"}])


@pytest.fixture
def make_agent(folder, tmp_path):
    def make(*replies):
        model = ScriptedModel(replies=list(replies), requests=[])
        pdfs = PdfIndex(folder, tmp_path / "index", fake_embed, "fake")
        return OmniDataAgent(model, TableStore(folder), pdfs), model

    return make


def test_failed_sql_goes_back_to_the_model_and_evidence_is_returned(make_agent):
    good = "SELECT count(*) AS n FROM heart WHERE chol > 250"
    agent, model = make_agent(
        call("query_tables", sql="SELECT nope FROM heart"),
        call("query_tables", sql=good),
        AIMessage("There are 2."),
    )
    answer = agent.ask("How many patients have chol over 250?", "t")

    assert answer.text == "There are 2."
    assert model.requests[1][-1].content.startswith("ERROR:")
    assert answer.steps[0].evidence is None
    assert (answer.steps[1].query, answer.steps[1].evidence.frame["n"][0]) == (good, 2)


def test_steps_are_reported_while_the_agent_works(make_agent):
    agent, _ = make_agent(
        call("query_tables", sql="SELECT count(*) AS n FROM heart WHERE chol > 250"),
        AIMessage("There are 99."),
        AIMessage("There are 2."),
    )
    seen = []
    agent.ask("How many?", "t", on_step=lambda step: seen.append(step.tool))
    assert seen == ["query_tables", "check"]


def test_every_sql_type_survives_the_conversation_memory(make_agent):
    sql = "SELECT DATE '2026-01-31' AS d, 1.50::DECIMAL(4,2) AS x, 2::HUGEINT ** 100 AS f, "
    sql += "170141183460469231731687303715884105727::HUGEINT AS big, [1, 2] AS items, NULL AS n"
    agent, _ = make_agent(call("query_tables", sql=sql), AIMessage("done"), AIMessage("ok"))
    row = agent.ask("types?", "t").steps[0].evidence.rows[0]
    assert (row[0], row[1], row[4], row[5]) == ("2026-01-31", "1.50", "[1, 2]", None)
    assert row[3] == "170141183460469231731687303715884105727"
    assert agent.ask("still there?", "t").text == "ok"


def test_conversation_is_remembered_per_thread(make_agent):
    agent, model = make_agent(AIMessage("Hi"), AIMessage("Ibrahim"), AIMessage("?"))
    agent.ask("My name is Ibrahim", "a")
    agent.ask("What is my name?", "a")
    assert "My name is Ibrahim" in [m.content for m in model.requests[1]]
    agent.ask("What is my name?", "b")
    assert "My name is Ibrahim" not in [m.content for m in model.requests[2]]


def test_files_added_mid_conversation_reach_the_prompt(make_agent, folder, write):
    agent, model = make_agent(AIMessage("a"), AIMessage("b"))
    agent.ask("hello", "t")
    write(folder / "sales.csv", "region,amount\nCairo,1\n")
    agent.ask("hello again", "t")
    prompts = [[m for m in r if isinstance(m, SystemMessage)] for r in model.requests]
    assert [len(p) for p in prompts] == [1, 1]
    assert "sales" not in prompts[0][0].content
    assert "sales" in prompts[1][0].content


def test_reply_language_follows_the_last_message(make_agent):
    agent, model = make_agent(AIMessage("a"), AIMessage("b"))
    agent.ask("إيه هو الـ reflection pattern؟", "t")
    agent.ask("How many patients are there?", "t")
    assert "is in Arabic" in model.requests[0][0].content
    assert "is NOT in Arabic" in model.requests[1][0].content


def test_untraceable_number_is_sent_back_once_and_corrected(make_agent):
    count = "SELECT count(*) AS n FROM heart WHERE chol > 250"
    agent, model = make_agent(
        call("query_tables", sql=count),
        AIMessage("2 patients, which is 66.7%."),
        call("query_tables", sql="SELECT 100.0 * count(*) FILTER (chol > 250) / 4 AS p FROM heart"),
        AIMessage("2 patients, which is 50%."),
    )
    answer = agent.ask("How many patients have chol over 250?", "t")
    assert "66.7" in model.requests[2][-1].content
    assert answer.text == "2 patients, which is 50%."
    assert "66.7" in answer.corrected[0]
    assert answer.problems == []
    assert len(answer.steps) == 2


def test_second_failure_is_reported_instead_of_looping(make_agent):
    agent, _ = make_agent(
        call("query_tables", sql="SELECT count(*) AS n FROM heart"),
        AIMessage("There are 77."),
        AIMessage("There are 78."),
    )
    answer = agent.ask("How many?", "t")
    assert answer.text == "There are 78."
    assert "78" in answer.problems[0]


def test_cited_page_must_have_been_retrieved(make_agent):
    agent, model = make_agent(AIMessage("Yes (guide.pdf, p. 12)."), AIMessage("I cannot confirm."))
    answer = agent.ask("Is it safe?", "t")
    assert "[12]" in model.requests[1][-1].content
    assert answer.text == "I cannot confirm."


def test_general_knowledge_is_not_blocked(make_agent):
    agent, _ = make_agent(AIMessage("Argentina won in 2022. This is not from your files."))
    assert not agent.ask("Who won the world cup?", "t").corrected


def test_chart_errors_go_back_to_the_model(make_agent):
    sql = "SELECT sex, avg(chol) AS chol FROM heart GROUP BY sex ORDER BY sex"
    good = {"sql": sql, "kind": "bar", "x": "sex", "y": "chol", "title": "Cholesterol"}
    agent, model = make_agent(
        call("create_chart", **{**good, "y": "nope"}),
        call("create_chart", **good),
        AIMessage("Shown."),
    )
    answer = agent.ask("Plot cholesterol by sex", "t")
    assert "Not in the query result" in model.requests[1][-1].content
    assert answer.steps[0].evidence is None
    assert answer.steps[1].evidence.draw().to_dict()["mark"]["type"] == "bar"


def test_chart_shows_labels_instead_of_codes(make_agent, folder, write):
    write(folder / "heart.columns.json", '{"sex": "0 = female, 1 = male"}')
    sql = "SELECT sex, avg(chol) AS chol FROM heart GROUP BY sex ORDER BY sex"
    ask = call("create_chart", sql=sql, kind="bar", x="sex", y="chol", title="Cholesterol")
    agent, _ = make_agent(ask, AIMessage("Shown."))
    chart = agent.ask("Plot cholesterol by sex", "t").steps[0].evidence
    assert chart.data.rows == [["female", 215], ["male", 275.5]]


def test_recent_turns_never_splits_a_tool_call_from_its_result():
    turn = [HumanMessage("q"), call("query_tables", sql="x"), ToolMessage("r", tool_call_id="1")]
    kept = recent_turns(turn * (HISTORY_TURNS + 3), HISTORY_TURNS)
    assert len(kept) == 3 * HISTORY_TURNS
    assert isinstance(kept[0], HumanMessage)
