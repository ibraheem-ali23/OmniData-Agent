"""The Ask page: a chat in which every answer carries its evidence."""

import groq
import streamlit as st
from langgraph.errors import GraphRecursionError

from omnidata.agent import Answer, OmniDataAgent, Step
from omnidata.charts import Chart
from omnidata.config import Settings
from omnidata.tables import QueryResult
from omnidata.verify import cited_pages
from ui import style

EXAMPLES = [
    ("both", "How many patients have a blood pressure that needs treatment according to WHO?"),
    ("table", "ارسم متوسط الكوليسترول للمرضى والأصحاء حسب الجنس"),
    ("doc", "Which foods does the NHLBI guide recommend for lowering LDL cholesterol?"),
]
EXAMPLE_TITLES = {
    "both": ":material/merge: PDF + table",
    "table": ":material/bar_chart: Table to chart",
    "doc": ":material/description: PDF",
}
AVATARS = {"user": ":material/person:", "assistant": ":material/merge:"}
PROGRESS = {
    "search_documents": "Searching the PDFs",
    "query_tables": "Querying the tables",
    "create_chart": "Drawing a chart",
    "check": "Correcting a draft that failed the evidence check",
}


def render(agent: OmniDataAgent, settings: Settings) -> None:
    for question, answer in st.session_state.history:
        show_turn(question, answer)

    question = st.chat_input("Ask about your files, in Arabic or English")
    welcome = st.empty()
    if not st.session_state.history and not question:
        with welcome.container():
            question = show_welcome(agent)
    if question:
        welcome.empty()
        answer_question(agent, settings, question)


def show_welcome(agent: OmniDataAgent) -> str | None:
    with st.container(key="hero"):
        words, art = st.columns([1, 1.1], gap="medium", vertical_alignment="center")
        with words:
            st.title("One question across your documents and tables", anchor=False)
            st.markdown(
                "The agent reads the PDFs, runs SQL on the tables, and shows the page and the "
                "query behind every answer."
            )
        with art:
            style.picture(
                "flow.svg",
                "hero-art",
                "A limit in a PDF and the rows of a table lead to one checked answer",
            )

    tables, pages = agent.tables.tables, agent.pdfs.pages()
    facts = {
        "Tables": len(tables),
        "Rows": sum(table.rows for table in tables),
        "PDF files": len(pages),
        "Pages indexed": sum(pages.values()),
    }
    with st.container(key="facts"):
        for column, (label, value) in zip(st.columns(4), facts.items(), strict=True):
            column.metric(label, f"{value:,}", border=True)

    chosen = None
    for column, (kind, example) in zip(st.columns(3), EXAMPLES, strict=True):
        with column:
            st.caption(EXAMPLE_TITLES[kind])
            if st.button(example, key=f"example-{kind}", width="stretch"):
                chosen = example
    return chosen


def answer_question(agent: OmniDataAgent, settings: Settings, question: str) -> None:
    with st.chat_message("user", avatar=AVATARS["user"]):
        style.text_block(question)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        progress = st.empty()
        with progress.container():
            status = st.status("Reading the question", expanded=True)

        def on_step(step: Step) -> None:
            status.update(label=PROGRESS.get(step.tool, step.tool))
            if step.query:
                status.code(step.query, language="sql" if step.tool != "search_documents" else None)

        try:
            answer = agent.ask(question, st.session_state.thread_id, on_step)
        except Exception as exc:
            progress.empty()
            st.error(explain_error(exc, settings))
            return
        progress.empty()
        show_answer(answer)
    st.session_state.history.append((question, answer))


def show_turn(question: str, answer: Answer) -> None:
    with st.chat_message("user", avatar=AVATARS["user"]):
        style.text_block(question)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        show_answer(answer)


def show_answer(answer: Answer) -> None:
    style.text_block(answer.text)
    for step in answer.steps:
        if isinstance(step.evidence, Chart):
            st.altair_chart(step.evidence.draw(), width="stretch")
    style.trail(answer)
    if answer.problems:
        st.warning("Check this answer: " + " ".join(answer.problems))
    if not answer.steps:
        return
    with st.expander("How I got this answer"):
        for step in answer.steps:
            show_step(step, cited_pages(answer.text))
        if answer.corrected and not answer.problems:
            st.caption("The first draft was corrected. " + " ".join(answer.corrected))


def show_step(step: Step, cited: set[int]) -> None:
    if step.tool == "search_documents":
        st.markdown(f"**Searched the PDFs for:** {step.query}")
        passages = step.evidence or []
        pages = dict.fromkeys((p.source, p.page) for p in passages)
        st.caption(" · ".join(f"{name}, p. {page}" for name, page in pages) or "No matches")
        for passage in passages:
            if passage.page in cited:
                with st.container(border=True):
                    st.caption(f"{passage.source}, p. {passage.page}")
                    st.text(" ".join(passage.text.split()))
        return
    st.code(step.query, language="sql", wrap_lines=True)
    data = step.evidence.data if isinstance(step.evidence, Chart) else step.evidence
    if isinstance(data, QueryResult):
        st.dataframe(data.frame, hide_index=True)
    else:
        st.caption("This attempt failed, so the agent tried again.")


def explain_error(exc: Exception, settings: Settings) -> str:
    if isinstance(exc, groq.AuthenticationError):
        return "Groq rejected the API key. Check GROQ_API_KEY in your .env file."
    if isinstance(exc, groq.NotFoundError):
        return (
            f"The model `{settings.model}` is not available on Groq. Set OMNIDATA_MODEL to one of "
            "the [current models](https://console.groq.com/docs/models)."
        )
    if isinstance(exc, groq.RateLimitError):
        return "Groq's rate limit was reached. Wait a minute and try again."
    if isinstance(exc, groq.APIConnectionError):  # includes timeouts
        return "Groq did not answer. Check your internet connection and try again."
    if isinstance(exc, GraphRecursionError):
        return "The agent could not finish within its step limit. Try a more specific question."
    return f"Something went wrong: {exc}"
