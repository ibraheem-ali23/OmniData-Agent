"""Streamlit interface. Run with: streamlit run app.py"""

import re
import uuid
from pathlib import Path

import groq
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.errors import GraphRecursionError

from omnidata.agent import Answer, OmniDataAgent
from omnidata.charts import Chart
from omnidata.config import Settings
from omnidata.pdf_index import PdfIndex, sentence_transformer
from omnidata.tables import QueryResult, TableStore

EXAMPLES = [
    "How many patients have a blood pressure that needs treatment according to WHO?",
    "ارسم متوسط الكوليسترول للمرضى والأصحاء حسب الجنس",
    "What is the recommended total cholesterol, and what share of our patients is above it?",
]
STYLE = """
<style>
[class*="st-key-rtl"] {direction: rtl; text-align: right;}
[class*="st-key-rtl"] :is(pre, code, [data-testid="stDataFrame"]) {direction: ltr;}
</style>
"""

load_dotenv()
st.set_page_config(page_title="OmniData Agent", page_icon="🔮")
st.html(STYLE)


@st.cache_resource(show_spinner="Loading the models and reading your files...")
def get_agent(settings: Settings) -> OmniDataAgent:
    settings.documents_dir.mkdir(exist_ok=True)
    agent = OmniDataAgent(
        model=ChatGroq(
            model=settings.model, api_key=settings.groq_api_key, temperature=0, timeout=60
        ),
        tables=TableStore(settings.documents_dir),
        pdfs=PdfIndex(
            settings.documents_dir,
            settings.index_dir,
            embed=sentence_transformer(settings.embedding_model),
            model_name=settings.embedding_model,
        ),
    )
    agent.refresh()
    return agent


def text_block(text: str) -> None:
    """Show text right-to-left when it contains Arabic."""
    direction = "rtl" if re.search(r"[\u0600-\u06FF]", text) else "ltr"
    st.container(key=f"{direction}-{uuid.uuid4().hex}").markdown(text)


def show_answer(answer: Answer) -> None:
    text_block(answer.text)
    for step in answer.steps:
        if isinstance(step.evidence, Chart):
            st.altair_chart(step.evidence.draw(), width="stretch")
    if answer.problems:
        st.warning("Check this answer: " + " ".join(answer.problems))
    if not answer.steps:
        return
    with st.expander("How I got this answer"):
        for step in answer.steps:
            show_step(step)
        if answer.corrected and not answer.problems:
            st.caption("The first draft was corrected. " + " ".join(answer.corrected))


def show_step(step) -> None:
    if step.tool == "search_documents":
        st.markdown(f"**Searched the PDFs for:** {step.query}")
        pages = dict.fromkeys((p.source, p.page) for p in step.evidence or [])
        st.caption(" · ".join(f"{name}, p. {page}" for name, page in pages) or "No matches")
        return
    st.code(step.query, language="sql")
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


def save_uploads(folder: Path) -> None:
    uploads = st.file_uploader(
        "Add files", type=["pdf", "csv", "xlsx"], accept_multiple_files=True, key="uploads"
    )
    for upload in uploads:
        # The widget returns the same files on every rerun; write each of them once.
        if upload.file_id not in st.session_state.saved_uploads:
            (folder / Path(upload.name).name).write_bytes(upload.getvalue())
            st.session_state.saved_uploads.add(upload.file_id)


def show_files(agent: OmniDataAgent) -> None:
    for table in agent.tables.tables:
        with st.expander(f"📊 {table.file} · {table.rows:,} rows"):
            st.caption(f"SQL table: `{table.name}`")
            columns = [
                {"Column": c.name, "Meaning": c.description or c.type} for c in table.columns
            ]
            st.dataframe(pd.DataFrame(columns), hide_index=True)
    for name in agent.pdfs.file_names():
        st.markdown(f"📄 {name}")
    if not agent.tables.tables and not agent.pdfs.file_names():
        st.write("No files yet. Add a PDF, CSV or Excel file.")
    for name, error in {**agent.tables.errors, **agent.pdfs.errors}.items():
        st.warning(f"{name}: {error}")


settings = Settings.from_env()

st.title("🔮 OmniData Agent")
st.caption("Ask questions across your PDFs, CSV and Excel files, in Arabic or English.")

if not settings.groq_api_key:
    st.error("Add your GROQ_API_KEY to a .env file first (see .env.example).")
    st.stop()

agent = get_agent(settings)
st.session_state.setdefault("thread_id", str(uuid.uuid4()))
st.session_state.setdefault("history", [])
st.session_state.setdefault("saved_uploads", set())

with st.sidebar:
    if st.button("New chat", width="stretch"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.history = []
    st.subheader("Files")
    if settings.allow_uploads:
        save_uploads(settings.documents_dir)
    with st.spinner("Reading files..."):
        agent.refresh()
    show_files(agent)

for question, answer in st.session_state.history:
    with st.chat_message("user"):
        text_block(question)
    with st.chat_message("assistant"):
        show_answer(answer)

question = st.chat_input("Ask a question about your files...")
examples = st.empty()
if not st.session_state.history and not question:
    with examples.container():
        for example in EXAMPLES:
            if st.button(example, width="stretch"):
                question = example
if question:
    examples.empty()
    with st.chat_message("user"):
        text_block(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                answer = agent.ask(question, st.session_state.thread_id)
        except Exception as exc:
            st.error(explain_error(exc, settings))
        else:
            show_answer(answer)
            st.session_state.history.append((question, answer))
