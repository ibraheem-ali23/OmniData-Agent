"""Streamlit interface. Run with: streamlit run app.py"""

import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from omnidata.agent import OmniDataAgent
from omnidata.config import Settings
from omnidata.pdf_index import PdfIndex, sentence_transformer
from omnidata.tables import TableStore
from ui import ask, explore, quality, style

load_dotenv()
st.set_page_config(
    page_title="OmniData Agent", page_icon=str(style.ASSETS / "logo.svg"), layout="wide"
)
style.apply()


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
        with st.expander(f"{table.file} · {table.rows:,} rows", icon=":material/table:"):
            st.caption(f"SQL table: `{table.name}`")
            columns = [
                {"Column": c.name, "Meaning": c.description or c.type} for c in table.columns
            ]
            st.dataframe(pd.DataFrame(columns), hide_index=True)
    for name, pages in agent.pdfs.pages().items():
        style.file_row(name, f"{pages} pages")
    if not agent.tables.tables and not agent.pdfs.pages():
        st.write("No files yet. Add a PDF, CSV or Excel file.")
    for name, error in {**agent.tables.errors, **agent.pdfs.errors}.items():
        st.warning(f"{name}: {error}")


settings = Settings.from_env()
st.logo(str(style.ASSETS / "wordmark.svg"), icon_image=str(style.ASSETS / "logo.svg"), size="large")

if not settings.groq_api_key:
    st.title("OmniData Agent")
    st.error("Add your GROQ_API_KEY to a .env file first (see .env.example).")
    st.stop()

agent = get_agent(settings)
st.session_state.setdefault("thread_id", str(uuid.uuid4()))
st.session_state.setdefault("history", [])
st.session_state.setdefault("saved_uploads", set())


def ask_page() -> None:
    ask.render(agent, settings)


def explore_page() -> None:
    explore.render(agent.tables)


page = st.navigation(
    [
        st.Page(ask_page, title="Ask", icon=":material/forum:", default=True),
        st.Page(explore_page, title="Explore", icon=":material/query_stats:", url_path="explore"),
        st.Page(quality.render, title="Quality", icon=":material/fact_check:", url_path="quality"),
    ],
    position="top",
)

with st.sidebar:
    if st.button("New chat", icon=":material/add_comment:", width="stretch"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.history = []
    st.subheader("Files", anchor=False)
    if settings.allow_uploads:
        save_uploads(settings.documents_dir)
    with st.spinner("Reading files..."):
        agent.refresh()
    show_files(agent)
    st.caption(f"Model: {settings.model.split('/')[-1]}")

page.run()
