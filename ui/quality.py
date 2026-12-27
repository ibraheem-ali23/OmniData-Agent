"""The Quality page: how this version compares with the first one, question by question."""

import altair as alt
import pandas as pd
import streamlit as st

from evals import grading
from ui import style

SYSTEMS = {"baseline": "First version", "new": "This version"}
COLORS = ["#6b808b", "#4ecdc4"]


def render() -> None:
    st.title("How good are the answers?", anchor=False)
    questions = grading.load_questions()
    results = {system: grading.load_results(system) for system in SYSTEMS}
    if any(len(rows) != len(questions) for rows in results.values()):
        st.info("The benchmark has not finished. Run `python -m evals.run` first.")
        return
    st.markdown(
        f"Both versions answered the same {len(questions)} questions with the same files and "
        "models. Code grades the answers, not another LLM."
    )

    old, new = (sum(row["correct"] for row in results[s].values()) for s in SYSTEMS)
    old_files, new_files = (
        sum(row["correct"] and grading.used_the_files(row) for row in results[s].values())
        for s in SYSTEMS
    )
    total = len(questions)
    cards = st.columns(3)
    cards[0].metric("Correct answers", f"{new}/{total}", f"{new - old:+} questions", border=True)
    cards[1].metric(
        "Correct and looked up in the files",
        f"{new_files}/{total}",
        f"{new_files - old_files:+} questions",
        border=True,
    )
    old_tokens, new_tokens = (
        sum(row["tokens"] for row in results[s].values()) / total for s in SYSTEMS
    )
    cards[2].metric(
        "Tokens per question",
        f"{new_tokens:,.0f}",
        f"{new_tokens - old_tokens:+,.0f}",
        delta_color="inverse",
        border=True,
    )

    st.altair_chart(_chart(results), width="stretch")
    with st.expander("How to read these numbers"):
        st.markdown(
            "- The benchmark is small, and its questions were written for this project.\n"
            "- A perfect score means the questions are too easy to show where this version fails.\n"
            "- Seven questions depend on what the `target` column means, which the first version "
            "was never told.\n"
            "- Half of the questions ran on `gpt-oss-20b` and half on `qwen3.8-27b`, once each."
        )

    st.subheader("Read the answers", anchor=False)
    question = st.selectbox(
        "Question", questions, format_func=lambda q: f"{q['id']} · {q['question']}"
    )
    for column, (system, name) in zip(st.columns(2), SYSTEMS.items(), strict=True):
        row = results[system][question["id"]]
        with column.container(border=True):
            mark = (
                ":green[:material/check_circle:]" if row["correct"] else ":red[:material/cancel:]"
            )
            st.markdown(f"{mark} **{name}**")
            style.text_block(row["answer"].strip() or "*(empty answer)*")


def _chart(results: dict[str, dict[str, dict]]) -> alt.LayerChart:
    rows = []
    for kind, label in grading.KINDS.items():
        for system, name in SYSTEMS.items():
            marks = [r["correct"] for r in results[system].values() if r["type"] == kind]
            text = f"{sum(marks)}/{len(marks)}"
            share = 100 * sum(marks) / len(marks)
            rows.append({"Questions": label, "Version": name, "Correct": share, "Score": text})
    names = list(SYSTEMS.values())
    base = alt.Chart(pd.DataFrame(rows)).encode(
        y=alt.Y("Questions:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
        yOffset=alt.YOffset("Version:N", sort=names),
        x=alt.X("Correct:Q", title="Correct answers, %", scale=alt.Scale(domain=[0, 108])),
        tooltip=["Questions:N", "Version:N", "Score:N"],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color("Version:N", title=None, scale=alt.Scale(domain=names, range=COLORS))
    )
    labels = base.mark_text(align="left", dx=6, color="#e6eef0").encode(text="Score:N")
    return (bars + labels).properties(height=300)
