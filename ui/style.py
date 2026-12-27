"""Look and feel shared by every page.

One colour per kind of evidence, everywhere: amber for documents, blue for tables, teal for checked.
"""

import base64
import re
import uuid
from html import escape
from pathlib import Path

import streamlit as st

from omnidata.agent import Answer
from omnidata.charts import Chart
from omnidata.verify import cited_pages

BACKGROUND = "#0c1419"  # the same as in .streamlit/config.toml
ASSETS = Path(__file__).resolve().parent.parent / "assets"
CSS = """
<style>
:root {--doc: #e0a030; --table: #4a9df0; --ok: #4ecdc4; --warn: #e76624; --line: #22333d;
       --muted: #8fa3ad; --card: #131f26;}
[data-testid="stMainBlockContainer"] {max-width: 68rem; padding-top: 5rem;}
[class*="st-key-rtl"] {direction: rtl;}
[class*="st-key-rtl"] :is(p, li, th, td, h1, h2, h3, h4) {text-align: start;}
[class*="st-key-rtl"] :is(ul, ol) {padding: 0 1.5rem 0 0;}
[class*="st-key-rtl"] :is(pre, code, [data-testid="stDataFrame"]) {direction: ltr;}

.hero-art {width: 100%; border: 1px solid var(--line); border-radius: 1rem; display: block;}
.st-key-hero h1 {font-size: clamp(2rem, 4.2vw, 3rem); line-height: 1.12; text-wrap: balance;}
.st-key-hero p {color: var(--muted); font-size: 1.05rem; max-width: 34ch;}

[class*="st-key-example"] button {min-height: 7.5rem; padding: 1rem; align-items: flex-start;
  justify-content: flex-start; text-align: start; background: var(--card);
  border-top: 3px solid var(--tone, var(--ok)); transition: transform .15s, border-color .15s;}
[class*="st-key-example"] button:hover {transform: translateY(-3px);}
[class*="st-key-example-both"] {--tone: var(--ok);}
[class*="st-key-example-table"] {--tone: var(--table); direction: rtl;}
[class*="st-key-example-doc"] {--tone: var(--doc);}
[class*="st-key-example"] button p {white-space: normal;}

[data-testid="stMetric"] {background: var(--card);}

.trail {display: flex; flex-wrap: wrap; align-items: center; gap: .5rem 0; margin: .25rem 0 .5rem;
  font-size: .86rem; direction: ltr;}
.stop {--tone: var(--ok); display: inline-flex; gap: .5rem; align-items: baseline;
  padding: .3rem .8rem; border-radius: 99rem; border: 1px solid var(--tone); color: #e6eef0;
  background: color-mix(in srgb, var(--tone) 12%, transparent);}
.stop b {color: var(--tone); font-weight: 600;}
.stop + .stop {margin-left: 1.75rem; position: relative;}
.stop + .stop::before {content: ""; position: absolute; right: calc(100% + 1px); top: 50%;
  width: 1.75rem; border-top: 2px dotted var(--muted);}
.stop.doc {--tone: var(--doc);}
.stop.table {--tone: var(--table);}
.stop.warn {--tone: var(--warn);}

.file {display: flex; gap: .6rem; align-items: baseline; padding: .3rem 0; font-size: .9rem;
  overflow-wrap: anywhere;}
.file::before {content: ""; flex: none; width: .55rem; height: .55rem; border-radius: 2px;
  background: var(--doc);}
.file span {color: var(--muted); white-space: nowrap; margin-left: auto;}

@media (max-width: 640px) {
  .hero-art, .st-key-facts {display: none;}
  [class*="st-key-example"] button {min-height: 0;}
}
@media (prefers-reduced-motion: reduce) {[class*="st-key-example"] button {transition: none;}}
</style>
"""


def apply() -> None:
    st.html(CSS)


def picture(name: str, css_class: str, alt: str) -> None:
    data = base64.b64encode((ASSETS / name).read_bytes()).decode()
    st.html(f'<img class="{css_class}" alt="{escape(alt)}" src="data:image/svg+xml;base64,{data}">')


def text_block(text: str) -> None:
    """Show text right-to-left when it contains Arabic."""
    direction = "rtl" if re.search(r"[\u0600-\u06FF]", text) else "ltr"
    text = text.replace("【", " (").replace("】", ")")  # how gpt-oss models like to cite
    st.container(key=f"{direction}-{uuid.uuid4().hex}").markdown(text)


def file_row(name: str, note: str) -> None:
    st.html(f'<div class="file">{escape(name)}<span>{escape(note)}</span></div>')


def trail(answer: Answer) -> None:
    """Show where an answer came from as a short path: document -> table -> check."""
    stops = dict.fromkeys(stop for step in answer.steps if (stop := _stop(step, answer)))
    if not stops:
        return
    if answer.problems:
        stops["warn", "Check", "something could not be traced"] = None
    else:
        stops["ok", "Checked", "numbers and pages traced"] = None
    st.html(
        '<div class="trail">'
        + "".join(
            f'<span class="stop {kind}"><b>{escape(label)}</b>{escape(text)}</span>'
            for kind, label, text in stops
        )
        + "</div>"
    )


def _stop(step, answer: Answer) -> tuple[str, str, str] | None:
    if not step.evidence:
        return None  # a failed call, or a search without matches, is not evidence
    if step.tool == "search_documents":
        cited = cited_pages(answer.text)
        pages: dict[str, set[int]] = {}
        for passage in step.evidence:
            if passage.page in cited:
                pages.setdefault(passage.source, set()).add(passage.page)
        if not pages:
            return None
        name, numbers = next(iter(pages.items()))
        more = f" and {len(pages) - 1} more" if len(pages) > 1 else ""
        return "doc", "PDF", f"{name}, p. {', '.join(map(str, sorted(numbers)))}{more}"
    if isinstance(step.evidence, Chart):
        return "table", "Chart", f"{len(step.evidence.data.rows)} rows"
    rows = step.evidence.rows
    single = len(rows) == 1 and len(rows[0]) == 1
    return "table", "SQL", str(rows[0][0]) if single else f"{len(rows)} rows"
