<div align="center">

<img src="assets/flow.svg" width="720" alt="A limit on page 9 of the WHO guideline and the rows of heart.csv lead to one answer: 97 patients">

# OmniData Agent

**One question across your documents and tables, with the evidence behind every answer.**

[![CI](https://github.com/ibraheem-ali23/OmniData-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/ibraheem-ali23/OmniData-Agent/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-338ced)
![License: MIT](https://img.shields.io/badge/license-MIT-00a888)

[Results](#results) · [The app](#the-app) · [How it works](#how-it-works) · [Run it](#run-it) · [Limitations](#limitations)

</div>

Ask in Arabic or English: *"How many patients have a blood pressure that needs treatment according to WHO?"* No single file holds the answer. The agent finds the limit in a guideline (page 9), uses it in SQL on the patient table, and shows both.

![The answer, 97 patients, with the path that led to it: PDF page 9, then SQL, then checked](docs/answer.jpg)

## Results

The same 30 questions (13 of them in Arabic) were put to the first version of this project and to this one, with the same files and the same models:

| | First version | This version |
| --- | --- | --- |
| **Correct answers** | 14/30 | **30/30** |
| Table questions | 2/11 | 11/11 |
| Document questions | 8/9 | 9/9 |
| Questions that need both | 0/6 | 6/6 |
| Questions the files cannot answer, or that need no lookup | 4/4 | 4/4 |
| Correct *and* looked up in the files where needed | 7/30 | 30/30 |
| Tokens per question | 1,857 | 5,864 |

<details>
<summary><b>How to read these numbers</b></summary>

- Answers are graded by code against values computed with pandas or read from the PDFs. The questions, the grader and every answer are in [`evals/`](evals/).
- Seven of the first version's eight correct document answers came from the model's memory. It never opened the documents.
- Seven questions depend on what the `target` column means, which the first version was never told. Without them the score is 14/23 against 23/23.
- The new version costs about three times as many tokens.
- Because of free-tier limits, half of the questions ran on `gpt-oss-20b` and half on `qwen3.8-27b`, once each. The app's default, `gpt-oss-120b`, has not been through the full set.
- A perfect score means these questions are too easy to show where this version fails, not that it never does.
- The answer check found no invented numbers in this run. It raised three alarms, all false, caused by a bug that is now fixed and tested.

![Benchmark report by system and model](docs/benchmark.svg)

</details>

PDF search was measured separately, on 20 questions whose answer pages are known:

| Search | Found in top 5 | Mean reciprocal rank |
| --- | --- | --- |
| Embeddings only | 20/20 | 0.78 |
| Embeddings + BM25 | 20/20 | **0.94** |

## The app

| Ask | Evidence |
| --- | --- |
| ![Start page with example questions](docs/home.jpg) | ![The quoted passage, the SQL query and its result](docs/evidence.jpg) |
| **Explore a table** | **Compare two groups** |
| ![Heart rate of patients with and without heart disease](docs/explore.jpg) | ![Columns ranked by how much two groups differ](docs/differences.jpg) |
| **Charts, in Arabic too** | **Benchmark, question by question** |
| ![An Arabic question answered with a bar chart](docs/chart.jpg) | ![First version against this version](docs/quality.jpg) |

- **Ask** shows each step while the agent works, then the path behind the answer.
- **Explore** profiles any table and ranks what differs between two groups (Cohen's d). It makes no API calls.
- **Quality** puts the benchmark answers of both versions side by side.

## How it works

```mermaid
flowchart LR
    U[Question] --> A[Agent<br/>LangChain + Groq]
    A -->|SQL| T[query_tables<br/>DuckDB, read-only]
    A -->|SQL + chart type| C[create_chart<br/>Altair]
    A -->|search| D[search_documents<br/>embeddings + BM25]
    T & C & D -->|evidence or error| A
    A --> V{Numbers and pages<br/>found in the evidence?}
    V -->|no, once| A
    V -->|yes| R[Answer + SQL + pages]
```

| Decision | Why |
| --- | --- |
| SQL for tables instead of embedding rows | Counts, filters and averages must be computed. Similarity search cannot do that. |
| Answers are checked by code, not by a second LLM | Every number and cited page must appear in a tool result. If not, the agent gets one chance to fix it, and what remains is flagged to the user. |
| Hybrid search | Embeddings match meaning, BM25 matches exact terms. Merging the two rankings puts the right page higher. |
| Only a single `SELECT`, with file access locked and a time limit | The SQL is written by an LLM, so it is treated as untrusted input. |
| Column descriptions in a side file | A model cannot guess what `cp = 0` means. The same descriptions label the charts and keep "missing" codes out of the averages. |
| Incremental index, keyed by file content | Only new or changed PDFs are embedded again. |

<details>
<summary><b>Project layout</b></summary>

```
app.py               entry point: loads the agent, the sidebar and the pages
ui/                  Ask, Explore and Quality pages, and the shared style
omnidata/
  agent.py           tools, memory and the correction loop
  tables.py          CSV/Excel files as read-only SQL tables
  pdf_index.py       incremental index and hybrid search
  keywords.py        BM25
  verify.py          traces numbers and pages back to the evidence
  explore.py         column summaries and group comparison
  charts.py          chart checks and styling
evals/               questions, grader, first version, saved answers
scripts/             check of the dataset codes against UCI
```

</details>

## The dataset had a trap

`heart.csv` is one of the most used beginner datasets, and its `target` column is usually read as "1 = heart disease". Matching all 302 distinct patients to the [original UCI file](https://archive.ics.uci.edu/dataset/45/heart+disease) shows the opposite: **every `target = 1` row is a patient without heart disease**. Several other codes differ from the UCI documentation too, and some values that look valid actually mean "missing".

`scripts/verify_heart_columns.py` reproduces the check. The verified meanings are in `documents/heart.columns.json`, where the agent reads them.

## Run it

Requires Python 3.11+ and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/ibraheem-ali23/OmniData-Agent.git
cd OmniData-Agent
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Put your key in `.env`, then:

```bash
streamlit run app.py
```

Add your own files in the sidebar or in `documents/`. To explain the columns of `sales.csv`, put a `sales.columns.json` next to it: `{"region": "0 = north, 1 = south"}`.

## Test and measure

```bash
pip install -r requirements-dev.txt
pytest                                   # no API key needed
python -m evals.retrieval                # PDF search only, no API key needed
python -m evals.run --system new         # the full benchmark; resumes after a rate limit
python -m evals.run --report
```

![All tests passing](docs/tests.svg)

The agent tests use a scripted model, so they check the tools, the memory and the correction loop without network calls. The Explore numbers are tested against pandas.

## Limitations

- The benchmark is small, was written for this project, and covers one dataset and two documents. Nobody else has checked it.
- The default embedding model only understands English, so the agent translates its searches. For PDFs written in Arabic, set `OMNIDATA_EMBEDDING_MODEL=intfloat/multilingual-e5-small`: Arabic searches then find 14/20 pages instead of 3/20, and English ones 19/20 instead of 20/20.
- Scanned PDFs (images without text) are reported but not read.
- The check catches numbers that come from nowhere. It cannot tell whether the agent asked the right question of the data, and it skips whole numbers up to 10.
- Questions, query results and retrieved passages are sent to Groq. Do not use it with confidential files.
- This is a demonstration of data analysis, not a medical tool.

## License

Built by [Ibraheem Ali](https://github.com/ibraheem-ali23). The code is under the MIT License. The sample files have their own licences, listed in [documents/SOURCES.md](documents/SOURCES.md).
