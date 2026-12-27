"""Ask every benchmark question and grade the answers without an LLM judge.

    python -m evals.run --system new --model openai/gpt-oss-120b
    python -m evals.run --report

Expected answers were computed with pandas or read from the PDFs. An answer is correct when every
expected value appears in it. Results are saved after each question, so a run that hits Groq's daily
limit continues where it stopped.
"""

import argparse
import json
import time
import uuid

import groq
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq

from evals import baseline
from evals.grading import (
    KINDS,
    RESULTS,
    grade,
    load_questions,
    read_rows,
    result_files,
    used_the_files,
)
from omnidata.agent import OmniDataAgent
from omnidata.config import ROOT, Settings
from omnidata.pdf_index import PdfIndex, sentence_transformer
from omnidata.tables import TableStore


class Usage(BaseCallbackHandler):
    def __init__(self):
        self.calls = self.tokens = 0
        self.seconds = 0.0

    def on_llm_end(self, response, **kwargs):
        usage = response.generations[0][0].message.response_metadata.get("token_usage", {})
        self.calls += 1
        self.tokens += usage.get("total_tokens", 0)
        self.seconds += usage.get("total_time", 0)


def build(system: str, model_name: str):
    settings = Settings.from_env()
    usage = Usage()
    model = ChatGroq(
        model=model_name,
        api_key=settings.groq_api_key,
        temperature=0,
        max_retries=8,
        timeout=45,
        callbacks=[usage],
    )
    pdfs = PdfIndex(
        settings.documents_dir,
        settings.index_dir,
        sentence_transformer(settings.embedding_model),
        settings.embedding_model,
    )
    if system == "baseline":
        pdfs.refresh()
        ask_baseline = baseline.build(model, settings.documents_dir, pdfs)

        def ask(question):
            messages = ask_baseline(question)
            calls = [c["name"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]
            return messages[-1].text, calls, {}

    else:
        agent = OmniDataAgent(model, TableStore(settings.documents_dir), pdfs)

        def ask(question):
            answer = agent.ask(question, str(uuid.uuid4()))
            checks = {"corrected": answer.corrected, "problems": answer.problems}
            return answer.text, [step.tool for step in answer.steps], checks

    return ask, usage


def run(system: str, model_name: str, part: str | None) -> None:
    cases = load_questions()
    if part:
        index, count = map(int, part.split("/"))
        cases = cases[index - 1 :: count]
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{system}--{model_name.split('/')[-1]}.jsonl"
    done = {row["id"] for row in read_rows(path)}
    ask, usage = build(system, model_name)
    for case in cases:
        if case["id"] in done:
            continue
        before = (usage.calls, usage.tokens, usage.seconds)
        extra = {}
        try:
            answer, tools, extra = ask(case["question"])
        except groq.RateLimitError as exc:
            print(f"Stopped at {case['id']}: {exc.message[:200]}\nRun the command again later.")
            return
        except Exception as exc:  # a crash is a wrong answer, not a reason to stop measuring
            answer, tools = f"CRASHED: {type(exc).__name__}: {exc}"[:500], []
        row = {
            "id": case["id"],
            "type": case["type"],
            "correct": grade(case, answer),
            "answer": answer,
            "tools": tools,
            "llm_calls": usage.calls - before[0],
            "tokens": usage.tokens - before[1],
            "llm_seconds": round(usage.seconds - before[2], 2),
            **extra,
        }
        with path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            time.strftime("%X"), row["id"], "ok" if row["correct"] else "WRONG", tools, flush=True
        )


def report() -> None:
    groups = {}
    for path in result_files():
        system, model = path.stem.split("--")
        groups[system, model] = read_rows(path)
        groups.setdefault((system, "all"), []).extend(groups[system, model])
    table = [["System", "Model", "Correct", "From the files", *KINDS, "Tokens"]]
    for (system, model), rows in sorted(groups.items()):

        def share(chosen):
            return f"{sum(r['correct'] for r in chosen)}/{len(chosen)}" if chosen else "-"

        grounded = sum(r["correct"] and used_the_files(r) for r in rows)
        cells = [share([r for r in rows if r["type"] == kind]) for kind in KINDS]
        tokens = round(sum(r["tokens"] for r in rows) / len(rows)) if rows else 0
        table.append([system, model, share(rows), f"{grounded}/{len(rows)}", *cells, f"{tokens:,}"])
    widths = [max(map(len, column)) for column in zip(*table, strict=True)]
    table.insert(1, ["-" * width for width in widths])
    for row in table:
        print("|", " | ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)), "|")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--system", choices=["new", "baseline"], default="new")
    parser.add_argument("--model", default=Settings.model)
    parser.add_argument("--part", help='ask only a share of the questions, for example "1/2"')
    parser.add_argument("--report", action="store_true", help="print the results so far")
    options = parser.parse_args()
    load_dotenv(ROOT / ".env")
    report() if options.report else run(options.system, options.model, options.part)
