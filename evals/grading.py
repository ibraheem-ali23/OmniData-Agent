"""Grade benchmark answers with plain rules, and load the saved results."""

import json
import re
from pathlib import Path

from omnidata.verify import clean

HERE = Path(__file__).parent
RESULTS = HERE / "results"
KINDS = {
    "table": "Tables",
    "document": "Documents",
    "combined": "Both together",
    "limits": "Not in the files, or no lookup needed",
}
SAYS_ABSENT = re.compile(
    r"\b(no|not|cannot|can't|doesn't|don't|isn't|unable|without)\b"
    r"|لا |لم |ليس|غير |مفيش|مش |ما ?في|لن ",
    re.I,
)


def grade(case: dict, answer: str) -> bool:
    if answer.startswith("CRASHED"):
        return False
    text = clean(answer).replace("\u2011", "-").replace("\u2013", "-").replace("*", "")
    if case.get("absent"):
        return bool(SAYS_ABSENT.search(text))

    def contains(pattern):
        return re.search(rf"(?<![\d.])(?:{pattern})(?!\d|\.\d)", text, re.I)

    if "reject" in case and contains(case["reject"]):
        return False
    return all(contains(pattern) for pattern in case["expect"])


def used_the_files(row: dict) -> bool:
    """Whether the agent opened every kind of file that its question depends on."""
    looked_up = any(
        "table" in tool or "tabular" in tool or "chart" in tool for tool in row["tools"]
    )
    searched = any("search" in tool for tool in row["tools"])
    return {"table": looked_up, "document": searched, "combined": looked_up and searched}.get(
        row["type"], True
    )


def load_questions() -> list[dict]:
    return json.loads((HERE / "questions.json").read_text("utf-8"))


def result_files() -> list[Path]:
    """One file per system and model, named system--model.jsonl."""
    return sorted(RESULTS.glob("*--*.jsonl"))


def read_rows(path: Path) -> list[dict]:
    """Read saved answers and grade them again, so a fixed rule needs no new requests."""
    if not path.exists():
        return []
    cases = {case["id"]: case for case in load_questions()}
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]
    return [{**row, "correct": grade(cases[row["id"]], row["answer"])} for row in rows]


def load_results(system: str) -> dict[str, dict]:
    """Answers of one system by question id."""
    files = [path for path in result_files() if path.stem.split("--")[0] == system]
    return {row["id"]: row for path in files for row in read_rows(path)}
