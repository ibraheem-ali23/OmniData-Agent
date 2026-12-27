"""Summaries of one table for the Explore page. DuckDB does all the computing.

Column descriptions do real work here: "0 = female, 1 = male" turns codes into labels, and
"4 means missing" keeps that code out of every count and average.
"""

import math
import re
from dataclasses import dataclass

import pandas as pd

from omnidata.tables import Table, TableStore

MAX_VALUES = 12  # a number with more distinct values than this is drawn as a histogram
MAX_GROUPS = 4
BINS = 16
ALL = "All rows"
_MISSING = re.compile(r"(-?\d+) means missing")
_NUMERIC_TYPE = re.compile(r"INT|FLOAT|DOUBLE|DECIMAL")


@dataclass(frozen=True)
class Field:
    name: str
    description: str
    value: str  # SQL expression in which codes are labels and missing codes are NULL
    labels: tuple[str, ...]
    is_number: bool  # a quantity that can be averaged, not a code
    distinct: int
    filled: int

    @property
    def is_continuous(self) -> bool:
        return self.is_number and self.distinct > MAX_VALUES

    @property
    def can_split(self) -> bool:
        return not self.is_continuous and 2 <= self.distinct <= MAX_GROUPS

    def sort(self, values) -> list:
        """Order categories the way the description lists them."""
        rank = {label: position for position, label in enumerate(self.labels)}
        return sorted(values, key=lambda v: (rank.get(v, len(rank)), v))


def fields(store: TableStore, table: Table) -> list[Field]:
    prepared = []
    for column in table.columns:
        labels = column.labels
        numeric = bool(_NUMERIC_TYPE.search(column.type))
        value = _quote(column.name)
        if numeric:
            for code in _MISSING.findall(column.description):
                value = f"NULLIF({value}, {code})"
        if numeric and labels:
            cases = " ".join(f"WHEN {code} THEN {_text(name)}" for code, name in labels.items())
            value = f"CASE {value} {cases} ELSE CAST({value} AS VARCHAR) END"
        elif numeric:
            number = f"CAST({value} AS DOUBLE)"
            value = f"CASE WHEN isfinite({number}) THEN {number} END"
        else:
            value = f"CAST({value} AS VARCHAR)"
        prepared.append((column, value, tuple(labels.values()), numeric and not labels))
    counts = ", ".join(f"count(DISTINCT {value}), count({value})" for _, value, *_ in prepared)
    row = store.query(f"SELECT {counts} FROM {_quote(table.name)}").rows[0]
    return [
        Field(column.name, column.description, value, labels, is_number, row[2 * i], row[2 * i + 1])
        for i, (column, value, labels, is_number) in enumerate(prepared)
    ]


def distribution(
    store: TableStore, table: Table, field: Field, split: Field | None = None
) -> pd.DataFrame:
    """Rows per value (or per range, for continuous numbers), and their share of each group."""
    bucket, limit, step = "v", MAX_VALUES, None
    if field.is_continuous:
        low, high = store.query(f"SELECT min(v), max(v) FROM {_source(table, field, split)}").rows[
            0
        ]
        step = _round_step((high - low) / BINS)
        bucket, limit = f"floor(v / {step}) * {step}", 10 * BINS
    result = store.query(
        f"""
        WITH counted AS (
            SELECT g, {bucket} AS b, count(*) AS n,
                   100.0 * count(*) / sum(count(*)) OVER (PARTITION BY g) AS share
            FROM {_source(table, field, split)} GROUP BY 1, 2
        ), largest AS (
            SELECT b FROM counted GROUP BY b ORDER BY sum(n) DESC, b LIMIT {limit}
        )
        SELECT g AS "group", b AS "value", n AS "rows", share
        FROM counted WHERE b IN (SELECT b FROM largest) ORDER BY b, g
        """,
        max_rows=limit * MAX_GROUPS,
    )
    frame = result.frame
    if step:
        frame["end"] = frame["value"] + step
    return frame


def summary(
    store: TableStore, table: Table, field: Field, split: Field | None = None
) -> pd.DataFrame:
    """Describe a number, once per group."""
    frame = store.query(
        f"""
        SELECT g AS "Group", count(*) AS "Rows", avg(v) AS "Mean", median(v) AS "Median",
               stddev_samp(v) AS "Std. dev.", min(v) AS "Min", max(v) AS "Max"
        FROM {_source(table, field, split)} GROUP BY g
        """
    ).frame
    order = split.sort(frame["Group"]) if split else [ALL]
    return frame.set_index("Group").loc[order].reset_index()


def differences(
    store: TableStore, table: Table, candidates: list[Field], split: Field
) -> pd.DataFrame:
    """Rank numbers by how far apart two groups are, in standard deviations (Cohen's d)."""
    numbers = [f for f in candidates if f.is_number and f.name != split.name and f.distinct > 1]
    if split.distinct != 2 or not numbers:
        return pd.DataFrame()
    parts = ", ".join(f"avg({f.value}), var_samp({f.value})" for f in numbers)
    rows = store.query(
        f"SELECT {split.value} AS g, {parts} FROM {_quote(table.name)} "
        "WHERE g IS NOT NULL GROUP BY g"
    ).rows
    by_group = {row[0]: row[1:] for row in rows}
    first, second = (by_group[name] for name in split.sort(by_group))
    found = []
    for i, field in enumerate(numbers):
        (mean_1, var_1), (mean_2, var_2) = first[2 * i : 2 * i + 2], second[2 * i : 2 * i + 2]
        if None in (mean_1, var_1, mean_2, var_2) or var_1 + var_2 == 0:
            continue
        effect = (mean_1 - mean_2) / math.sqrt((var_1 + var_2) / 2)
        found.append({"column": field.name, "first": mean_1, "second": mean_2, "effect": effect})
    return pd.DataFrame(found).sort_values("effect", key=abs, ascending=False, ignore_index=True)


def _source(table: Table, field: Field, split: Field | None) -> str:
    group = f"CAST({split.value} AS VARCHAR)" if split else _text(ALL)
    rows = f"SELECT {field.value} AS v, {group} AS g FROM {_quote(table.name)}"
    return f"({rows}) WHERE v IS NOT NULL AND g IS NOT NULL"


def _round_step(raw: float) -> float:
    """Round a bin width up to 1, 2 or 5 times a power of ten."""
    power = 10 ** math.floor(math.log10(raw))
    return next(m * power for m in (1, 2, 5, 10) if raw <= m * power * (1 + 1e-9))


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _text(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"
