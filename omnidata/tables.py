"""Load CSV/Excel files into an in-memory DuckDB database and query them safely.

A file `sales.csv` may come with `sales.columns.json`, an object that maps column names to
descriptions. The agent sees them, so it does not have to guess what a code means.
"""

import json
import re
import threading
from dataclasses import dataclass, replace
from pathlib import Path

import duckdb
import pandas as pd

TABLE_SUFFIXES = {".csv", ".xlsx"}
DESCRIPTIONS_SUFFIX = ".columns.json"


class QueryError(ValueError):
    """The SQL was rejected or failed. The message is written for the LLM to act on."""


@dataclass(frozen=True)
class QueryResult:
    """Rows hold only JSON-like values, so a result can be stored in the agent's memory."""

    sql: str
    columns: list[str]
    rows: list[list]
    truncated: bool

    @property
    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=self.columns)


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    description: str = ""

    @property
    def labels(self) -> dict[str, str]:
        """Read codes from the description: "0 = female, 1 = male"."""
        return dict(re.findall(r"(-?\d+) = ([^,;]+)", self.description))


@dataclass(frozen=True)
class Table:
    name: str
    file: str
    rows: int
    columns: list[Column]

    def describe(self) -> str:
        lines = [f'Table "{self.name}" (file: {self.file}, {self.rows} rows)']
        for column in self.columns:
            note = f": {column.description}" if column.description else ""
            lines.append(f'  "{column.name}" {column.type}{note}')
        return "\n".join(lines)


class TableStore:
    """Read-only SQL access to every tabular file in a folder."""

    def __init__(self, folder: Path, max_rows: int = 50, timeout_seconds: float = 10):
        self.folder = Path(folder)
        self.max_rows = max_rows
        self.timeout_seconds = timeout_seconds
        self.errors: dict[str, str] = {}
        self._lock = threading.Lock()
        self._fingerprint: tuple | None = None
        self.tables: list[Table] = []
        self._connection = duckdb.connect()

    def refresh(self) -> None:
        """Reload the tables if any file was added, changed or removed."""
        with self._lock:
            files = sorted(
                p
                for p in self.folder.glob("*")
                if p.suffix.lower() in TABLE_SUFFIXES and not p.name.startswith("~$")
            )
            watched = [*files, *sorted(self.folder.glob(f"*{DESCRIPTIONS_SUFFIX}"))]
            fingerprint = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in watched)
            if fingerprint == self._fingerprint:
                return

            connection = duckdb.connect()
            errors: dict[str, str] = {}
            tables: list[Table] = []
            used_names: set[str] = set()
            for path in files:
                try:
                    notes = _read_descriptions(path)
                except (OSError, ValueError) as exc:
                    notes = {}
                    errors[path.stem + DESCRIPTIONS_SUFFIX] = f"Ignored: {exc}"
                try:
                    for label, frame in _read_frames(path):
                        name = _table_name(label, used_names)
                        connection.register("incoming", frame)
                        connection.execute(f'CREATE TABLE "{name}" AS SELECT * FROM incoming')
                        connection.unregister("incoming")
                        tables.append(_inspect(connection, name, path.name, notes))
                except Exception as exc:  # one broken file must not hide the others
                    errors[path.name] = str(exc)

            # From here on, SQL can neither touch the disk/network nor undo these settings.
            connection.execute("SET enable_external_access = false")
            connection.execute("SET lock_configuration = true")

            self._connection = connection
            self.tables = tables
            self.errors = errors
            self._fingerprint = fingerprint

    def schema(self) -> str:
        """Describe every table and column for the system prompt."""
        return "\n".join(table.describe() for table in self.tables)

    def query(self, sql: str, max_rows: int | None = None) -> QueryResult:
        """Run one SELECT statement."""
        limit = max_rows or self.max_rows
        try:
            statements = duckdb.extract_statements(sql)
        except duckdb.Error as exc:
            raise QueryError(f"Invalid SQL: {exc}") from exc
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise QueryError("Only a single SELECT statement is allowed.")

        cursor = self._connection.cursor()
        timer = threading.Timer(self.timeout_seconds, cursor.interrupt)
        timer.start()
        try:
            relation = cursor.execute(sql)
            columns = [column[0] for column in relation.description]
            rows = relation.fetchmany(limit + 1)
        except duckdb.InterruptException as exc:
            raise QueryError(f"Query stopped after {self.timeout_seconds} seconds.") from exc
        except duckdb.Error as exc:
            raise QueryError(f"Query failed: {exc}") from exc
        finally:
            timer.cancel()
            cursor.close()

        return QueryResult(
            sql=sql,
            columns=columns,
            rows=[[_plain(value) for value in row] for row in rows[:limit]],
            truncated=len(rows) > limit,
        )

    def label_codes(self, result: QueryResult, names: list[str | None]) -> QueryResult:
        """Replace the codes in these result columns with the labels from the descriptions."""
        rows = [list(row) for row in result.rows]
        for name in names:
            position = result.columns.index(name) if name in result.columns else None
            known = {
                tuple(column.labels.items())
                for table in self.tables
                for column in table.columns
                if column.name == name and column.labels
            }
            if position is None or len(known) != 1:
                continue
            labels = dict(known.pop())
            codes = [_code(row[position]) for row in rows]
            if all(code in labels for code in codes):
                for row, code in zip(rows, codes, strict=True):
                    row[position] = labels[code]
        return replace(result, rows=rows)


def _code(value) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def _plain(value):
    """Keep simple values; turn dates, decimals, lists and huge integers into text."""
    if isinstance(value, int) and abs(value) >= 2**63:
        return str(value)
    return value if value is None or isinstance(value, bool | int | float | str) else str(value)


def _read_frames(path: Path) -> list[tuple[str, pd.DataFrame]]:
    """Return (label, frame) pairs: one per CSV file, one per non-empty Excel sheet."""
    if path.suffix.lower() == ".csv":
        frames = {path.stem: _read_csv(path)}
    else:
        sheets = {k: v for k, v in pd.read_excel(path, sheet_name=None).items() if len(v.columns)}
        single = len(sheets) == 1
        frames = {path.stem if single else f"{path.stem}_{k}": v for k, v in sheets.items()}
    for frame in frames.values():
        frame.columns = [str(column).strip() for column in frame.columns]
    return list(frames.items())


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp1256")  # how Excel saves Arabic CSVs on Windows


def _table_name(label: str, used: set[str]) -> str:
    """Turn a file or sheet name into a unique SQL identifier (Arabic letters are kept)."""
    base = re.sub(r"\W+", "_", label).strip("_").lower() or "table"
    if base[0].isdigit():
        base = f"t_{base}"
    name, n = base, 2
    while name in used:
        name, n = f"{base}_{n}", n + 1
    used.add(name)
    return name


def _read_descriptions(path: Path) -> dict[str, str]:
    sidecar = path.with_name(path.stem + DESCRIPTIONS_SUFFIX)
    if not sidecar.exists():
        return {}
    notes = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(notes, dict):
        raise ValueError("expected an object that maps column names to descriptions")
    return {str(name): str(text) for name, text in notes.items()}


def _inspect(
    connection: duckdb.DuckDBPyConnection, name: str, file: str, notes: dict[str, str]
) -> Table:
    rows = connection.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
    described = connection.execute(f'DESCRIBE "{name}"').fetchall()
    columns = [Column(column, kind, notes.get(column, "")) for column, kind, *_ in described]
    return Table(name=name, file=file, rows=rows, columns=columns)
