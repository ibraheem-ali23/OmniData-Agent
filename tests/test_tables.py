import pandas as pd
import pytest

from omnidata.tables import QueryError, TableStore


@pytest.fixture
def store(folder):
    store = TableStore(folder)
    store.refresh()
    return store


def value(store, sql):
    return store.query(sql).frame.iloc[0, 0]


def test_comparisons(store):
    assert value(store, "SELECT count(*) FROM heart WHERE chol > 250") == 2


def test_whole_number_matches_decimal_column(store):
    assert value(store, 'SELECT count(*) FROM heart WHERE "oldpeak" = 2') == 2


def test_grouping(store):
    frame = store.query("SELECT sex, avg(chol) FROM heart GROUP BY sex ORDER BY sex").frame
    assert frame.values.tolist() == [[0, 215.0], [1, 275.5]]


def test_new_changed_and_deleted_files_are_picked_up(store, folder, write):
    sales = folder / "sales 2026.csv"
    write(sales, "region,amount\nCairo,999\n")
    store.refresh()
    assert value(store, "SELECT max(amount) FROM sales_2026") == 999

    write(sales, "region,amount\nCairo,5\n")
    store.refresh()
    assert value(store, "SELECT max(amount) FROM sales_2026") == 5

    sales.unlink()
    store.refresh()
    assert "sales_2026" not in store.schema()


def test_excel_sheets_become_tables(store, folder):
    with pd.ExcelWriter(folder / "report.xlsx") as writer:
        pd.DataFrame({"x": [1]}).to_excel(writer, sheet_name="Q1", index=False)
        pd.DataFrame({"x": [2]}).to_excel(writer, sheet_name="Q2", index=False)
    store.refresh()
    assert value(store, "SELECT x FROM report_q2") == 2


def test_column_descriptions_reach_the_schema(store, folder, write):
    notes = folder / "heart.columns.json"
    write(notes, '{"sex": "0 = female, 1 = male"}')
    store.refresh()
    assert '"sex" BIGINT: 0 = female, 1 = male' in store.schema()

    write(notes, "{broken")
    store.refresh()
    assert "heart.columns.json" in store.errors
    assert value(store, "SELECT count(*) FROM heart") == 4


def test_arabic_names(store, folder, write):
    write(folder / "مبيعات.csv", "المدينة,المبلغ\nالقاهرة,10\n")
    store.refresh()
    assert value(store, 'SELECT "المبلغ" FROM "مبيعات"') == 10


def test_arabic_csv_saved_by_excel(store, folder):
    (folder / "cities.csv").write_bytes("المدينة,العدد\nالقاهرة,10\n".encode("cp1256"))
    store.refresh()
    assert value(store, 'SELECT "المدينة" FROM cities') == "القاهرة"


def test_broken_file_does_not_hide_the_others(store, folder):
    (folder / "broken.xlsx").write_bytes(b"not excel")
    store.refresh()
    assert "broken.xlsx" in store.errors
    assert value(store, "SELECT count(*) FROM heart") == 4


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE heart",
        "DELETE FROM heart",
        "SELECT 1; DROP TABLE heart",
        "COPY heart TO 'stolen.csv'",
        "SET enable_external_access = true",
        "ATTACH 'other.db'",
        "not sql at all",
    ],
)
def test_only_single_selects_are_allowed(store, sql):
    with pytest.raises(QueryError):
        store.query(sql)
    assert value(store, "SELECT count(*) FROM heart") == 4


def test_select_cannot_read_files_from_disk(store, folder):
    secret = folder.parent / "secret.csv"
    secret.write_text("key\n123\n")
    for sql in (
        f"SELECT * FROM read_csv('{secret.as_posix()}')",
        f"SELECT * FROM '{secret.as_posix()}'",
    ):
        with pytest.raises(QueryError):
            store.query(sql)


def test_long_results_are_cut_and_flagged(folder):
    store = TableStore(folder, max_rows=3)
    store.refresh()
    result = store.query("SELECT * FROM heart")
    assert (len(result.frame), result.truncated) == (3, True)


def test_runaway_queries_are_stopped(folder):
    store = TableStore(folder, timeout_seconds=0.3)
    store.refresh()
    with pytest.raises(QueryError, match="stopped after"):
        store.query("SELECT sum(a.range * b.range) FROM range(10000000) a, range(10000000) b")


def test_codes_are_labelled_only_when_the_description_covers_them(store, folder, write):
    write(folder / "heart.columns.json", '{"sex": "0 = female, 1 = male", "age": "Age in years"}')
    store.refresh()
    result = store.query("SELECT sex, age, chol FROM heart ORDER BY age LIMIT 2")
    labelled = store.label_codes(result, ["sex", "age", "missing", None])
    assert labelled.rows == [["female", 40, 250], ["male", 55, 251]]
    assert result.rows[0][0] == 0
    totals = store.query("SELECT sum(sex) AS sex FROM heart")  # 2 is not a code
    assert store.label_codes(totals, ["sex"]).rows == [[2]]
