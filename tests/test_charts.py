import pytest

from omnidata.charts import Chart, ChartError
from omnidata.tables import QueryResult


def chart(columns, rows, kind="bar", truncated=False, **names):
    data = QueryResult("SELECT 1", columns, rows, truncated)
    return Chart(kind=kind, title="t", data=data, **{"series": None, **names})


@pytest.mark.parametrize("kind", ["bar", "line", "scatter"])
def test_every_kind_draws_with_a_series(kind):
    rows = [[1, 2.5, "a"], [2, None, "b"]]
    spec = chart(["x", "y", "s"], rows, kind, x="x", y="y", series="s").draw().to_dict()
    assert spec["encoding"]["color"]["field"] == "s"


def test_special_characters_in_column_names_are_escaped():
    spec = chart(["a.b", "avg(x:y)"], [["k", 1]], x="a.b", y="avg(x:y)").draw().to_dict()
    assert spec["encoding"]["x"]["field"] == "a\\.b"
    assert spec["encoding"]["y"]["field"] == "avg(x\\:y)"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"kind": "pie"}, "kind must be"),
        ({"y": "z"}, "Not in the query result"),
        ({"rows": []}, "no rows"),
        ({"rows": [["a", "text"]]}, "must be numeric"),
        ({"truncated": True}, "Too many rows"),
        ({"rows": [[str(i), i] for i in range(9)], "series": "x"}, "At most 4 groups"),
    ],
)
def test_unsuitable_requests_explain_themselves(change, message):
    options = {"columns": ["x", "y"], "rows": [["a", 1]], "x": "x", "y": "y", **change}
    with pytest.raises(ChartError, match=message):
        chart(**options)
