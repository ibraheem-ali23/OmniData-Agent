import pandas as pd
import pytest

from omnidata import explore
from omnidata.config import ROOT
from omnidata.tables import TableStore


@pytest.fixture(scope="module")
def heart():
    store = TableStore(ROOT / "documents")
    store.refresh()
    table = next(t for t in store.tables if t.name == "heart")
    fields = explore.fields(store, table)
    return store, table, {f.name: f for f in fields}, pd.read_csv(ROOT / "documents" / "heart.csv")


def test_descriptions_become_labels_and_missing_codes_are_left_out(heart):
    _, _, fields, frame = heart
    assert fields["sex"].labels == ("female", "male")
    assert fields["ca"].filled == (frame["ca"] != 4).sum() == 298
    assert fields["thal"].filled == (frame["thal"] != 0).sum() == 301
    assert fields["chol"].is_continuous and not fields["ca"].is_continuous
    assert fields["target"].can_split and not fields["chol"].can_split


def test_distribution_covers_every_row(heart):
    store, table, fields, frame = heart
    bins = explore.distribution(store, table, fields["chol"])
    assert bins["rows"].sum() == len(frame)
    first = bins.iloc[0]
    assert first["rows"] == frame["chol"].between(first["value"], first["end"], "left").sum()

    split = explore.distribution(store, table, fields["cp"], fields["target"])
    assert split.groupby("group")["share"].sum().round(6).eq(100).all()
    row = split[(split["value"] == "asymptomatic") & (split["group"] == "heart disease")].iloc[0]
    assert row["rows"] == ((frame["cp"] == 0) & (frame["target"] == 0)).sum()


def test_summary_and_differences_match_pandas(heart):
    store, table, fields, frame = heart
    sick, healthy = frame[frame["target"] == 0], frame[frame["target"] == 1]
    summary = explore.summary(store, table, fields["chol"], fields["target"])
    assert list(summary["Group"]) == ["heart disease", "no heart disease"]
    assert summary["Mean"][0] == pytest.approx(sick["chol"].mean())
    assert summary["Std. dev."][1] == pytest.approx(healthy["chol"].std())

    found = explore.differences(store, table, list(fields.values()), fields["target"])
    pooled = ((sick["thalach"].var() + healthy["thalach"].var()) / 2) ** 0.5
    expected = (sick["thalach"].mean() - healthy["thalach"].mean()) / pooled
    assert found.set_index("column")["effect"]["thalach"] == pytest.approx(expected)
    assert found["effect"].abs().is_monotonic_decreasing


def test_unusual_tables_do_not_break(tmp_path):
    (tmp_path / "odd.csv").write_text(
        'the "name",المدينة,empty,constant,wild\n'
        + "".join(f"n{i},القاهرة,,5,{i or 'inf'}\n" for i in range(30)),
        encoding="utf-8",
    )
    store = TableStore(tmp_path)
    store.refresh()
    table = store.tables[0]
    names, city, empty, constant, wild = explore.fields(store, table)
    assert len(explore.distribution(store, table, names)) == explore.MAX_VALUES
    assert explore.distribution(store, table, city)["value"].tolist() == ["القاهرة"]
    assert empty.filled == 0 and explore.distribution(store, table, empty).empty
    assert explore.summary(store, table, constant)["Mean"].tolist() == [5]
    assert wild.filled == 29 and explore.distribution(store, table, wild)["rows"].sum() == 29
