"""The Explore page: look at one table without asking the agent. Uses no API calls."""

import altair as alt
import pandas as pd
import streamlit as st

from omnidata import explore
from omnidata.charts import COLORS
from omnidata.explore import Field
from omnidata.tables import QueryError, Table, TableStore
from ui import style

NO_SPLIT = "Nothing"


def render(store: TableStore) -> None:
    st.title("Explore the tables", anchor=False)
    if not store.tables:
        st.info("Add a CSV or Excel file in the sidebar to explore it here.")
        return
    table = store.tables[0]
    if len(store.tables) > 1:
        table = st.selectbox("Table", store.tables, format_func=lambda t: f"{t.name} ({t.file})")
    try:
        show_table(store, table)
    except QueryError as exc:
        st.error(str(exc))


def show_table(store: TableStore, table: Table) -> None:
    fields = explore.fields(store, table)
    cells = table.rows * len(fields)
    filled = sum(field.filled for field in fields) / cells if cells else 0
    facts = {
        "Rows": f"{table.rows:,}",
        "Columns": str(len(fields)),
        "Numeric measures": str(sum(field.is_continuous for field in fields)),
        "Cells with a value": f"{filled:.1%}",
    }
    for column, (label, value) in zip(st.columns(4), facts.items(), strict=True):
        column.metric(label, value, border=True)

    usable = {field.name: field for field in fields if field.distinct}
    if not usable:
        st.info("This table has no values yet.")
        return
    left, right = st.columns(2)
    field = usable[left.selectbox("Column", list(usable))]
    groups = [f.name for f in usable.values() if f.can_split and f is not field]
    split = usable.get(right.selectbox("Compare by", [NO_SPLIT, *groups]))
    if field.description:
        st.caption(field.description)
    if empty := table.rows - field.filled:
        st.caption(f"{empty} of {table.rows:,} rows have no usable value and are left out.")

    show_distribution(store, table, field, split)
    if split and split.distinct == 2:
        show_differences(store, table, fields, split)
    with st.expander("First 100 rows"):
        rows = store.query(f'SELECT * FROM "{table.name}" LIMIT 100', max_rows=100)
        st.dataframe(rows.frame, hide_index=True)


def show_distribution(store: TableStore, table: Table, field: Field, split: Field | None) -> None:
    data = explore.distribution(store, table, field, split)
    groups = split.sort(data["group"].unique()) if split else [explore.ALL]
    if field.is_continuous:
        # One panel per group on shared axes, so shapes can be compared without overlapping bars.
        limits = [data["value"].min(), data["end"].max()], [0, data["share"].max()]
        for panel, (group, color) in zip(
            st.columns(len(groups)), zip(groups, COLORS, strict=False), strict=True
        ):
            rows = data[data["group"] == group]
            title = f"{group} ({rows['rows'].sum():,} rows)"
            panel.altair_chart(_histogram(rows, field, title, color, limits), width="stretch")
    else:
        st.altair_chart(_bars(data, field, split, groups), width="stretch")
    if field.is_number:
        st.dataframe(explore.summary(store, table, field, split).round(2), hide_index=True)


def show_differences(store: TableStore, table: Table, fields: list[Field], split: Field) -> None:
    data = explore.differences(store, table, fields, split)
    if data.empty:
        return
    first, second = split.sort(explore.distribution(store, table, split)["value"])
    st.subheader("What differs most between the two groups", anchor=False)
    st.caption(
        f"Difference between the averages of “{first}” and “{second}”, in standard deviations "
        "(Cohen's d). It shows association, not cause."
    )
    data["higher in"] = [first if effect > 0 else second for effect in data["effect"]]
    base = alt.Chart(data).encode(y=alt.Y("column:N", sort=None, title=None))
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        x=alt.X("effect:Q", title="Standard deviations"),
        color=alt.Color(
            "higher in:N", title="Higher in", scale=alt.Scale(domain=[first, second], range=COLORS)
        ),
        tooltip=[
            alt.Tooltip("column:N", title="Column"),
            alt.Tooltip("first:Q", title=f"Average, {first}", format=".2f"),
            alt.Tooltip("second:Q", title=f"Average, {second}", format=".2f"),
            alt.Tooltip("effect:Q", title="Cohen's d", format="+.2f"),
        ],
    )
    st.altair_chart(bars.properties(height=38 * len(data) + 40), width="stretch")


def _histogram(data: pd.DataFrame, field: Field, title: str, color: str, limits) -> alt.Chart:
    across, up = limits
    # Plain rectangles: Vega-Lite's own histogram bars vanish when a chart fills its container.
    return (
        alt.Chart(data, title=title)
        .mark_rect(color=color, stroke=style.BACKGROUND, strokeWidth=2)
        .encode(
            x=alt.X(
                "value:Q",
                title=field.name,
                scale=alt.Scale(domain=across, nice=False),
                axis=alt.Axis(grid=False),
            ),
            x2="end:Q",
            y=alt.Y("share:Q", title="% of the group", scale=alt.Scale(domain=up)),
            y2=alt.datum(0),
            tooltip=[
                alt.Tooltip("value:Q", title="From"),
                alt.Tooltip("end:Q", title="To"),
                alt.Tooltip("rows:Q", title="Rows"),
                alt.Tooltip("share:Q", title="% of the group", format=".1f"),
            ],
        )
        .properties(height=300)
    )


def _bars(data: pd.DataFrame, field: Field, split: Field | None, groups: list) -> alt.Chart:
    data = data.assign(value=data["value"].map(_plain_number))
    order = field.sort(data["value"].unique()) if field.labels else None
    chart = (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, color=COLORS[0])
        .encode(
            x=alt.X("value:N", sort=order, title=field.name, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("share:Q", title="% of the group" if split else "% of rows"),
            tooltip=[
                alt.Tooltip("value:N", title=field.name),
                *([alt.Tooltip("group:N", title=split.name)] if split else []),
                alt.Tooltip("rows:Q", title="Rows"),
                alt.Tooltip("share:Q", title="%", format=".1f"),
            ],
        )
    )
    if split:
        colors = alt.Scale(domain=groups, range=COLORS)
        chart = chart.encode(
            color=alt.Color("group:N", title=split.name, scale=colors),
            xOffset=alt.XOffset("group:N", sort=groups),
        )
    return chart.properties(height=300)


def _plain_number(value) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)
