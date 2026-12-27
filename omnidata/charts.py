"""Turn a query result into a chart. The agent picks the form; the styling is fixed here."""

from dataclasses import dataclass

import altair as alt

from omnidata.tables import QueryResult

KINDS = ("bar", "line", "scatter")
MAX_POINTS = 1000
# Colour-blind-safe on a dark background when used in this order.
COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05"]
MAX_SERIES = {"bar": 4, "line": 4, "scatter": 3}


class ChartError(ValueError):
    """The chart request does not fit the data. The message is written for the LLM to act on."""


@dataclass(frozen=True)
class Chart:
    kind: str
    title: str
    x: str
    y: str
    series: str | None
    data: QueryResult

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ChartError(f"kind must be one of {', '.join(KINDS)}.")
        wanted = [self.x, self.y, *([self.series] if self.series else [])]
        if missing := [name for name in wanted if name not in self.data.columns]:
            raise ChartError(f"Not in the query result: {missing}. It has {self.data.columns}.")
        if not self.data.rows:
            raise ChartError("The query returned no rows.")
        if self.data.truncated:
            raise ChartError("Too many rows. Aggregate in SQL first.")
        numeric = [self.y, self.x] if self.kind == "scatter" else [self.y]
        for name in numeric:
            if not all(isinstance(v, int | float) for v in self._values(name) if v is not None):
                raise ChartError(f'"{name}" must be numeric (CAST it to DOUBLE).')
        if self.series and len(set(self._values(self.series))) > MAX_SERIES[self.kind]:
            raise ChartError(
                f"At most {MAX_SERIES[self.kind]} groups fit in a {self.kind} chart. "
                "Combine the smaller ones in SQL."
            )

    def _values(self, name: str) -> list:
        position = self.data.columns.index(name)
        return [row[position] for row in self.data.rows]

    def draw(self) -> alt.Chart:
        frame = self.data.frame
        if self.series:
            frame[self.series] = frame[self.series].astype(str)
        numeric_x = all(isinstance(v, int | float) for v in self._values(self.x))
        if self.kind == "bar":
            x = alt.X(_field(self.x, "O" if numeric_x else "N"), sort=None, title=_label(self.x))
            x.axis = alt.Axis(labelAngle=0, labelLimit=140)
        else:
            x = alt.X(_field(self.x, "Q" if numeric_x else "O"), title=_label(self.x), sort=None)
            x.scale = alt.Scale(zero=False) if numeric_x else alt.Undefined
        y = alt.Y(_field(self.y, "Q"), title=_label(self.y))
        if self.kind != "bar":
            y.scale = alt.Scale(zero=False)

        base = alt.Chart(frame, title=self.title)
        chart = {
            "bar": base.mark_bar(cornerRadiusEnd=4, color=COLORS[0]),
            "line": base.mark_line(strokeWidth=2, point={"size": 60}, color=COLORS[0]),
            "scatter": base.mark_circle(size=64, opacity=0.75, color=COLORS[0]),
        }[self.kind].encode(x=x, y=y, tooltip=[alt.Tooltip(_field(c)) for c in self.data.columns])
        if self.series:
            chart = chart.encode(
                color=alt.Color(
                    _field(self.series, "N"),
                    title=_label(self.series),
                    scale=alt.Scale(range=COLORS),
                )
            )
            if self.kind == "bar":
                chart = chart.encode(xOffset=alt.XOffset(_field(self.series, "N")))
        return chart.properties(height=320)


def _label(name: str) -> str:
    return name.replace("_", " ")


def _field(name: str, kind: str = "") -> str:
    """Escape characters that Vega-Lite would read as syntax."""
    for character in "\\.[]:":
        name = name.replace(character, "\\" + character)
    return f"{name}:{kind}" if kind else name
