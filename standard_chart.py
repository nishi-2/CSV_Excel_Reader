from io import BytesIO

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from openai import OpenAI


def run_standard_chart_agent(
    client: OpenAI, model: str, df: pd.DataFrame,
    kind: str, y_column: str, x_column: str | None,
) -> tuple[bytes, dict]:
    response = client.responses.create(
        model=model,
        instructions=(
            "You are the Chart Agent. Request render_standard_chart for the "
            "selected chart. The application supplies the data and chart settings."
        ),
        input=f"Create a {kind} for Y={y_column!r}, X={x_column!r}.",
        tools=[{
            "type": "function",
            "name": "render_standard_chart",
            "description": "Draw a histogram, trend, or scatterplot from uploaded data.",
            "strict": True,
            "parameters": {
                "type": "object", "properties": {}, "required": [],
                "additionalProperties": False,
            },
        }],
        tool_choice={"type": "function", "name": "render_standard_chart"},
        parallel_tool_calls=False,
    )
    calls = [item for item in response.output if item.type == "function_call"]
    if response.status != "completed" or len(calls) != 1 or calls[0].name != "render_standard_chart":
        raise ValueError("The Chart Agent did not request the chart.")
    return render_standard_chart(df, kind, y_column, x_column)


def render_standard_chart(
    df: pd.DataFrame, kind: str, y_column: str, x_column: str | None,
) -> tuple[bytes, dict]:
    if kind not in {"histogram", "trend", "scatter"}:
        raise ValueError("Unsupported chart type.")
    if kind == "scatter" and x_column is None:
        raise ValueError("A scatterplot needs an X column and a Y column.")

    def numeric_values(name: str) -> np.ndarray:
        matches = [key for key in df.columns if str(key) == name]
        if len(matches) != 1:
            raise ValueError(f"Choose an unambiguous column name for {name!r}.")
        values = df[matches[0]]
        if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_complex_dtype(values):
            raise ValueError(f"{name!r} must be a real numeric column.")
        return values.to_numpy(dtype=float, na_value=np.nan)

    y = numeric_values(y_column)
    x = numeric_values(x_column) if x_column is not None else np.arange(1, len(df) + 1)
    valid = np.isfinite(y) & np.isfinite(x)
    x, y = x[valid], y[valid]
    if not y.size:
        raise ValueError("There are no finite observations for this chart.")

    evidence = {
        "chart": kind, "y_column": y_column, "rows_plotted": len(y),
        "rows_excluded": len(df) - len(y),
        "y_min": float(y.min()), "y_median": float(np.median(y)), "y_max": float(y.max()),
    }
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    if kind == "histogram":
        counts, edges = np.histogram(y, bins=25)
        ax.stairs(counts, edges, fill=True, color="#16776F", alpha=0.7)
        ax.set(xlabel=y_column, ylabel="Count", title=f"Histogram of {y_column}")
        evidence.update(bin_edges=edges.tolist(), bin_counts=counts.tolist())
    elif kind == "scatter":
        ax.scatter(x, y, s=14, alpha=0.5, color="#16776F")
        ax.set(xlabel=x_column, ylabel=y_column, title=f"{y_column} vs {x_column}")
        correlation = None
        if len(y) > 1 and np.ptp(x) > 0 and np.ptp(y) > 0:
            value = float(np.corrcoef(x, y)[0, 1])
            correlation = value if np.isfinite(value) else None
        evidence.update(x_column=x_column, pearson_r=correlation)
    else:
        order = np.argsort(x, kind="stable")
        x, y = x[order], y[order]
        label = x_column or "Uploaded row position"
        ax.plot(x, y, color="#16776F", linewidth=1.4)
        ax.set(xlabel=label, ylabel=y_column, title=f"Trend of {y_column} by {label}")
        evidence.update(
            x_axis=label, x_first=float(x[0]), x_last=float(x[-1]),
            y_first=float(y[0]), y_last=float(y[-1]),
            ordered_segment_means=[float(group.mean()) for group in np.array_split(y, min(5, len(y)))],
        )

    ax.grid(alpha=0.2)
    with BytesIO() as output:
        fig.savefig(output, format="png", dpi=160)
        return output.getvalue(), evidence
