from io import BytesIO

from matplotlib.figure import Figure
from openai import OpenAI


CHART_PROMPT = """
You are the Chart Agent. The Master Agent has requested a box plot.
Use render_box_plot to draw it. The application supplies the computed
quartiles, whiskers, and outliers directly to the plotting tool.
"""

RENDER_BOX_PLOT_TOOL = {
    "type": "function",
    "name": "render_box_plot",
    "description": "Render the box plot requested by the Master Agent.",
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
}


def render_box_plot(chart_request: dict) -> bytes:
    """Render precomputed box plot statistics as a PNG."""
    figure = Figure(figsize=(7, 4), layout="constrained")
    axis = figure.subplots()

    axis.bxp(
        [chart_request["box"]],
        showfliers=True,
        patch_artist=True,
        boxprops={"facecolor": "#CEE9E3", "edgecolor": "#16776F"},
        medianprops={"color": "#174A45", "linewidth": 2},
        flierprops={"marker": "o", "markersize": 4, "alpha": 0.4},
    )
    axis.set_title(f"Box plot of {chart_request['column']}")
    axis.set_ylabel(chart_request["column"])
    axis.grid(axis="y", alpha=0.2)

    with BytesIO() as output:
        figure.savefig(output, format="png", dpi=160)
        return output.getvalue()


def run_chart_agent(
    client: OpenAI,
    model: str,
    chart_request: dict,
) -> bytes:
    response = client.responses.create(
        model=model,
        instructions=CHART_PROMPT,
        input=f"Create a box plot for column {chart_request['column']!r}.",
        tools=[RENDER_BOX_PLOT_TOOL],
        tool_choice={"type": "function", "name": "render_box_plot"},
        parallel_tool_calls=False,
    )

    calls = [item for item in response.output if item.type == "function_call"]
    if (
        response.status != "completed"
        or len(calls) != 1
        or calls[0].name != "render_box_plot"
    ):
        raise ValueError("The Chart Agent did not request a box plot.")

    return render_box_plot(chart_request)