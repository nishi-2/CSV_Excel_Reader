from io import BytesIO

from matplotlib.figure import Figure
from openai import OpenAI

import numpy as np
from scipy.stats import t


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


RENDER_SAMPLING_HISTOGRAM_TOOL = {
    "type": "function",
    "name": "render_sampling_histogram",
    "description": "Plot simulated sample means using shared histogram bins.",
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
}


def render_sampling_histogram(result: dict) -> bytes:
    distributions = result["distributions"]
    bins = np.histogram_bin_edges(
        np.concatenate([item["sample_means"] for item in distributions]),
        bins=35,
    )

    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axis = figure.subplots()

    for item in distributions:
        axis.hist(
            item["sample_means"],
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2,
            label=f"n = {item['sample_size']}",
        )

    axis.axvline(
        result["source_mean"],
        color="black",
        linestyle="--",
        linewidth=1.4,
        label="Source mean",
    )
    axis.set_title(f"Sampling distributions of the mean — {result['column']}")
    axis.set_xlabel("Sample mean")
    axis.set_ylabel("Density")
    axis.legend()
    axis.grid(axis="y", alpha=0.2)

    with BytesIO() as output:
        figure.savefig(output, format="png", dpi=160)
        return output.getvalue()


def run_sampling_chart_agent(
    client: OpenAI,
    model: str,
    result: dict,
) -> bytes:
    response = client.responses.create(
        model=model,
        instructions=(
            "You are the Chart Agent. Request render_sampling_histogram "
            "to plot the computed sample means supplied by the Master Agent."
        ),
        input=f"Plot the sampling distributions for {result['column']!r}.",
        tools=[RENDER_SAMPLING_HISTOGRAM_TOOL],
        tool_choice={"type": "function", "name": "render_sampling_histogram"},
        parallel_tool_calls=False,
    )

    calls = [item for item in response.output if item.type == "function_call"]
    if (
        response.status != "completed"
        or len(calls) != 1
        or calls[0].name != "render_sampling_histogram"
    ):
        raise ValueError("The Chart Agent did not request a sampling histogram.")

    return render_sampling_histogram(result)


T_TEST_CHART_TOOL = {
    "type": "function",
    "name": "render_t_test_plot",
    "description": "Plot the t distribution and shade the observed p-value region.",
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
}


def run_t_test_chart_agent(client: OpenAI, model: str, result: dict) -> bytes:
    response = client.responses.create(
        model=model,
        instructions=(
            "You are the Chart Agent. Request render_t_test_plot "
            "for the supplied one-sample t-test."
        ),
        input=(
            f"Plot the {result['alternative']} t-test for {result['column']!r}, "
            f"with t={result['statistic']} and df={result['degrees_freedom']}."
        ),
        tools=[T_TEST_CHART_TOOL],
        tool_choice={"type": "function", "name": "render_t_test_plot"},
        parallel_tool_calls=False,
    )

    calls = [item for item in response.output if item.type == "function_call"]
    if (
        response.status != "completed"
        or len(calls) != 1
        or calls[0].name != "render_t_test_plot"
    ):
        raise ValueError("The Chart Agent did not request a t-test plot.")

    df = result["degrees_freedom"]
    statistic = result["statistic"]
    alternative = result["alternative"]

    # Keep the reference distribution readable when the statistic is far out.
    limit = float(t.isf(0.005, df))
    x = np.linspace(-limit, limit, 1_200)
    density = t.pdf(x, df)

    if alternative == "greater":
        tail = x >= statistic
    elif alternative == "less":
        tail = x <= statistic
    else:
        tail = np.abs(x) >= abs(statistic)

    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axis = figure.subplots()
    axis.plot(x, density, color="#16776F", linewidth=2)
    axis.fill_between(
        x, density, where=tail, color="#F2994A", alpha=0.6, label="p-value region"
    )
    axis.set_xlim(-limit, limit)

    if -limit <= statistic <= limit:
        axis.axvline(statistic, color="#263238", linestyle="--", label="Observed t")
    else:
        side = "left" if statistic < 0 else "right"
        axis.text(
            0.02 if side == "left" else 0.98,
            0.88,
            f"Observed t is off-scale to the {side}",
            transform=axis.transAxes,
            ha=side,
        )

    axis.set(
        title=f"One-sample t-test · {result['column']}",
        xlabel=f"t statistic (df = {df:,})",
        ylabel="Density",
    )
    axis.text(
        0.02,
        0.96,
        f"Observed t = {statistic:.3f} · p = {result['p_value']:.4g}",
        transform=axis.transAxes,
        va="top",
    )
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)

    with BytesIO() as output:
        figure.savefig(output, format="png", dpi=160)
        return output.getvalue()