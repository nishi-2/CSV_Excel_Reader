import json
import math

import pandas as pd
from openai import OpenAI
from scipy.stats import t


def request_calculation(
    client: OpenAI,
    model: str,
    role: str,
    tool_name: str,
    description: str,
    context: dict,
) -> None:
    tool = {
        "type": "function",
        "name": tool_name,
        "description": description,
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    }

    response = client.responses.create(
        model=model,
        instructions=(
            f"You are the {role}. Request {tool_name} for the supplied task. "
            "The application supplies the inputs and executes the calculation."
        ),
        input=json.dumps(context),
        tools=[tool],
        tool_choice={"type": "function", "name": tool_name},
        parallel_tool_calls=False,
    )

    calls = [item for item in response.output if item.type == "function_call"]
    if (
        response.status != "completed"
        or len(calls) != 1
        or calls[0].name != tool_name
    ):
        raise ValueError(f"The {role} did not request its calculation.")


def run_mean_test_agent(
    client: OpenAI,
    model: str,
    column: pd.Series,
    benchmark: float,
    alternative: str,
    alpha: float,
) -> dict:
    if not math.isfinite(benchmark):
        raise ValueError("Enter a finite benchmark mean.")
    if alternative not in {"greater", "less", "two-sided"}:
        raise ValueError("Choose a greater, less, or two-sided alternative.")
    if not 0 < alpha < 1:
        raise ValueError("The significance level must be between 0 and 1.")

    values = column.dropna()
    n = len(values)

    if n < 2:
        raise ValueError("The t-test requires at least two non-missing values.")
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"`{column.name}` contains infinite values.")

    mean = float(values.mean())
    sample_sd = float(values.std(ddof=1))
    if not math.isfinite(mean) or not math.isfinite(sample_sd) or sample_sd == 0:
        raise ValueError(
            "The t-test requires a finite mean and a positive, finite sample SD."
        )

    request_calculation(
        client,
        model,
        role="Mean Tests Agent",
        tool_name="calculate_one_sample_t_test",
        description="Run a one-sample t-test against the benchmark mean.",
        context={
            "column": str(column.name),
            "benchmark": benchmark,
            "alternative": alternative,
            "alpha": alpha,
        },
    )

    degrees_freedom = n - 1
    standard_error = sample_sd / math.sqrt(n)
    statistic = (mean - benchmark) / standard_error

    if alternative == "greater":
        p_value = float(t.sf(statistic, degrees_freedom))
    elif alternative == "less":
        p_value = float(t.cdf(statistic, degrees_freedom))
    else:
        p_value = float(2 * t.sf(abs(statistic), degrees_freedom))

    return {
        "column": str(column.name),
        "n": n,
        "missing_excluded": len(column) - n,
        "mean": mean,
        "standard_error": standard_error,
        "degrees_freedom": degrees_freedom,
        "benchmark": benchmark,
        "alternative": alternative,
        "alpha": alpha,
        "statistic": statistic,
        "p_value": p_value,
    }


def run_estimation_agent(
    client: OpenAI,
    model: str,
    mean: float,
    standard_error: float,
    degrees_freedom: int,
    confidence: float,
) -> dict:
    if not 0 < confidence < 1:
        raise ValueError("The confidence level must be between 0 and 1.")

    request_calculation(
        client,
        model,
        role="Estimation Agent",
        tool_name="calculate_mean_confidence_interval",
        description="Calculate a two-sided t confidence interval for a mean.",
        context={
            "mean": mean,
            "standard_error": standard_error,
            "degrees_freedom": degrees_freedom,
            "confidence": confidence,
        },
    )

    critical_t = float(t.isf((1 - confidence) / 2, degrees_freedom))
    margin = critical_t * standard_error

    return {
        "confidence": confidence,
        "lower": mean - margin,
        "upper": mean + margin,
        "margin": margin,
    }