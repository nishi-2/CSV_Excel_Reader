import json

import numpy as np
import pandas as pd
from openai import OpenAI


SAMPLING_TOOL = {
    "type": "function",
    "name": "simulate_sample_means",
    "description": (
        "Draw repeated samples with replacement and calculate each sample's mean."
    ),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
}


def simulate_sample_means(
    column: pd.Series,
    sample_sizes: list[int],
    repetitions: int = 2_000,
    seed: int = 42,
) -> dict:
    values = column.dropna().to_numpy(dtype=float)

    if values.size < 2:
        raise ValueError("Choose a column with at least two non-missing values.")
    if not np.isfinite(values).all():
        raise ValueError(f"`{column.name}` contains infinite values.")
    if (
        not 1 <= len(sample_sizes) <= 4
        or len(set(sample_sizes)) != len(sample_sizes)
        or any(not 1 <= size <= 500 for size in sample_sizes)
    ):
        raise ValueError("Choose one to four distinct sample sizes from 1 to 500.")
    if not 2 <= repetitions <= 10_000:
        raise ValueError("Choose between 2 and 10,000 repetitions.")
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError("Choose a random seed between 0 and 4,294,967,295.")

    rng = np.random.default_rng(seed)
    source_sd = float(values.std(ddof=0))
    distributions = []

    for size in sample_sizes:
        samples = rng.choice(values, size=(repetitions, size), replace=True)
        sample_means = samples.mean(axis=1)

        distributions.append(
            {
                "sample_size": size,
                "sample_means": sample_means,
                "mean_of_means": float(sample_means.mean()),
                "simulated_se": float(sample_means.std(ddof=1)),
                "theoretical_se": source_sd / np.sqrt(size),
            }
        )

    return {
        "column": str(column.name),
        "rows_used": len(values),
        "missing_excluded": len(column) - len(values),
        "source_mean": float(values.mean()),
        "repetitions": repetitions,
        "seed": seed,
        "distributions": distributions,
    }


def run_sampling_agent(
    client: OpenAI,
    model: str,
    column: pd.Series,
    sample_sizes: list[int],
    repetitions: int,
    seed: int,
) -> dict:
    response = client.responses.create(
        model=model,
        instructions=(
            "You are the Sampling Distribution Agent. Request "
            "simulate_sample_means for the selected column and settings. "
            "The application supplies the data and executes the simulation."
        ),
        input=json.dumps(
            {
                "column": str(column.name),
                "sample_sizes": sample_sizes,
                "repetitions": repetitions,
                "seed": seed,
                "replacement": True,
            }
        ),
        tools=[SAMPLING_TOOL],
        tool_choice={"type": "function", "name": "simulate_sample_means"},
        parallel_tool_calls=False,
    )

    calls = [item for item in response.output if item.type == "function_call"]
    if (
        response.status != "completed"
        or len(calls) != 1
        or calls[0].name != "simulate_sample_means"
    ):
        raise ValueError("The Sampling Distribution Agent did not request a simulation.")

    return simulate_sample_means(column, sample_sizes, repetitions, seed)