import json
import math

import pandas as pd
from openai import OpenAI
from pandas.api.types import is_bool_dtype, is_numeric_dtype


DESCRIPTIVE_PROMPT = """
You are the Descriptive Statistics Agent.
Request calculate_summary for the selected column. The application supplies the column and executes the tool.

After receiving the tool result:
- If status is "success", return status "success", copy the summary exactly, and set message to null.
- If status is "error", return status "error", set summary to null, and explain the tool's error in one short sentence. Preserve the reason given by the tool. Do not invent statistics.
"""


CALCULATE_SUMMARY_TOOL = {
    "type": "function",
    "name": "calculate_summary",
    "description": "Calculate the mean, median, and all modes for the numeric column already selected by the Master Agent.",
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
}

SUMMARY_PROPERTIES = {
    "column": {"type": "string"},
    "rows_used": {"type": "integer"},
    "missing_excluded": {"type": "integer"},
    "mean": {"type": "number"},
    "median": {"type": "number"},
    "modes": {
        "type": "array",
        "items": {"type": "number"},
    },
}

SUMMARY_RESPONSE_FORMAT = {
    "type": "json_schema",
    "name": "descriptive_result",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["success", "error"],
            },
            "summary": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": SUMMARY_PROPERTIES,
                        "required": list(SUMMARY_PROPERTIES),
                        "additionalProperties": False,
                    },
                    {"type": "null"},
                ],
            },
            "message": {"type": ["string", "null"]},
        },
        "required": ["status", "summary", "message"],
        "additionalProperties": False,
    },
}


def summarize_numeric_column(column: pd.Series) -> dict:
    """Compute the statistics for the column supplied by the master."""
    if not is_numeric_dtype(column) or is_bool_dtype(column):
        raise ValueError(f"`{column.name}` must be a numeric column.")

    values = column.dropna()
    if values.empty:
        raise ValueError(f"`{column.name}` has no non-missing values.")

    return {
        "column": str(column.name),
        "rows_used": len(values),
        "missing_excluded": len(column) - len(values),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "modes": values.mode().tolist(),
    }


def prepare_box_plot(column: pd.Series) -> dict:
    """Compute the values needed to draw a 1.5 × IQR box plot."""
    values = column.dropna()

    if values.empty:
        raise ValueError(f"`{column.name}` has no non-missing values.")

    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"`{column.name}` contains infinite values.")

    quartiles = values.quantile([0.25, 0.50, 0.75], interpolation="linear")
    q1 = float(quartiles.loc[0.25])
    median = float(quartiles.loc[0.50])
    q3 = float(quartiles.loc[0.75])

    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    inside = values.between(lower_fence, upper_fence)
    within_fences = values[inside]

    return {
        "column": str(column.name),
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "outlier_count": int((~inside).sum()),
        "box": {
            "label": str(column.name),
            "q1": q1,
            "med": median,
            "q3": q3,
            "whislo": float(within_fences.min()),
            "whishi": float(within_fences.max()),
            "fliers": values[~inside].tolist(),
        },
    }


def run_descriptive_agent(client: OpenAI, model: str, column: pd.Series,*, include_box_plot: bool = False,) -> dict:
    """Run the specialist's tool call and return its final GPT response."""
    conversation = [
        {
            "role": "user",
            "content": f"Summarize the selected column {column.name!r}.",
        }
    ]

    # Ask GPT to request the statistics tool.
    tool_response = client.responses.create(
        model=model,
        instructions=DESCRIPTIVE_PROMPT,
        input=conversation,
        tools=[CALCULATE_SUMMARY_TOOL],
        tool_choice={"type": "function", "name": "calculate_summary"},
        parallel_tool_calls=False,
    )

    tool_calls = [item for item in tool_response.output if item.type == "function_call"]

    if len(tool_calls) != 1 or tool_calls[0].name != "calculate_summary":
        raise ValueError("Expected one calculate_summary tool call from the specialist.")

    tool_call = tool_calls[0]

    # Execute the requested tool locally on the selected pandas column.
    try:
        summary = summarize_numeric_column(column)
        tool_result = {"status": "success", "summary": summary}
        tool_output = json.dumps(tool_result, allow_nan=False)
    except ValueError as exc:
        tool_result = {"status": "error", "message": str(exc)}
        tool_output = json.dumps(tool_result)


    # Give GPT its original tool call and the matching tool output.
    conversation.extend(tool_response.output)
    conversation.append(
        {
            "type": "function_call_output",
            "call_id": tool_call.call_id,
            "output": tool_output,
        }
    )

    final_response = client.responses.create(
        model=model,
        instructions=DESCRIPTIVE_PROMPT,
        input=conversation,
        text={"format": SUMMARY_RESPONSE_FORMAT},
    )

    # Read and validate the specialist's final response before returning it.
    if final_response.status != "completed" or not final_response.output_text:
        raise ValueError("The specialist did not return a complete summary.")

    try:
        result = json.loads(final_response.output_text)
    except json.JSONDecodeError as exc:
        raise ValueError("The specialist returned invalid JSON.") from exc

    if tool_result["status"] == "error":
        if (
            result["status"] == "error"
            and result["summary"] is None
            and result["message"]
            and result["message"].strip()
        ):
            raise ValueError(result["message"])

        # Use the original validation error if GPT returns an inconsistent result.
        raise ValueError(tool_result["message"])

    if (
        result["status"] != "success"
        or result["summary"] != tool_result["summary"]
        or result["message"] is not None
    ):
        raise ValueError("The specialist's final response differs from the tool result.")

    summary = result["summary"]

    if include_box_plot:
        summary["chart_request"] = prepare_box_plot(column)

    return summary