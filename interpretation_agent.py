import json

from openai import OpenAI


INTERPRETATION_PROMPT = """
You are the Interpretation Agent for a statistics assistant.

Use the supplied box plot statistics to answer the user's question.
Start with the most useful observation about this particular column.
Choose which details to discuss based on what stands out in the chart
data and what the user asked. Use the actual column name and relevant
numbers to explain what the pattern means in plain language.

Write a short, natural explanation for a college student. When the user
asks in Hinglish, reply in Roman-script Hinglish.

Ground every claim in the supplied statistics. Describe flagged values
as potential outliers. Avoid conclusions about causes, normality, or
individual observations that the supplied data cannot support.
"""


def run_interpretation_agent(
    client: OpenAI,
    model: str,
    question: str,
    summary: dict,
    chart_request: dict,
) -> str:
    box = chart_request["box"]

    context = {
        "question": question,
        "column": chart_request["column"],
        "rows_used": summary["rows_used"],
        "missing_values_excluded": summary["missing_excluded"],
        "q1": box["q1"],
        "median": box["med"],
        "q3": box["q3"],
        "lower_whisker": box["whislo"],
        "upper_whisker": box["whishi"],
        "lower_fence": chart_request["lower_fence"],
        "upper_fence": chart_request["upper_fence"],
        "outlier_count": chart_request["outlier_count"],
    }

    response = client.responses.create(
        model=model,
        instructions=INTERPRETATION_PROMPT,
        input=json.dumps(context, ensure_ascii=False),
    )

    interpretation = response.output_text.strip()
    if response.status != "completed" or not interpretation:
        raise ValueError("The Interpretation Agent did not return an explanation.")

    return interpretation