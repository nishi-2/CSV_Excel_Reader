import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from master_agent import handle_question, inspect_dataset


def show_inspection(df: pd.DataFrame, profile: dict) -> None:
    rows, columns, missing, duplicates = st.columns(4)

    rows.metric("Rows", f"{profile['rows']:,}")
    columns.metric("Columns", f"{profile['column_count']:,}")
    missing.metric("Missing cells", f"{profile['missing_cells']:,}")
    duplicates.metric("Duplicate rows", f"{profile['duplicate_rows']:,}")

    st.subheader("Columns and data types")
    column_details = pd.DataFrame(profile["columns"]).rename(
        columns={
            "name": "Column",
            "dtype": "Data type",
            "is_numeric": "Numeric",
            "missing": "Missing values",
        }
    )
    st.dataframe(column_details, hide_index=True)

    st.subheader("First 10 rows")
    st.dataframe(df.head(10), hide_index=True)


def render_chat_content(message: dict, message_index: int) -> None:
    st.markdown(message["content"])

    chart_png = message.get("chart_png")
    if chart_png is None:
        return

    st.image(chart_png, caption=message["chart_caption"])

    st.download_button(
        label="Download image",
        data=chart_png,
        file_name=message.get("chart_filename", "chart.png"),
        mime="image/png",
        key=f"download_chart_{message_index}",
    )


def show_chat(df: pd.DataFrame, profile: dict) -> None:
    with st.expander("Available columns"):
        for column in profile["columns"]:
            st.write(f"`{column['name']}` · {column['dtype']}")

    messages = st.session_state["chat_messages"]

    if not messages:
        st.caption(
            "Try: How many rows are there? · "
            "Which columns have missing values? · "
            "Summarize Exam_Score, show a box plot, and interpret it."
        )

    # Redraw earlier messages and charts using their original indices.
    for message_index, message in enumerate(messages):
        with st.chat_message(message["role"]):
            render_chat_content(message, message_index)

    question = st.chat_input(
        "Ask the Master Agent about this dataset",
        key="dataset_chat_input",
    )

    if not question or not question.strip():
        return

    user_message = {"role": "user", "content": question.strip()}
    messages.append(user_message)

    with st.chat_message("user"):
        render_chat_content(user_message, len(messages) - 1)

    with st.chat_message("assistant"):
        status = st.status("Master Agent is working", expanded=True)

        try:
            answer = handle_question(
                        user_message["content"],
                        df,
                        status.write,
                        previous_result=st.session_state.get("last_interpretation_context"),
                    )
        except ValueError as exc:
            answer = str(exc)
            status.update(label="Request needs attention", state="error")
        else:
            status.update(label="Response ready", state="complete")

        if isinstance(answer, dict):
            if answer.get("interpretation_context") is not None:
                st.session_state["last_interpretation_context"] = answer["interpretation_context"]
            assistant_message = {
                "role": "assistant",
                "content": answer["text"],
                "chart_png": answer["chart_png"],
                "chart_caption": answer["chart_caption"],
                "chart_filename": answer.get("chart_filename", "chart.png"),
            }
        else:
            assistant_message = {
                "role": "assistant",
                "content": answer,
            }

        # The next list index is also the key used when this message is redrawn.
        render_chat_content(assistant_message, len(messages))

    messages.append(assistant_message)


def main() -> None:
    load_dotenv(Path(__file__).resolve().with_name(".env"))

    st.set_page_config(page_title="CSV and Excel Statistics Assistant")
    st.title("CSV and Excel Statistics Assistant")

    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file",
        type=["csv", "xlsx"],
        key="dataset_upload",
    )

    if uploaded_file is None:
        st.info("Upload a dataset to inspect it or start chatting.")
        return

    extension = Path(uploaded_file.name).suffix.lower()
    sheet_name = None

    try:
        if extension == ".csv":
            df = pd.read_csv(uploaded_file)
        else:
            with pd.ExcelFile(uploaded_file, engine="openpyxl") as workbook:
                sheet_name = st.selectbox(
                    "Choose a worksheet",
                    workbook.sheet_names,
                    key="dataset_worksheet",
                )
                df = workbook.parse(sheet_name)
    except pd.errors.EmptyDataError:
        st.error("The CSV is empty or has no column headers.")
        return
    except UnicodeDecodeError:
        st.error("Save the CSV as UTF-8 and try again.")
        return
    except Exception as exc:
        st.error(f"Could not read {uploaded_file.name}: {exc}")
        return

    file_hash = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
    dataset_key = (uploaded_file.name, file_hash, sheet_name)

    if st.session_state.get("active_dataset_key") != dataset_key:
        st.session_state["active_dataset_key"] = dataset_key
        st.session_state["chat_messages"] = []
        st.session_state.pop("last_interpretation_context", None)

    profile = inspect_dataset(df)
    inspect_tab, chat_tab = st.tabs(
        ["Inspect Dataset", "Chat with Master Agent"]
    )

    with inspect_tab:
        show_inspection(df, profile)

    with chat_tab:
        show_chat(df, profile)


if __name__ == "__main__":
    main()