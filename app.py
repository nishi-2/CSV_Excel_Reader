import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from master_agent import handle_question, inspect_dataset

from dotenv import load_dotenv
load_dotenv()

import os
os.environ['OPENAI_API_KEY'] = os.getenv('OPENAI_API_KEY')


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


def show_chat(df: pd.DataFrame, profile: dict) -> None:
    with st.expander("Available columns"):
        for column in profile["columns"]:
            st.write(f"`{column['name']}` · {column['dtype']}")

    messages = st.session_state["chat_messages"]

    if not messages:
        st.caption(
            "Try asking how many rows there are, which columns have missing "
            "values, or what the median Exam_Score is."
        )

    # Streamlit reruns the script on each submission, so redraw earlier messages.
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask the Master Agent about this dataset",
        key="dataset_chat_input",
    )

    if not question or not question.strip():
        return

    question = question.strip()
    messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        status = st.status("Master Agent is working", expanded=True)

        try:
            answer = handle_question(question, df, status.write)
        except ValueError as exc:
            answer = str(exc)
            status.update(label="Request needs attention", state="error")
        else:
            status.update(label="Response ready", state="complete")

        st.markdown(answer)

    messages.append({"role": "assistant", "content": answer})


def main() -> None:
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

    # Clear the chat when the user deliberately changes the file or worksheet.
    if st.session_state.get("active_dataset_key") != dataset_key:
        st.session_state["active_dataset_key"] = dataset_key
        st.session_state["chat_messages"] = []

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