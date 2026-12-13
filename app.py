from pathlib import Path

import pandas as pd
import streamlit as st


def main() -> None:
    st.set_page_config(page_title="CSV and Excel Statistics Assistant")

    st.title("CSV and Excel Statistics Assistant")
    st.write("Upload a dataset to preview its rows and inspect its columns.")

    uploaded_file = st.file_uploader("Choose a CSV or Excel file", type=["csv", "xlsx"],)

    if uploaded_file is None:
        return

    extension = Path(uploaded_file.name).suffix.lower()

    try:
        if extension == ".csv":
            df = pd.read_csv(uploaded_file)
        else:
            with pd.ExcelFile(uploaded_file, engine="openpyxl") as workbook:
                sheet_name = st.selectbox("Choose a worksheet", workbook.sheet_names)
                df = workbook.parse(sheet_name)

    except pd.errors.EmptyDataError:
        st.error("The CSV is empty or has no column headers.")
        return
    except UnicodeDecodeError:
        st.error("Could not read this CSV as UTF-8. Save it as UTF-8 and try again.")
        return
    except Exception as exc:
        st.error(f"Could not read {uploaded_file.name}: {exc}")
        return

    rows, columns = df.shape
    row_metric, column_metric = st.columns(2)
    row_metric.metric("Rows", f"{rows:,}")
    column_metric.metric("Columns", columns)

    if df.empty:
        st.warning("This file or worksheet has no data rows.")

    st.subheader("First 10 rows")
    st.dataframe(df.head(10), hide_index=True)

    st.subheader("Column types and missing values")
    column_summary = pd.DataFrame(
        {
            "Column": df.columns,
            "Detected type": df.dtypes.astype(str).to_numpy(),
            "Missing values": df.isna().sum().to_numpy(),
        }
    )
    st.dataframe(column_summary, hide_index=True)


if __name__ == "__main__":
    main()