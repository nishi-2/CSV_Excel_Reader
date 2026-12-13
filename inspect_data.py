from pathlib import Path
import pandas as pd


def main() -> None:
    project_dir = Path(__file__).resolve().parent  # to find the parent folder containing the script
    csv_path = project_dir/"Data"/"StudentPerformanceFactors.csv"

    if not csv_path.is_file():
        raise SystemExit(f"CSV file not found: {csv_path}\n.Check the file name inside the data folder.")

    df = pd.read_csv(csv_path)
    rows, columns = df.shape

    print(f"Dataset: {csv_path.name}")
    print(f"Rows: {rows} | Columns: {columns}")

    print("\nColumn names and detected types:")
    print(df.dtypes.to_string())

    print("\nColumns with missing values:")
    missing_counts = df.isna().sum()
    columns_with_missing = missing_counts[missing_counts > 0]

    if columns_with_missing.empty:
        print("No missing values found.")
    else:
        print(columns_with_missing.sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()