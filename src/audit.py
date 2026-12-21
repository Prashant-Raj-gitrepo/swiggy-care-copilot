
from src.data import load_data, DOCS_DIR


def audit_dataset(df, name):
    """Create a detailed audit report for a dataset."""

    report = []

    report.append(f"\n{'=' * 55}")
    report.append(f"{name.upper()} DATA AUDIT")
    report.append(f"{'=' * 55}")

    # 1. Dataset shape
    report.append("\n1. Dataset Shape")
    report.append(f"Rows: {df.shape[0]}")
    report.append(f"Columns: {df.shape[1]}")

    # 2. Column names and data types
    report.append("\n2. Column Names and Data Types")

    for column, dtype in df.dtypes.items():
        report.append(f"{column}: {dtype}")

    # 3. Missing values
    report.append("\n3. Missing Values")

    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if missing.empty:
        report.append("No missing values found.")
    else:
        for column, count in missing.items():
            percentage = (count / len(df)) * 100
            report.append(
                f"{column}: {count} ({percentage:.2f}%)"
            )

    # 4. Duplicate records
    report.append("\n4. Duplicate Records")
    report.append(f"Exact duplicate rows: {df.duplicated().sum()}")

    # 5. Numerical summary
    report.append("\n5. Numerical Summary")

    numeric = df.select_dtypes(include="number")

    if not numeric.empty:
        report.append(numeric.describe().round(2).to_string())

    # 6. Outlier detection using IQR
    report.append("\n6. Outlier Detection (IQR Method)")

    for column in numeric.columns:

        # Skip binary columns
        if numeric[column].nunique() <= 2:
            continue

        q1 = numeric[column].quantile(0.25)
        q3 = numeric[column].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = (
            (numeric[column] < lower) |
            (numeric[column] > upper)
        ).sum()

        report.append(
            f"{column}: {outliers} potential outliers"
        )

    # 7. Categorical distributions
    report.append("\n7. Categorical Distributions")

    categorical = df.select_dtypes(
        include=["object", "category"]
    )

    for column in categorical.columns:
        report.append(f"\n{column}:")
        report.append(
            df[column].value_counts(dropna=False).to_string()
        )

    return "\n".join(report)


def main():

    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    orders, tickets = load_data()

    orders_report = audit_dataset(orders, "Orders")
    tickets_report = audit_dataset(tickets, "Tickets")

    complete_report = (
        "# Swiggy Care Copilot - Data Audit Report\n"
        + orders_report
        + "\n\n"
        + tickets_report
    )

    report_path = DOCS_DIR / "data_audit_report.md"

    report_path.write_text(
        complete_report,
        encoding="utf-8"
    )

    print(complete_report)

    print("\nAudit report saved successfully:")
    print(report_path)


if __name__ == "__main__":
    main()
