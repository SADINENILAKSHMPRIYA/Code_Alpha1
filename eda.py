import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")


def load_data(filepath: str) -> pd.DataFrame:
    """Load a CSV dataset and return a DataFrame."""
    df = pd.read_csv(filepath)
    date_columns = [col for col in df.columns if col.lower() == "date"]
    for col in date_columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def summarize_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary table with data types, missing values, and unique counts."""
    summary = pd.DataFrame({
        "dtype": df.dtypes,
        "missing_count": df.isna().sum(),
        "missing_pct": df.isna().mean() * 100,
        "unique_count": df.nunique(dropna=False),
    })
    return summary


def plot_missing_values(df: pd.DataFrame, output_dir: str):
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        print("No missing values found.")
        return

    plt.figure(figsize=(10, max(4, len(missing) * 0.3)))
    missing.plot(kind="barh", color="tab:orange")
    plt.title("Missing Values by Column")
    plt.xlabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "missing_values.png"))
    plt.close()


def plot_distributions(df: pd.DataFrame, output_dir: str, max_cols: int = 12):
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if not numeric_cols:
        print("No numeric columns available for distribution plots.")
        return

    numeric_cols = numeric_cols[:max_cols]
    n_cols = 3
    n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
    plt.figure(figsize=(n_cols * 5, n_rows * 4))

    for idx, col in enumerate(numeric_cols, 1):
        plt.subplot(n_rows, n_cols, idx)
        sns.histplot(df[col].dropna(), kde=True, color="tab:blue")
        plt.title(col)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "numeric_distributions.png"))
    plt.close()


def plot_correlations(df: pd.DataFrame, output_dir: str):
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if len(numeric_cols) < 2:
        print("Not enough numeric columns to compute correlations.")
        return

    corr = df[numeric_cols].corr()
    plt.figure(figsize=(max(8, len(numeric_cols) * 0.5), max(6, len(numeric_cols) * 0.5)))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "correlation_matrix.png"))
    plt.close()


def analyze_categorical(df: pd.DataFrame, output_dir: str, max_cols: int = 8):
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if not cat_cols:
        print("No categorical columns available for analysis.")
        return

    cat_cols = cat_cols[:max_cols]
    for col in cat_cols:
        counts = df[col].value_counts(dropna=False).nlargest(15)
        plt.figure(figsize=(8, min(6, len(counts) * 0.4 + 2)))
        colors = sns.color_palette("viridis", len(counts))
        plt.barh(counts.index, counts.values, color=colors)
        plt.title(f"Top categories in {col}")
        plt.xlabel("Count")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"categorical_{col}.png"))
        plt.close()


def plot_sales_by_group(df: pd.DataFrame, output_dir: str, group_col: str, value_col: str, filename: str, title: str):
    if group_col not in df.columns or value_col not in df.columns:
        return

    summary = df.groupby(group_col)[value_col].sum().sort_values(ascending=False)
    plt.figure(figsize=(8, max(4, len(summary) * 0.4)))
    colors = sns.color_palette("crest", len(summary))
    plt.barh(summary.index, summary.values, color=colors)
    plt.title(title)
    plt.xlabel(f"Total {value_col.capitalize()}")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename))
    plt.close()


def plot_sales_trend(df: pd.DataFrame, output_dir: str):
    date_cols = [col for col in df.columns if col.lower() == "date"]
    if not date_cols or "sales" not in df.columns:
        return

    date_col = date_cols[0]
    if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        return

    trend = df.groupby(date_col)["sales"].sum().sort_index()
    plt.figure(figsize=(10, 5))
    sns.lineplot(x=trend.index, y=trend.values, marker="o", color="tab:blue")
    plt.title("Sales Trend Over Time")
    plt.xlabel("Date")
    plt.ylabel("Total Sales")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "sales_trend.png"))
    plt.close()


def plot_profit_vs_sales(df: pd.DataFrame, output_dir: str):
    if "sales" not in df.columns or "profit" not in df.columns:
        return

    plt.figure(figsize=(8, 6))
    if "product" in df.columns:
        sns.scatterplot(data=df, x="sales", y="profit", hue="product", palette="muted", s=100)
        plt.legend(title="Product", bbox_to_anchor=(1.05, 1), loc="upper left")
    else:
        plt.scatter(df["sales"], df["profit"], color="tab:blue")
    plt.title("Profit vs Sales")
    plt.xlabel("Sales")
    plt.ylabel("Profit")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "profit_vs_sales.png"))
    plt.close()


def save_analysis_summary(df: pd.DataFrame, output_dir: str):
    lines = [
        f"Rows: {df.shape[0]}",
        f"Columns: {df.shape[1]}",
    ]

    if "sales" in df.columns:
        lines.extend([
            f"Average sales: {df['sales'].mean():.2f}",
            f"Maximum sales: {df['sales'].max():.2f}",
            f"Minimum sales: {df['sales'].min():.2f}",
        ])

    if "profit" in df.columns:
        lines.extend([
            f"Average profit: {df['profit'].mean():.2f}",
            f"Maximum profit: {df['profit'].max():.2f}",
            f"Minimum profit: {df['profit'].min():.2f}",
        ])

    if "region" in df.columns and "sales" in df.columns:
        top_region = df.groupby("region")["sales"].sum().idxmax()
        lines.append(f"Top region by sales: {top_region}")

    if "product" in df.columns and "sales" in df.columns:
        top_product = df.groupby("product")["sales"].sum().idxmax()
        lines.append(f"Top product by sales: {top_product}")

    summary_path = os.path.join(output_dir, "eda_analysis_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"Saved analysis summary to {summary_path}")


def save_summary(summary: pd.DataFrame, output_dir: str):
    summary_path = os.path.join(output_dir, "data_summary.csv")
    summary.to_csv(summary_path)
    print(f"Saved data summary to {summary_path}")


def create_output_dir(base_dir: str = "eda_outputs") -> str:
    os.makedirs(base_dir, exist_ok=True)
    return base_dir


def main():
    parser = argparse.ArgumentParser(description="Run EDA on a CSV dataset.")
    parser.add_argument("dataset", help="Path to the CSV file to analyze.")
    args = parser.parse_args()

    df = load_data(args.dataset)
    print(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns.")

    summary = summarize_data(df)
    print("\nData Summary:")
    print(summary)

    output_dir = create_output_dir()
    save_summary(summary, output_dir)
    save_analysis_summary(df, output_dir)
    plot_missing_values(df, output_dir)
    plot_distributions(df, output_dir)
    plot_correlations(df, output_dir)
    plot_sales_by_group(df, output_dir, "region", "sales", "sales_by_region.png", "Total Sales by Region")
    plot_sales_by_group(df, output_dir, "product", "sales", "sales_by_product.png", "Total Sales by Product")
    plot_sales_trend(df, output_dir)
    plot_profit_vs_sales(df, output_dir)
    analyze_categorical(df, output_dir)

    print(f"EDA outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
