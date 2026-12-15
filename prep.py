"""Data cleaning and exploratory data analysis for Malligai Fibernet customers."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_raw(path):
    """Load raw customer CSV while preserving all values as strings."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (Antigravity), checked by me
def clean_customers(raw):
    """Clean raw customer records following rules R1 through R8 in order."""
    original_columns = list(raw.columns)
    df = raw.copy()

    # R1: Strip leading and trailing spaces from every value.
    for col in df.columns:
        df[col] = df[col].str.strip()

    # R2: Convert plan and area_type to Title Case.
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Convert monthly_fee into an integer by removing "Rs" and commas.
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(int)
    )

    # R4: Convert churned Yes/No (case-insensitive) into 1/0; drop other values.
    churn_map = {"yes": 1, "no": 0}
    df["churned"] = df["churned"].str.lower().map(churn_map)
    df = df.dropna(subset=["churned"]).copy()
    df["churned"] = df["churned"].astype(int)

    # R5: Remove duplicate customer_id rows, keeping the first occurrence.
    df = df.drop_duplicates(subset=["customer_id"], keep="first").copy()

    # R6: Convert tenure_months to integer; drop empty, zero, and negative values.
    df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce")
    df = df[df["tenure_months"].notna() & (df["tenure_months"] > 0)].copy()
    df["tenure_months"] = df["tenure_months"].astype(int)

    # R7: Convert avg_speed_mbps to numeric while keeping missing values as NaN.
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")

    # R8: Convert count columns to integer dtype.
    for col in ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]:
        df[col] = df[col].astype(int)

    return df[original_columns].reset_index(drop=True)


def churn_rate_by(df, column):
    """Return churn percentage by group, rounded to one decimal and sorted."""
    return (df.groupby(column)["churned"].mean() * 100).round(1).sort_index()


# AI-assisted (Antigravity), checked by me
def _save_eda_charts(clean, out_dir):
    """Save required side-by-side EDA bar charts to out/eda.png."""
    by_payment = churn_rate_by(clean, "payment_mode")
    by_calls = churn_rate_by(clean, "support_calls_last_3m")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].bar(by_payment.index.astype(str), by_payment.values, color=["#2b6cb0", "#dd6b20", "#38a169"])
    axes[0].set_title("Churn Percentage by Payment Mode")
    axes[0].set_xlabel("Payment Mode")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(0, max(by_payment.values) * 1.18)
    for idx, val in enumerate(by_payment.values):
        axes[0].text(idx, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

    axes[1].bar(by_calls.index.astype(str), by_calls.values, color="#3182ce")
    axes[1].set_title("Churn Percentage by Support Calls (Last 3m)")
    axes[1].set_xlabel("Support Calls (Last 3 Months)")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(0, max(by_calls.values) * 1.18)
    for idx, val in enumerate(by_calls.values):
        axes[1].text(idx, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "eda.png", dpi=150)
    plt.close(fig)


# AI-assisted (Antigravity), checked by me
def main(argv=None):
    """Run customer data cleaning, print summary stats, and save outputs."""
    parser = argparse.ArgumentParser(description="Clean Malligai Fibernet customer data.")
    parser.add_argument("path", nargs="?", default="data/customers.csv", help="Path to raw CSV file")
    args = parser.parse_args(argv)

    raw = load_raw(args.path)
    clean = clean_customers(raw)

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {int(clean['avg_speed_mbps'].isna().sum())}")

    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out_dir / "customers_clean.csv", index=False)
    _save_eda_charts(clean, out_dir)

    return 0


if __name__ == "__main__":
    sys.exit(main())
