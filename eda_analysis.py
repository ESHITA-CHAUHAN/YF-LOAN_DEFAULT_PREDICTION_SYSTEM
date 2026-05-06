from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import DATA_PATH, EDA_PLOTS_DIR, TARGET_COL

LIBRARIES_USED = ["pandas", "seaborn", "matplotlib"]

sns.set_theme(style="whitegrid")


def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' missing from dataset.")
    return df


def save_plot(fig, filename: str) -> None:
    EDA_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = EDA_PLOTS_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved plot: {path}")


def plot_eda(df: pd.DataFrame) -> None:
    sample = df.sample(n=min(20000, len(df)), random_state=42)

    # 1. Income distribution (log scale)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(
        sample,
        x="Income",
        bins=60,
        ax=ax,
        color="#6c63ff",
        edgecolor="none",
    )
    ax.set_xscale("log")
    ax.set_title("Income Distribution (Log Scale)")
    ax.set_xlabel("Annual Income (₹, log scale)")
    save_plot(fig, "income_distribution.png")

    # 2. Loan amount distribution with default hue
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(
        sample,
        x="LoanAmount",
        hue=TARGET_COL,
        bins=60,
        ax=ax,
        element="step",
        stat="density",
        common_norm=False,
        palette=["#2a9d8f", "#e76f51"],
        legend=True,
    )
    ax.set_title("Loan Amount Distribution by Default Status")
    ax.set_xlabel("Loan Amount (₹)")
    save_plot(fig, "loan_amount_distribution.png")

    # 3. Credit score distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.kdeplot(
        sample,
        x="CreditScore",
        hue=TARGET_COL,
        fill=True,
        ax=ax,
        palette=["#1d3557", "#ffb703"],
    )
    ax.set_title("Credit Score Density")
    ax.set_xlabel("Credit Score")
    save_plot(fig, "credit_score_distribution.png")

    # 4. Months employed vs default (box plot)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(
        data=sample,
        x=TARGET_COL,
        y="MonthsEmployed",
        palette=["#8ecae6", "#ffafcc"],
        ax=ax,
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No Default", "Default"])
    ax.set_title("Months Employed vs Default Status")
    ax.set_xlabel("")
    ax.set_ylabel("Months Employed")
    save_plot(fig, "months_employed_vs_default.png")

    # 5. Correlation heatmap
    corr_columns = [
        "Age",
        "Income",
        "LoanAmount",
        "CreditScore",
        "MonthsEmployed",
        "NumCreditLines",
        "InterestRate",
        "LoanTerm",
        "DTIRatio",
    ]
    corr = sample[corr_columns].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        corr,
        cmap="RdBu_r",
        linewidths=0.4,
        ax=ax,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8},
        cbar_kws={"shrink": 0.8, "label": "Correlation"},
    )
    ax.set_title("Correlation Heatmap (Numeric Features)")
    save_plot(fig, "correlation_heatmap.png")


def main():
    df = load_dataset()
    plot_eda(df)


if __name__ == "__main__":
    main()

