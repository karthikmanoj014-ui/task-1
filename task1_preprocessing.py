"""Task 1: Data Cleaning & Preprocessing on the Titanic Dataset."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Titanic-Dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
CLEANED_CSV_PATH = BASE_DIR / "data" / "titanic_cleaned.csv"


def load_and_explore(path: Path) -> pd.DataFrame:
    """Load the raw dataset and print basic schema, types, and missingness info."""
    df = pd.read_csv(path)
    print("=" * 60)
    print("STEP 1: DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print("\nData Types & Non-Null Counts:")
    print(df.info())
    print("\nMissing Values per Column:")
    missing = pd.DataFrame(
        {
            "missing_count": df.isnull().sum(),
            "missing_pct": (df.isnull().mean() * 100).round(2),
        }
    )
    print(missing[missing["missing_count"] > 0])
    print("\nSummary Statistics (Numerical):")
    print(df.describe().round(2))
    return df


def plot_missing_values(df: pd.DataFrame, output_dir: Path) -> None:
    """Save a bar chart and heatmap visualizing missing values."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    missing_counts = df.isnull().sum()
    missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)
    sns.barplot(
        x=missing_counts.index,
        y=missing_counts.values,
        hue=missing_counts.index,
        palette="viridis",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Missing Value Counts by Column")
    axes[0].set_ylabel("Count")
    axes[0].set_xlabel("Column")
    for idx, val in enumerate(missing_counts.values):
        axes[0].text(idx, val + 10, str(val), ha="center", fontweight="bold")

    sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap="magma", ax=axes[1])
    axes[1].set_title("Missing Values Heatmap (Yellow = Missing)")

    plt.tight_layout()
    plt.savefig(output_dir / "01_missing_values.png", dpi=150)
    plt.close()


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute Age and Embarked, preserve Cabin presence indicator, drop unused text IDs."""
    print("\n" + "=" * 60)
    print("STEP 2: HANDLING MISSING VALUES")
    print("=" * 60)
    df = df.copy()

    # Age is right-skewed; median grouped by Sex and Pclass preserves subgroup central tendency
    age_medians = df.groupby(["Sex", "Pclass"])["Age"].transform("median")
    df["Age"] = df["Age"].fillna(age_medians)
    print(f"Age nulls after grouped median imputation: {df['Age'].isnull().sum()}")

    # Embarked has only 2 missing rows; impute with mode
    embarked_mode = df["Embarked"].mode()[0]
    df["Embarked"] = df["Embarked"].fillna(embarked_mode)
    print(f"Embarked imputed with mode '{embarked_mode}'; nulls remaining: {df['Embarked'].isnull().sum()}")

    # Cabin is ~77% missing: extract binary Has_Cabin signal before dropping raw Cabin
    df["Has_Cabin"] = df["Cabin"].notnull().astype(int)
    df = df.drop(columns=["Cabin", "PassengerId", "Name", "Ticket"])
    print("Extracted 'Has_Cabin' and dropped high-cardinality/sparse columns: Cabin, PassengerId, Name, Ticket.")
    print(f"Total remaining missing values: {df.isnull().sum().sum()}")
    return df


def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode binary and nominal categorical columns into numeric features."""
    print("\n" + "=" * 60)
    print("STEP 3: ENCODING CATEGORICAL FEATURES")
    print("=" * 60)
    df = df.copy()

    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True, dtype=int)

    print("Encoded 'Sex' (male=0, female=1) and one-hot encoded 'Embarked' (drop_first=True).")
    print("Columns after encoding:", list(df.columns))
    print(df.head(3))
    return df


def plot_boxplots(df: pd.DataFrame, cols: list[str], title: str, filename: Path) -> None:
    """Plot boxplots for numeric features to inspect outliers."""
    fig, axes = plt.subplots(1, len(cols), figsize=(4.5 * len(cols), 4.5))
    for ax, col in zip(axes, cols):
        sns.boxplot(y=df[col], ax=ax, color="#4C72B0")
        ax.set_title(col)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def remove_outliers_iqr(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Remove rows outside 1.5 * IQR bounds for continuous numerical columns."""
    print("\n" + "=" * 60)
    print("STEP 4: OUTLIER DETECTION & REMOVAL (IQR METHOD)")
    print("=" * 60)
    mask = pd.Series(True, index=df.index)
    for col in cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        col_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        print(f"{col}: Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}, bounds=[{lower:.2f}, {upper:.2f}], outliers={col_outliers}")
        mask &= (df[col] >= lower) & (df[col] <= upper)

    cleaned = df.loc[mask].reset_index(drop=True)
    print(f"Rows before outlier removal: {len(df)} | Rows after: {len(cleaned)} | Removed: {len(df) - len(cleaned)}")
    return cleaned


def scale_numerical_features(df: pd.DataFrame, num_cols: list[str], output_dir: Path) -> pd.DataFrame:
    """Standardize numeric features (z-score) and plot comparison with Min-Max normalization."""
    print("\n" + "=" * 60)
    print("STEP 5: FEATURE SCALING (STANDARDIZATION & NORMALIZATION)")
    print("=" * 60)
    df_scaled = df.copy()

    std_scaler = StandardScaler()
    minmax_scaler = MinMaxScaler()

    std_vals = std_scaler.fit_transform(df[num_cols])
    minmax_vals = minmax_scaler.fit_transform(df[num_cols])

    df_scaled[num_cols] = std_vals

    print("Standardized (mean ~ 0, std ~ 1) summary:")
    print(df_scaled[num_cols].describe().loc[["mean", "std", "min", "max"]].round(4))

    minmax_df = pd.DataFrame(minmax_vals, columns=num_cols)
    print("\nMin-Max Normalized [0, 1] summary (for comparison):")
    print(minmax_df.describe().loc[["mean", "std", "min", "max"]].round(4))

    # Plot original vs StandardScaler vs MinMaxScaler for Age and Fare
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for row_idx, col in enumerate(["Age", "Fare"]):
        sns.histplot(df[col], kde=True, ax=axes[row_idx, 0], color="#4C72B0")
        axes[row_idx, 0].set_title(f"{col} - Original (After Outlier Removal)")

        sns.histplot(df_scaled[col], kde=True, ax=axes[row_idx, 1], color="#55A868")
        axes[row_idx, 1].set_title(f"{col} - Standardized (StandardScaler)")

        sns.histplot(minmax_df[col], kde=True, ax=axes[row_idx, 2], color="#C44E52")
        axes[row_idx, 2].set_title(f"{col} - Normalized (MinMaxScaler)")

    plt.tight_layout()
    plt.savefig(output_dir / "04_scaling_comparison.png", dpi=150)
    plt.close()

    return df_scaled


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    raw_df = load_and_explore(DATA_PATH)
    plot_missing_values(raw_df, OUTPUT_DIR)

    imputed_df = handle_missing_values(raw_df)
    encoded_df = encode_categorical_features(imputed_df)

    outlier_cols = ["Age", "Fare"]
    plot_boxplots(
        encoded_df,
        outlier_cols,
        "Continuous Feature Boxplots (Before Outlier Removal)",
        OUTPUT_DIR / "02_boxplots_before_outlier_removal.png",
    )

    no_outliers_df = remove_outliers_iqr(encoded_df, outlier_cols)
    plot_boxplots(
        no_outliers_df,
        outlier_cols,
        "Continuous Feature Boxplots (After IQR Outlier Removal)",
        OUTPUT_DIR / "03_boxplots_after_outlier_removal.png",
    )

    scale_cols = ["Age", "Fare", "SibSp", "Parch"]
    final_df = scale_numerical_features(no_outliers_df, scale_cols, OUTPUT_DIR)

    final_df.to_csv(CLEANED_CSV_PATH, index=False)
    print("\n" + "=" * 60)
    print(f"Saved cleaned & preprocessed dataset to: {CLEANED_CSV_PATH}")
    print(f"Final dataset shape: {final_df.shape}")
    print("=" * 60)


if __name__ == "__main__":
    main()
