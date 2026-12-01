
from pathlib import Path
import pandas as pd

# Project directory
ROOT = Path(__file__).resolve().parents[2]

# Load existing B1+B2 integrated scores
input_file = ROOT / "outputs" / "b2" / "b1_b2_time_adjusted_scores.csv"

df = pd.read_csv(input_file)

print("=== B2 Equal-weighted Score: Input Check ===")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nCrime categories:")
print(sorted(df["crime_category"].unique()))

print("\nNumber of folds:", df["fold"].nunique())
print("Number of segments:", df["segment_id"].nunique())

print("\nMissing adjusted rates:", df["time_adjusted_eb_rate"].isna().sum())


# Step 37: Calculate equal-weighted composite scores

group_cols = ["fold", "segment_id", "is_weekend", "time_period"]

equal_scores = (
    df.groupby(group_cols, as_index=False)
    .agg(
        equal_weight_score=("time_adjusted_eb_rate", "sum"),
        n_categories=("crime_category", "nunique")
    )
)

print("\n=== Step 37: Equal-weighted Scores ===")
print("Shape:", equal_scores.shape)
print("\nFirst 10 rows:")
print(equal_scores.head(10).to_string(index=False))

print("\nCategory count distribution:")
print(equal_scores["n_categories"].value_counts().sort_index())

print("\nMissing scores:", equal_scores["equal_weight_score"].isna().sum())
print("Negative scores:", (equal_scores["equal_weight_score"] < 0).sum())


# Step 38: Save equal-weighted scores

output_file = ROOT / "outputs" / "b2" / "b2_segment_equal_weight_scores.csv"

equal_scores.to_csv(output_file, index=False)

# Verify saved file
saved = pd.read_csv(output_file)

print("\n=== Step 38: Final Output Verification ===")
print("Saved to:", output_file)
print("File exists:", output_file.exists())
print("Shape:", saved.shape)
print("Same row count:", len(saved) == len(equal_scores))
print("Missing scores:", saved["equal_weight_score"].isna().sum())
print("Duplicate keys:", saved.duplicated(
    subset=["fold", "segment_id", "is_weekend", "time_period"]
).sum())


# Step 40: Calculate severity-weighted composite scores

severity_weights = {
    "Petit larceny": 1,
    "Grand larceny": 2,
    "Motor vehicle theft": 3,
    "Burglary": 3,
    "Felony assault": 5,
    "Robbery": 5
}

# Check whether all categories have assigned weights
print("\n=== Step 40: Severity Weight Check ===")
print("Missing weight categories:",
      set(df["crime_category"].unique()) - set(severity_weights))

# Assign weights
df["severity_weight"] = df["crime_category"].map(severity_weights)

# Calculate weighted rate for each crime category
df["weighted_rate"] = (
    df["time_adjusted_eb_rate"] * df["severity_weight"]
)

# Aggregate to segment × fold × time slot
severity_scores = (
    df.groupby(
        ["fold", "segment_id", "is_weekend", "time_period"],
        as_index=False
    )
    .agg(
        severity_weighted_score=("weighted_rate", "sum"),
        n_categories=("crime_category", "nunique")
    )
)

print("\n=== Step 40: Severity-weighted Scores ===")
print("Shape:", severity_scores.shape)
print("\nFirst 10 rows:")
print(severity_scores.head(10).to_string(index=False))

print("\nMissing weights:", df["severity_weight"].isna().sum())
print("Missing scores:",
      severity_scores["severity_weighted_score"].isna().sum())
print("Negative scores:",
      (severity_scores["severity_weighted_score"] < 0).sum())

print("\nCategory count distribution:")
print(severity_scores["n_categories"].value_counts().sort_index())


# Step 41: Merge and save both composite scores

group_cols = ["fold", "segment_id", "is_weekend", "time_period"]

combined_scores = equal_scores[
    group_cols + ["equal_weight_score"]
].merge(
    severity_scores[
        group_cols + ["severity_weighted_score"]
    ],
    on=group_cols,
    how="inner",
    validate="one_to_one"
)

output_file = (
    ROOT / "outputs" / "b2" / "b2_segment_composite_scores.csv"
)

combined_scores.to_csv(output_file, index=False)

# Verify saved output
saved = pd.read_csv(output_file)

print("\n=== Step 41: Combined Scores Verification ===")
print("Saved to:", output_file)
print("File exists:", output_file.exists())
print("Shape:", saved.shape)
print("Expected rows:", len(equal_scores))
print("Same row count:", len(saved) == len(equal_scores))

print("Missing equal scores:",
      saved["equal_weight_score"].isna().sum())
print("Missing severity scores:",
      saved["severity_weighted_score"].isna().sum())

print("Duplicate keys:",
      saved.duplicated(subset=group_cols).sum())

print("Severity score below equal score:",
      (saved["severity_weighted_score"]
       < saved["equal_weight_score"]).sum())

print("\nFirst 10 rows:")
print(saved.head(10).to_string(index=False))
