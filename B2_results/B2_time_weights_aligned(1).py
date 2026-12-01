import pandas as pd
from pathlib import Path

# 1. Find the project folder
ROOT = Path(__file__).resolve().parents[2]

# 2. Locate the dataset
file = ROOT / "dataset" / "nypd_cleaned_for_analysis_2021_2025.csv"

# 3. Read the data
df = pd.read_csv(file, low_memory=False)

# 4. Check the dataset
print("Dataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head())


# Step 2: Explore crime categories and time variables

print("\n=== Crime categories ===")
print(df["crime_category"].value_counts(dropna=False))

print("\n=== Time periods ===")
print(df["time_period"].value_counts(dropna=False))

print("\n=== Weekend values ===")
print(df["is_weekend"].value_counts(dropna=False))

print("\n=== Years ===")
print(df["year"].value_counts(dropna=False).sort_index())

print("\n=== Premises groups ===")
print(df["premises_group"].value_counts(dropna=False))


# Step 3: Inspect core offense locations

core_crimes = [
    "Robbery",
    "Felony assault",
    "Grand larceny"
]

candidate = df[
    df["crime_category"].isin(core_crimes)
    & df["premises_group"].isin(["Street / outdoor", "Transit"])
].copy()

print("\n=== Candidate core records ===")
print("Total:", len(candidate))

print("\n=== Counts by crime category ===")
print(candidate["crime_category"].value_counts())

print("\n=== Detailed premises ===")
print(candidate["prem_typ_desc"].value_counts(dropna=False).head(30))

print("\n=== Time period completeness ===")
print(candidate["time_period"].isna().sum())

print("\n=== Weekend completeness ===")
print(candidate["is_weekend"].isna().sum())

# Step 4: Select Manhattan records

print("\n=== Borough values ===")
print(df["boro_nm"].value_counts(dropna=False))

manhattan = df[
    df["boro_nm"].astype("string").str.strip().str.upper() == "MANHATTAN"
].copy()

print("\n=== Manhattan records ===")
print("Total:", len(manhattan))

print("\n=== Manhattan crime categories ===")
print(manhattan["crime_category"].value_counts())

print("\n=== Manhattan time periods ===")
print(manhattan["time_period"].value_counts())


# Step 5: Count crimes across 8 time slots

# Define the order of time periods
period_order = [
    "Night (00–05)",
    "Morning (06–11)",
    "Afternoon (12–17)",
    "Evening (18–23)"
]

# Count incidents by crime, weekend status and time period
time_counts = (
    manhattan.groupby(
        ["crime_category", "is_weekend", "time_period"]
    )
    .size()
    .reset_index(name="count")
)

# Make time slots easier to read
time_counts["day_type"] = time_counts["is_weekend"].map({
    False: "Weekday",
    True: "Weekend"
})

time_counts["time_period"] = pd.Categorical(
    time_counts["time_period"],
    categories=period_order,
    ordered=True
)

time_counts = time_counts.sort_values(
    ["crime_category", "is_weekend", "time_period"]
)

print("\n=== B2: Eight time slots by crime ===")
print(time_counts.to_string(index=False))

print("\n=== Total records checked ===")
print("Original Manhattan:", len(manhattan))
print("Grouped total:", time_counts["count"].sum())



# Step 6: Calculate exploratory time proportions

time_counts["proportion"] = (
    time_counts["count"]
    / time_counts.groupby("crime_category")["count"].transform("sum")
)

print("\n=== Time proportions (exploratory only) ===")
print(
    time_counts[
        ["crime_category", "day_type", "time_period", "proportion"]
    ].to_string(index=False)
)

print("\n=== Check proportions sum to 1 ===")
print(
    time_counts.groupby("crime_category")["proportion"].sum()
)


# Step 7: Define training folds

folds = {
    "F1": (2021, 2022),
    "F2": (2021, 2023),
    "F3": (2021, 2024)
}

for fold, (start_year, end_year) in folds.items():

    train = manhattan[
        manhattan["year"].between(start_year, end_year)
    ].copy()

    print(f"\n=== {fold}: {start_year}-{end_year} ===")
    print("Training records:", len(train))
    print("Years included:")
    print(train["year"].value_counts().sort_index())


# Step 8: Verify year against start_datetime

manhattan["start_datetime_parsed"] = pd.to_datetime(
    manhattan["start_datetime"],
    errors="coerce"
)

year_from_datetime = manhattan["start_datetime_parsed"].dt.year

print("\n=== Missing start_datetime ===")
print(manhattan["start_datetime_parsed"].isna().sum())

print("\n=== Year mismatches ===")
print((manhattan["year"] != year_from_datetime).sum())


# Step 9: Calculate time proportions for each training fold

fold_time_results = []

for fold, (start_year, end_year) in folds.items():

    train = manhattan[
        manhattan["year"].between(start_year, end_year)
    ].copy()

    counts = (
        train.groupby(
            ["crime_category", "is_weekend", "time_period"],
            observed=True
        )
        .size()
        .reset_index(name="count")
    )

    counts["proportion"] = (
        counts["count"]
        / counts.groupby("crime_category")["count"].transform("sum")
    )

    counts["fold"] = fold
    counts["train_start"] = start_year
    counts["train_end"] = end_year

    fold_time_results.append(counts)

fold_time_results = pd.concat(
    fold_time_results,
    ignore_index=True
)

print("\n=== B2: Fold-specific time proportions ===")
print(
    fold_time_results[
        ["fold", "crime_category", "is_weekend",
         "time_period", "count", "proportion"]
    ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
)

print("\n=== Check fold proportions ===")
print(
    fold_time_results.groupby(
        ["fold", "crime_category"]
    )["proportion"].sum()
)


# Step 10: Count weekdays and weekend days in each fold

for fold, (start_year, end_year) in folds.items():

    dates = pd.date_range(
        start=f"{start_year}-01-01",
        end=f"{end_year}-12-31",
        freq="D"
    )

    weekday_days = (dates.dayofweek < 5).sum()
    weekend_days = (dates.dayofweek >= 5).sum()

    print(f"\n=== {fold}: Calendar days ===")
    print("Weekdays:", weekday_days)
    print("Weekend days:", weekend_days)
    print("Total days:", len(dates))


# Step 11: Calculate time multipliers

for fold, (start_year, end_year) in folds.items():

    dates = pd.date_range(
        f"{start_year}-01-01",
        f"{end_year}-12-31",
        freq="D"
    )

    weekday_days = (dates.dayofweek < 5).sum()
    weekend_days = (dates.dayofweek >= 5).sum()

    mask = fold_time_results["fold"] == fold

    slot_days = fold_time_results.loc[
        mask, "is_weekend"
    ].map({
        False: weekday_days,
        True: weekend_days
    })

    expected_share = slot_days / len(dates) / 4

    fold_time_results.loc[mask, "time_multiplier"] = (
        fold_time_results.loc[mask, "proportion"]
        / expected_share
    )

print("\n=== Time multipliers ===")
print(
    fold_time_results[
        ["fold", "crime_category", "is_weekend",
         "time_period", "time_multiplier"]
    ].head(16).to_string(index=False)
)


# Step 12: Validate time multipliers

fold_time_results["expected_share"] = (
    fold_time_results["proportion"]
    / fold_time_results["time_multiplier"]
)

fold_time_results["weighted_multiplier"] = (
    fold_time_results["time_multiplier"]
    * fold_time_results["expected_share"]
)

check = fold_time_results.groupby(
    ["fold", "crime_category"]
)["weighted_multiplier"].sum()

print("\n=== Check weighted time multipliers ===")
print(check)

print("\n=== All close to 1? ===")
import numpy as np
print(np.allclose(check, 1.0))


# Step 13: Save B2 time weights

output_dir = ROOT / "outputs" / "b2"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "b2_time_weights.csv"

columns_to_save = [
    "fold",
    "train_start",
    "train_end",
    "crime_category",
    "is_weekend",
    "time_period",
    "count",
    "proportion",
    "time_multiplier"
]

fold_time_results[columns_to_save].to_csv(
    output_file,
    index=False
)

print("\n=== B2 output saved ===")
print(output_file)
print("Rows:", len(fold_time_results))


# Step 14: Verify saved CSV

saved = pd.read_csv(output_file)

print("\n=== Saved CSV shape ===")
print(saved.shape)

print("\n=== Saved CSV columns ===")
print(saved.columns.tolist())

print("\n=== Missing values ===")
print(saved.isna().sum())


# Step 15: Independent calendar-based validation

calendar_shares = {}

for fold, (start_year, end_year) in folds.items():
    dates = pd.date_range(
        f"{start_year}-01-01",
        f"{end_year}-12-31",
        freq="D"
    )

    for is_weekend in [False, True]:
        days = (dates.dayofweek >= 5).sum() if is_weekend else (dates.dayofweek < 5).sum()

        calendar_shares[(fold, is_weekend)] = days / len(dates) / 4

saved["calendar_share"] = saved.apply(
    lambda row: calendar_shares[
        (row["fold"], row["is_weekend"])
    ],
    axis=1
)

check = (
    saved.assign(
        weighted=saved["time_multiplier"] * saved["calendar_share"]
    )
    .groupby(["fold", "crime_category"])["weighted"]
    .sum()
)

print("\n=== Independent calendar validation ===")
print(check)

print("\n=== All close to 1? ===")
print(np.allclose(check, 1.0))


# Step 16: Check B2 merge keys

merge_keys = [
    "fold",
    "crime_category",
    "is_weekend",
    "time_period"
]

duplicates = saved.duplicated(
    subset=merge_keys
).sum()

print("\n=== B2 merge key validation ===")
print("Total rows:", len(saved))
print("Duplicate keys:", duplicates)
print("Unique keys:", saved[merge_keys].drop_duplicates().shape[0])


# Step 17: Check time multiplier range

print("\n=== B2 multiplier range ===")
print("Minimum:", saved["time_multiplier"].min())
print("Maximum:", saved["time_multiplier"].max())

print("\n=== Non-positive multipliers ===")
print((saved["time_multiplier"] <= 0).sum())


# Step 18: Prepare F3 heatmap data

f3 = saved[saved["fold"] == "F3"].copy()

f3["day_type"] = f3["is_weekend"].map({
    False: "Weekday",
    True: "Weekend"
})

f3["time_slot"] = (
    f3["day_type"] + " " + f3["time_period"]
)

heatmap_data = f3.pivot(
    index="crime_category",
    columns="time_slot",
    values="time_multiplier"
)


# Step 20: Order heatmap time slots

slot_order = [
    "Weekday Night (00–05)",
    "Weekday Morning (06–11)",
    "Weekday Afternoon (12–17)",
    "Weekday Evening (18–23)",
    "Weekend Night (00–05)",
    "Weekend Morning (06–11)",
    "Weekend Afternoon (12–17)",
    "Weekend Evening (18–23)"
]

heatmap_data = heatmap_data[slot_order]


print("\n=== F3 heatmap data ===")
print("Shape:", heatmap_data.shape)
print(heatmap_data.round(2))


# Step 19: Plot F3 time multiplier heatmap

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(14, 6))

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".2f",
    cmap="YlOrRd",
    center=1,
    linewidths=0.5,
    cbar_kws={"label": "Time multiplier"}
)

plt.title("Manhattan Crime Time Multipliers (F3: 2021–2024)")
plt.xlabel("Time slot")
plt.ylabel("Crime category")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

figure_file = output_dir / "b2_time_heatmap_F3.png"

plt.savefig(figure_file, dpi=300, bbox_inches="tight")
plt.close()

print("\n=== Heatmap saved ===")
print(figure_file)


# Step 23: Load B1-B2 aligned primary cases

primary_file = ROOT / "dataset" / "b1_b2_primary_cases_v1.csv"

primary = pd.read_csv(primary_file, low_memory=False)

print("\n=== B1-B2 primary cases ===")
print("Shape:", primary.shape)
print("\nColumns:")
print(primary.columns.tolist())


# Step 24: Recalculate B2 proportions using B1 primary cases

aligned_results = []

for fold, (start_year, end_year) in folds.items():
    train = primary[
        primary["year"].between(start_year, end_year)
    ].copy()

    counts = (
        train.groupby(
            ["crime_category", "is_weekend", "time_period"]
        )
        .size()
        .reset_index(name="count")
    )

    counts["proportion"] = (
        counts["count"]
        / counts.groupby("crime_category")["count"].transform("sum")
    )

    counts["fold"] = fold
    aligned_results.append(counts)

aligned_results = pd.concat(aligned_results, ignore_index=True)

print("\n=== Aligned B2 training counts ===")
print(aligned_results.groupby("fold")["count"].sum())
print("Rows:", len(aligned_results))


# Step 25: Calculate aligned time multipliers

for fold, (start_year, end_year) in folds.items():
    dates = pd.date_range(
        f"{start_year}-01-01",
        f"{end_year}-12-31",
        freq="D"
    )

    weekday_days = (dates.dayofweek < 5).sum()
    weekend_days = (dates.dayofweek >= 5).sum()

    mask = aligned_results["fold"] == fold

    slot_days = aligned_results.loc[
        mask, "is_weekend"
    ].map({
        False: weekday_days,
        True: weekend_days
    })

    expected_share = slot_days / len(dates) / 4

    aligned_results.loc[mask, "time_multiplier"] = (
        aligned_results.loc[mask, "proportion"]
        / expected_share
    )

print("\n=== Aligned B2 time multipliers ===")
print(aligned_results[
    ["fold", "crime_category", "is_weekend",
     "time_period", "time_multiplier"]
].head(8))


# Step 26: Save aligned B2 time weights

aligned_results["train_start"] = aligned_results["fold"].map({
    "F1": 2021, "F2": 2021, "F3": 2021
})

aligned_results["train_end"] = aligned_results["fold"].map({
    "F1": 2022, "F2": 2023, "F3": 2024
})

aligned_file = ROOT / "outputs" / "b2" / "b2_time_weights_aligned.csv"

columns = [
    "fold", "train_start", "train_end",
    "crime_category", "is_weekend", "time_period",
    "count", "proportion", "time_multiplier"
]

aligned_results[columns].to_csv(aligned_file, index=False)

print("\n=== Aligned B2 saved ===")
print(aligned_file)
print("Rows:", len(aligned_results))


# Step 27: Load B1 street-segment scores

b1_file = ROOT / "dataset" / "b1_scores_all_folds_v1.csv"

b1 = pd.read_csv(b1_file, low_memory=False)

print("\n=== B1 street-segment scores ===")
print("Shape:", b1.shape)
print("\nColumns:")
print(b1.columns.tolist())
print("\nFirst 3 rows:")
print(b1.head(3).to_string(index=False))


# Step 28: Merge B1 spatial rates with B2 time weights

merged = b1.merge(
    aligned_results[
        ["fold", "crime_category", "is_weekend",
         "time_period", "time_multiplier"]
    ],
    on=["fold", "crime_category"],
    how="left",
    validate="many_to_many"
)

print("\n=== B1+B2 merged ===")
print("Shape:", merged.shape)
print("Missing time multipliers:",
      merged["time_multiplier"].isna().sum())
print("Unique time slots:",
      merged[["is_weekend", "time_period"]].drop_duplicates().shape[0])


# Step 29: Calculate time-adjusted EB rates

merged["time_adjusted_eb_rate"] = (
    merged["eb_rate"] * merged["time_multiplier"]
)

print("\n=== Time-adjusted EB rates ===")
print(
    merged[
        ["fold", "segment_id", "crime_category",
         "is_weekend", "time_period",
         "eb_rate", "time_multiplier",
         "time_adjusted_eb_rate"]
    ].head(8).to_string(index=False)
)

print("\nMissing adjusted rates:",
      merged["time_adjusted_eb_rate"].isna().sum())


# Step 30: Validate B1+B2 merged keys

keys = [
    "fold", "segment_id", "crime_category",
    "is_weekend", "time_period"
]

print("\n=== B1+B2 validation ===")
print("Duplicate keys:", merged.duplicated(keys).sum())

slot_counts = merged.groupby(
    ["fold", "segment_id", "crime_category"]
).size()

print("Minimum slots:", slot_counts.min())
print("Maximum slots:", slot_counts.max())
print("All have 8 slots:", (slot_counts == 8).all())



# Step 31: Validate aligned B2 normalization

check = aligned_results.copy()

for fold, (start_year, end_year) in folds.items():
    dates = pd.date_range(
        f"{start_year}-01-01",
        f"{end_year}-12-31",
        freq="D"
    )

    weekday_days = (dates.dayofweek < 5).sum()
    weekend_days = (dates.dayofweek >= 5).sum()

    mask = check["fold"] == fold

    check.loc[mask, "calendar_share"] = (
        check.loc[mask, "is_weekend"]
        .map({False: weekday_days, True: weekend_days})
        / len(dates) / 4
    )

check["weighted_multiplier"] = (
    check["time_multiplier"] * check["calendar_share"]
)

totals = check.groupby(
    ["fold", "crime_category"]
)["weighted_multiplier"].sum()

print("\n=== Aligned B2 normalization ===")
print("Minimum:", totals.min())
print("Maximum:", totals.max())
print("All close to 1:", np.allclose(totals, 1))


# Step 32: Validate B1 and B2 training windows

b1_windows = b1[
    ["fold", "train_start", "train_end", "train_years"]
].drop_duplicates().sort_values("fold")

b2_windows = aligned_results[
    ["fold", "train_start", "train_end"]
].drop_duplicates().sort_values("fold")

print("\n=== B1 training windows ===")
print(b1_windows.to_string(index=False))

print("\n=== B2 training windows ===")
print(b2_windows.to_string(index=False))

for fold, (start_year, end_year) in folds.items():
    b1_fold = b1_windows[b1_windows["fold"] == fold]
    b2_fold = b2_windows[b2_windows["fold"] == fold]

    match = (
        len(b1_fold) == 1
        and len(b2_fold) == 1
        and str(b1_fold.iloc[0]["train_start"])[:4] == str(start_year)
        and str(b1_fold.iloc[0]["train_end"])[:4] == str(end_year)
        and int(b2_fold.iloc[0]["train_start"]) == start_year
        and int(b2_fold.iloc[0]["train_end"]) == end_year
        and float(b1_fold.iloc[0]["train_years"]) == end_year-start_year+1
    )

    print(f"{fold} windows match: {match}")


# Step 33: Save final B1+B2 merged scores

output_file = (
    ROOT / "outputs" / "b2" /
    "b1_b2_time_adjusted_scores.csv"
)

merged.to_csv(output_file, index=False)

print("\n=== Final B1+B2 output saved ===")
print("File:", output_file)
print("Rows:", len(merged))
print("Columns:", len(merged.columns))
print("File exists:", output_file.exists())


# Step 34: Verify the saved B1+B2 CSV

saved = pd.read_csv(output_file)

print("\n=== Final CSV verification ===")
print("Shape:", saved.shape)
print("Same row count:", len(saved) == len(merged))

print("Missing adjusted rates:",
      saved["time_adjusted_eb_rate"].isna().sum())

print("Duplicate keys:",
      saved.duplicated([
          "fold", "segment_id", "crime_category",
          "is_weekend", "time_period"
      ]).sum())

print("Adjusted rates nonnegative:",
      (saved["time_adjusted_eb_rate"] >= 0).all())



# Step 35: Generate official B1-aligned B2 heatmap (F3)

import matplotlib.pyplot as plt
import seaborn as sns

# Use the final B1-aligned B2 output
heatmap_data = pd.read_csv(
    ROOT / "outputs" / "b2" / "b2_time_weights_aligned.csv"
)

# Select F3
heatmap_data = heatmap_data[
    heatmap_data["fold"] == "F3"
].copy()

# Create time-slot labels
heatmap_data["day_type"] = heatmap_data["is_weekend"].map({
    False: "Weekday",
    True: "Weekend"
})

heatmap_data["time_slot"] = (
    heatmap_data["day_type"] + " " +
    heatmap_data["time_period"]
)

# Specify column order
periods = [
    "Night (00–05)",
    "Morning (06–11)",
    "Afternoon (12–17)",
    "Evening (18–23)"
]

slot_order = (
    ["Weekday " + p for p in periods] +
    ["Weekend " + p for p in periods]
)

# Create matrix
heatmap_matrix = heatmap_data.pivot(
    index="crime_category",
    columns="time_slot",
    values="time_multiplier"
)

heatmap_matrix = heatmap_matrix[slot_order]

# Draw heatmap
plt.figure(figsize=(15, 6))

sns.heatmap(
    heatmap_matrix,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=1,
    linewidths=0.5,
    cbar_kws={"label": "Time Multiplier"}
)

plt.title(
    "B2 Time-of-Week Multipliers by Crime Category\n"
    "B1-Aligned Sample | F3 Training: 2021–2024",
    fontsize=14
)

plt.xlabel("Time of Week")
plt.ylabel("Crime Category")
plt.xticks(rotation=40, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

# Save the official figure
heatmap_file = (
    ROOT / "outputs" / "b2" /
    "b2_time_heatmap_F3_aligned.png"
)

plt.savefig(heatmap_file, dpi=300, bbox_inches="tight")
plt.close()

print("\n=== Official aligned B2 heatmap ===")
print("Saved to:", heatmap_file)
print("File exists:", heatmap_file.exists())
print("Matrix shape:", heatmap_matrix.shape)
print("Missing values:", heatmap_matrix.isna().sum().sum())
