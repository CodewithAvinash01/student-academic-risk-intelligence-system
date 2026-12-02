import pandas as pd

# Load the cleaned dataset
df = pd.read_csv(
    "data/processed/student_data_cleaned.csv"
)

# Select important academic features
features = [
    "attendance",
    "study_hours",
    "past_failures",
    "assignments_completed_pct",
    "previous_grade",
    "final_score"
]

# Calculate median values by risk category
print("Median Academic Features by Risk Category:")

print(
    df.groupby("risk_category")[features]
    .median()
    .round(2)
)

# Check the relationship between risk category
# and past academic failures
print("\nPast Failures by Risk Category:")

print(
    pd.crosstab(
        df["past_failures"],
        df["risk_category"]
    )
)

# Check whether risk category and final score
# are perfectly aligned
print("\nRisk Category and Final Score Summary:")

print(
    df.groupby("risk_category")["final_score"]
    .agg(["min", "max", "mean", "median"])
    .round(2)
)