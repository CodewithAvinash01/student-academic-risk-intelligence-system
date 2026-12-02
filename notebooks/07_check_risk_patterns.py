import pandas as pd

# Load cleaned dataset
df = pd.read_csv(
    "data/processed/student_data_cleaned.csv"
)

# 1. Final score ranges for each risk category
print("Final Score Ranges by Risk Category:")

print(
    df.groupby("risk_category", observed=True)["final_score"]
    .agg(["min", "max", "mean", "median"])
    .round(2)
)

# 2. Average attendance by risk category
print("\nAverage Attendance by Risk Category:")

print(
    df.groupby("risk_category", observed=True)["attendance"]
    .mean()
    .round(2)
)

# 3. Average study hours by risk category
print("\nAverage Study Hours by Risk Category:")

print(
    df.groupby("risk_category", observed=True)["study_hours"]
    .mean()
    .round(2)
)

# 4. Risk category distribution within final score ranges
df["score_range"] = pd.cut(
    df["final_score"],
    bins=[-1, 40, 60, 80, 100],
    labels=["0-40", "41-60", "61-80", "81-100"]
)

print("\nRisk Category Percentages Within Score Ranges:")

score_table = pd.crosstab(
    df["score_range"],
    df["risk_category"],
    normalize="index"
) * 100

print(score_table.round(2))