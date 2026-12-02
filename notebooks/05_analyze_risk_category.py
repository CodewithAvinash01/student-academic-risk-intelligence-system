import pandas as pd

df = pd.read_csv("data/processed/student_data_cleaned.csv")

print("Risk Category Counts:")
print(df["risk_category"].value_counts())

print("\nAverage Academic Features by Risk Category:")
print(
    df.groupby("risk_category")[
        [
            "attendance",
            "study_hours",
            "past_failures",
            "assignments_completed_pct",
            "previous_grade",
            "final_score",
        ]
    ].mean().round(2)
)

print("\nFinal Score Statistics by Risk Category:")
print(df.groupby("risk_category")["final_score"].describe().round(2))

print("\nRisk Category vs Final Score:")
score_ranges = pd.cut(
    df["final_score"],
    bins=[-1, 40, 60, 80, 100],
    labels=["0-40", "41-60", "61-80", "81-100"],
)

print(pd.crosstab(score_ranges, df["risk_category"]))