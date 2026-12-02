import pandas as pd

# Load the original dataset
df = pd.read_csv(
    "data/raw/student_data_100000.csv"
)

print("Missing values before handling:")
print(df[["attendance", "study_hours"]].isnull().sum())

# Calculate medians
attendance_median = df["attendance"].median()
study_hours_median = df["study_hours"].median()

print("\nAttendance median:", attendance_median)
print("Study hours median:", study_hours_median)

# Fill missing values
df["attendance"] = df["attendance"].fillna(
    attendance_median
)

df["study_hours"] = df["study_hours"].fillna(
    study_hours_median
)

# Verify the result
print("\nMissing values after handling:")
print(df.isnull().sum())

# Save the cleaned dataset
df.to_csv(
    "data/processed/student_data_cleaned.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")