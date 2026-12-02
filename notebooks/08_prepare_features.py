import pandas as pd

# Load the cleaned dataset
df = pd.read_csv(
    "data/processed/student_data_cleaned.csv"
)

# Select input features
features = [
    "attendance",
    "study_hours",
    "past_failures",
    "assignments_completed_pct",
    "parental_education",
    "family_income",
    "extracurricular",
    "internet_access",
    "previous_grade"
]

# Define input features (X)
X = df[features]

# Define target variable (y)
y = df["risk_category"]

# Display the results
print("Input Features (X):")
print(X.head())

print("\nTarget Variable (y):")
print(y.head())

print("\nShape of X:", X.shape)
print("Shape of y:", y.shape)

print("\nTarget Categories:")
print(y.value_counts())