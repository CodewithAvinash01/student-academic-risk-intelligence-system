import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Load the cleaned dataset
df = pd.read_csv(
    "data/processed/student_data_cleaned.csv"
)

# Select input features and target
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

X = df[features]
y = df["risk_category"]

# Identify numerical and categorical columns
numerical_features = [
    "attendance",
    "study_hours",
    "past_failures",
    "assignments_completed_pct",
    "previous_grade"
]

categorical_features = [
    "parental_education",
    "family_income",
    "extracurricular",
    "internet_access"
]

# Prepare numerical preprocessing
numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

# Prepare categorical preprocessing
categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)

# Combine preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)

# Display information
print("Numerical features:", numerical_features)
print("Categorical features:", categorical_features)
print("\nInput data shape:", X.shape)
print("Target data shape:", y.shape)

print("\nPreprocessing pipeline created successfully!")