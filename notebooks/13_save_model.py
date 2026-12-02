import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# Load cleaned dataset
df = pd.read_csv(
    "data/processed/student_data_cleaned.csv"
)

# Define input features and target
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

# Identify feature types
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

# Numerical preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# Create model pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train the model on training data
print("Training Random Forest model...")
model.fit(X_train, y_train)

# Save the complete pipeline
joblib.dump(
    model,
    "models/student_risk_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/student_risk_model.pkl")
