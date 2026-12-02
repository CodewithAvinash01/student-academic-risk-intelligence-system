import pandas as pd

# Load the dataset
df = pd.read_csv("data/raw/student_data_100000.csv")

# Check dataset size
print("Dataset Shape:", df.shape)

# Check data types
print("\nColumn Data Types:")
print(df.dtypes)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate Rows:", df.duplicated().sum())

# Check risk category distribution
print("\nRisk Category Counts:")
print(df["risk_category"].value_counts())

# Check risk category percentages
print("\nRisk Category Percentages:")
print(
    (df["risk_category"].value_counts(normalize=True) * 100)
    .round(2)
)

# Check numerical statistics
print("\nNumerical Feature Statistics:")
print(df.describe().round(2))