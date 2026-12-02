import pandas as pd

# Load the original student dataset
file_path = "data/raw/student_data_100000.csv"

df = pd.read_csv(file_path)

# Display basic information
print("Dataset loaded successfully!")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())