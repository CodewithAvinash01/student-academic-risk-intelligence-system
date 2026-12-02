import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/raw/student_data_100000.csv")

# Select numerical features
features = [
    "attendance",
    "study_hours",
    "previous_grade",
    "final_score"
]

# Create a histogram for each feature
for feature in features:
    plt.figure(figsize=(8, 5))

    df[feature].dropna().hist(bins=30)

    plt.title(f"Distribution of {feature}")
    plt.xlabel(feature)
    plt.ylabel("Number of Students")

    plt.tight_layout()
    plt.savefig(
        f"reports/{feature}_distribution.png"
    )
    plt.show()
    plt.close()

print("All graphs generated successfully.")