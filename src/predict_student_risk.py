import pandas as pd
import joblib

# Load the trained model
model = joblib.load("models/student_risk_model.pkl")

# Example student data
student_data = {
    "attendance": 45,
    "study_hours": 2,
    "past_failures": 3,
    "assignments_completed_pct": 40,
    "parental_education": "Secondary",
    "family_income": "Low",
    "extracurricular": "No",
    "internet_access": "Yes",
    "previous_grade": 50
}

# Convert data into DataFrame
student_df = pd.DataFrame([student_data])

# Predict risk category
prediction = model.predict(student_df)[0]

# Display prediction
print("\n===================================")
print(" STUDENT ACADEMIC RISK REPORT")
print("===================================")

print("\nPredicted Risk Category:", prediction)

# Identify possible risk factors
risk_factors = []

if student_data["attendance"] < 75:
    risk_factors.append("Low attendance")

if student_data["study_hours"] < 4:
    risk_factors.append("Low daily study hours")

if student_data["assignments_completed_pct"] < 60:
    risk_factors.append("Low assignment completion")

if student_data["past_failures"] >= 2:
    risk_factors.append("Multiple past failures")

if student_data["previous_grade"] < 60:
    risk_factors.append("Low previous grade")

# Display risk factors
print("\nPossible Risk Factors:")

if risk_factors:
    for factor in risk_factors:
        print("-", factor)
else:
    print("No risk factors identified by the predefined rules.")

# Generate recommendations
recommendations = []

if student_data["attendance"] < 75:
    recommendations.append(
        "Improve attendance and monitor weekly attendance."
    )

if student_data["study_hours"] < 4:
    recommendations.append(
        "Create a consistent daily study timetable."
    )

if student_data["assignments_completed_pct"] < 60:
    recommendations.append(
        "Prioritize pending assignments and track completion."
    )

if student_data["past_failures"] >= 2:
    recommendations.append(
        "Seek subject-wise support and review previously failed topics."
    )

if student_data["previous_grade"] < 60:
    recommendations.append(
        "Set small learning goals and take regular practice tests."
    )

if prediction == "High-Risk":
    recommendations.append(
        "Arrange a supportive academic review with a teacher or mentor."
    )
elif prediction == "At-Risk":
    recommendations.append(
        "Monitor academic progress regularly and provide timely support."
    )
else:
    recommendations.append(
        "Maintain current study habits and monitor progress."
    )

# Display recommendations
print("\nPersonalized Recommendations:")

for number, recommendation in enumerate(recommendations, start=1):
    print(f"{number}. {recommendation}")

print("\n===================================")