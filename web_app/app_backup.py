
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Student Academic Risk System",
    page_icon="🎓",
    layout="wide"
)

# -------------------------------
# LOAD TRAINED ML MODEL
# -------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "student_risk_model.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load the trained model: {e}")
    st.stop()


# -------------------------------
# MAIN HEADING
# -------------------------------

st.title("🎓 Student Academic Risk Intelligence System")

st.write(
    "An Early-Warning System to identify students "
    "who may need academic support using Machine Learning."
)

st.divider()

st.subheader("Student Risk Prediction")

st.info(
    "Enter the student's academic details below "
    "to predict their academic risk category."
)


# -------------------------------
# STUDENT INPUT FORM
# -------------------------------

st.subheader("Enter Student Details")

col1, col2 = st.columns(2)

with col1:

    attendance = st.number_input(
        "Attendance (%)",
        min_value=0.0,
        max_value=100.0,
        value=75.0
    )

    study_hours = st.number_input(
        "Daily Study Hours",
        min_value=0.0,
        max_value=24.0,
        value=5.0
    )

    past_failures = st.number_input(
        "Past Failures",
        min_value=0,
        max_value=20,
        value=0
    )

    assignments_completed_pct = st.number_input(
        "Assignments Completed (%)",
        min_value=0.0,
        max_value=100.0,
        value=80.0
    )

    previous_grade = st.number_input(
        "Previous Grade",
        min_value=0.0,
        max_value=100.0,
        value=70.0
    )

with col2:

    parental_education = st.selectbox(
        "Parental Education",
        ["Primary", "Secondary", "Higher"]
    )

    family_income = st.selectbox(
        "Family Income",
        ["Low", "Medium", "High"]
    )

    extracurricular = st.selectbox(
        "Extracurricular Activities",
        ["Yes", "No"]
    )

    internet_access = st.selectbox(
        "Internet Access",
        ["Yes", "No"]
    )


# -------------------------------
# PREDICTION BUTTON
# -------------------------------

if st.button("Predict Student Risk", type="primary"):

    student_data = {
        "attendance": attendance,
        "study_hours": study_hours,
        "past_failures": past_failures,
        "assignments_completed_pct": assignments_completed_pct,
        "parental_education": parental_education,
        "family_income": family_income,
        "extracurricular": extracurricular,
        "internet_access": internet_access,
        "previous_grade": previous_grade
    }

    student_df = pd.DataFrame([student_data])

    try:
        prediction = model.predict(student_df)[0]

        st.divider()
        st.subheader("Student Risk Assessment")

        st.write("Predicted Risk Category:")

        if prediction == "High-Risk":
            st.error(f"🔴 {prediction}")

        elif prediction == "At-Risk":
            st.warning(f"🟠 {prediction}")

        else:
            st.success(f"🟢 {prediction}")

    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()


    # -------------------------------
    # IDENTIFY RISK FACTORS
    # -------------------------------

    risk_factors = []

    if attendance < 75:
        risk_factors.append("Low attendance")

    if study_hours < 4:
        risk_factors.append("Low daily study hours")

    if assignments_completed_pct < 60:
        risk_factors.append("Low assignment completion")

    if past_failures >= 2:
        risk_factors.append("Multiple past failures")

    if previous_grade < 60:
        risk_factors.append("Low previous grade")


    st.subheader("Possible Risk Factors")

    if risk_factors:

        for factor in risk_factors:
            st.write(f"⚠️ {factor}")

    else:
        st.write("No risk factors identified by predefined rules.")


    # -------------------------------
    # GENERATE RECOMMENDATIONS
    # -------------------------------

    recommendations = []

    if attendance < 75:
        recommendations.append(
            "Improve attendance and monitor weekly attendance."
        )

    if study_hours < 4:
        recommendations.append(
            "Create a consistent daily study timetable."
        )

    if assignments_completed_pct < 60:
        recommendations.append(
            "Prioritize pending assignments and track completion."
        )

    if past_failures >= 2:
        recommendations.append(
            "Seek subject-wise support and review previously failed topics."
        )

    if previous_grade < 60:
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


    st.subheader("Recommended Actions")

    for number, recommendation in enumerate(
        recommendations, start=1
    ):
        st.write(f"{number}. {recommendation}")

    st.divider()

    st.caption(
        "Note: Risk predictions are based on the trained model. "
        "Recommendations are generated using predefined rules."
    )
