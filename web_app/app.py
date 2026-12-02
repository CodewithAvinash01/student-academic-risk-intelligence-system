
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Student Academic Risk System",
    page_icon="🎓",
    layout="wide"
)

# =====================================
# 2. LOAD TRAINED MODEL
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "student_risk_model.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# =====================================
# 3. DASHBOARD HEADER
# =====================================

st.title("🎓 Student Academic Risk Intelligence System")

st.markdown(
    "### Machine Learning Based Early-Warning Dashboard"
)

st.write(
    "Identify students who may require academic support "
    "through machine learning-based risk prediction."
)

st.divider()

# =====================================
# 4. SIDEBAR
# =====================================

with st.sidebar:
    st.title("🎓 Academic Risk System")
    st.caption("Minor Project | MCA")

    st.divider()

    st.markdown("### About the Project")

    st.write(
        "This system predicts student academic risk "
        "using academic and background information."
    )

    st.info(
        "The system uses a trained Random Forest model "
        "for risk classification."
    )


# =====================================
# 5. STUDENT INPUT SECTION
# =====================================

st.header("📝 Student Information")

st.write("Enter the student's details to perform risk assessment.")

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


st.divider()

# =====================================
# 6. PREDICTION
# =====================================

if st.button("🔍 Predict Student Risk", type="primary"):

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
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    # =================================
    # 7. RISK FACTOR ANALYSIS
    # =================================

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

    # =================================
    # 8. RECOMMENDATIONS
    # =================================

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

    # =================================
    # 9. DASHBOARD RESULTS
    # =================================

    st.divider()
    st.header("📊 Student Risk Assessment")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("Attendance", f"{attendance:.1f}%")
    metric2.metric("Study Hours", f"{study_hours:.1f} hrs/day")
    metric3.metric(
        "Assignment Completion",
        f"{assignments_completed_pct:.1f}%"
    )

    st.subheader("Predicted Risk Category")

    if prediction == "High-Risk":
        st.error("🔴 HIGH RISK")

    elif prediction == "At-Risk":
        st.warning("🟠 AT RISK")

    else:
        st.success("🟢 SAFE")

    # =================================
    # 10. RISK FACTORS
    # =================================

    st.subheader("⚠️ Identified Risk Factors")

    if risk_factors:
        for factor in risk_factors:
            st.write(f"• {factor}")
    else:
        st.success("No predefined risk factors identified.")

    # =================================
    # 11. RECOMMENDATIONS
    # =================================

    st.subheader("💡 Recommended Actions")

    for number, recommendation in enumerate(
        recommendations, start=1
    ):
        st.write(f"{number}. {recommendation}")

    # =================================
    # 12. DOWNLOAD REPORT
    # =================================

    report = f"""
STUDENT ACADEMIC RISK ASSESSMENT REPORT

Date: {datetime.now().strftime('%d-%m-%Y %H:%M')}

PREDICTED RISK CATEGORY: {prediction}

STUDENT DETAILS
Attendance: {attendance}%
Daily Study Hours: {study_hours}
Past Failures: {past_failures}
Assignments Completed: {assignments_completed_pct}%
Previous Grade: {previous_grade}
Parental Education: {parental_education}
Family Income: {family_income}
Extracurricular Activities: {extracurricular}
Internet Access: {internet_access}

IDENTIFIED RISK FACTORS
{chr(10).join(risk_factors) if risk_factors else "No predefined risk factors identified."}

RECOMMENDATIONS
{chr(10).join(recommendations)}

NOTE:
Risk category is predicted using a trained machine learning model.
Recommendations are generated using predefined rules.
The model was evaluated on a synthetic dataset.
"""

    st.divider()

    st.download_button(
        label="📥 Download Student Risk Report",
        data=report,
        file_name="Student_Risk_Report.txt",
        mime="text/plain"
    )

    st.caption(
        "Disclaimer: The model uses synthetic dataset results. "
        "Its predictions have not been validated on real institutional data."
    )

# =====================================
# 13. FOOTER
# =====================================

st.divider()

st.caption(
    "Student Academic Risk Intelligence System | MCA Minor Project"
)
