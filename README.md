
# Student Academic Risk Intelligence and Early-Warning System Using Machine Learning

## Project Overview

The Student Academic Risk Intelligence and Early-Warning System is a Machine Learning-based project designed to analyze students' academic information and identify their academic risk levels.

The system uses student-related factors such as attendance, study hours, previous academic performance, assignments, and other relevant attributes to predict academic risk categories.

The main goal is to help identify students who may require additional academic support.

## Objectives

- Analyze student academic performance.
- Identify factors associated with academic risk.
- Predict students' academic risk categories using Machine Learning.
- Provide an interactive interface for student risk prediction.
- Support early identification of students who may need academic assistance.

## Key Features

- Student academic data analysis.
- Attendance and study-hours assessment.
- Previous academic performance evaluation.
- Machine Learning-based risk prediction.
- Risk classification into SAFE, MEDIUM RISK, and HIGH RISK.
- Interactive web application using Streamlit.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest Classifier
- Streamlit
- Joblib
- Matplotlib
- Seaborn

## Project Structure

```text
student-academic-risk-intelligence-system/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── reports/
│
├── src/
│
├── web_app/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Machine Learning Approach

The project uses a Random Forest Classifier to predict student academic risk categories based on the available academic and related attributes.

The trained model is saved using Joblib and integrated into the Streamlit web application.

## Dataset Information

The project uses a synthetic student academic dataset for model development and testing.

The dataset contains academic and related attributes such as attendance, study hours, past failures, assignment completion percentage, previous grades, and other relevant features.

## Future Scope

- Expand the dataset with more diverse academic records.
- Explore and compare additional Machine Learning algorithms.
- Improve model evaluation and performance.
- Add advanced data visualization.
- Develop more detailed academic performance insights.

## Author

**Avinash Kumar Yadav**

Master of Computer Applications (MCA)

Interested in Data Analytics, Python, and Machine Learning.
