import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")

@st.cache_resource
def load_models():
    # Try the saved models first. If the file is missing or was saved with a
    # different scikit-learn version (common on the cloud), train again.
    try:
        return joblib.load("models_extended.pkl")
    except Exception:
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder
        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LinearRegression

        data = pd.read_csv("data/students_extended.csv")
        cat_cols = ["gender", "division", "admission_quota", "parental_education", "test_prep"]
        num_cols = ["study_hours", "attendance"]
        trained = {}
        for target in ["math_score", "science_score", "english_score"]:
            pipe = Pipeline([
                ("prep", ColumnTransformer(
                    [("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
                    remainder="passthrough")),
                ("model", LinearRegression()),
            ])
            pipe.fit(data[cat_cols + num_cols], data[target])
            trained[target] = pipe
        return trained

models = load_models()

st.title("🎓 Student Performance Predictor")
st.write("Enter the student's details to predict marks in each subject.")

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["female", "male"])
    division = st.selectbox("Division", ["A", "B", "C", "D"])
    quota = st.selectbox("Admission Quota", ["Merit", "Management/Donation"])
    parent_edu = st.selectbox("Parental Education", [
        "high school", "some college", "bachelor's degree", "master's degree"])
with col2:
    test_prep = st.selectbox("Test Preparation Course", ["none", "completed"])
    study_hours = st.slider("Study Hours per Day", 0.0, 8.0, 3.0, 0.5)
    attendance = st.slider("Attendance (%)", 40, 100, 80)

if st.button("Predict"):
    row = pd.DataFrame([{
        "gender": gender,
        "division": division,
        "admission_quota": quota,
        "parental_education": parent_edu,
        "test_prep": test_prep,
        "study_hours": study_hours,
        "attendance": attendance,
    }])

    scores = {}
    for target, model in models.items():
        value = model.predict(row)[0]
        scores[target.replace("_score", "").title()] = max(0, min(100, value))

    average = sum(scores.values()) / len(scores)

    if average >= 80:
        grade = "Excellent 🌟"
    elif average >= 65:
        grade = "Good 👍"
    elif average >= 50:
        grade = "Average 🙂"
    else:
        grade = "Needs Improvement 📚"

    st.subheader("Predicted Scores")
    cols = st.columns(len(scores) + 1)
    for c, (subject, val) in zip(cols, scores.items()):
        c.metric(subject, f"{val:.1f}")
    cols[-1].metric("Average", f"{average:.1f}")

    st.bar_chart(pd.Series(scores))
    st.success(f"Performance: {grade}")
    st.caption("Predictions are estimates from a trained model, not guarantees.")
