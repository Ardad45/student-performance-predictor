import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Student Score Predictor", page_icon="🎓")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

st.title("🎓 Student Performance Predictor")
st.write("Enter the student's details to predict their math score and overall performance.")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["female", "male"])
    race = st.selectbox("Race/Ethnicity",
                        ["group A", "group B", "group C", "group D", "group E"])
    parent_edu = st.selectbox("Parental Level of Education", [
        "some high school", "high school", "some college",
        "associate's degree", "bachelor's degree", "master's degree"])

with col2:
    lunch = st.selectbox("Lunch Type", ["standard", "free/reduced"])
    test_prep = st.selectbox("Test Preparation Course", ["none", "completed"])

reading = st.slider("Reading Score", 0, 100, 70)
writing = st.slider("Writing Score", 0, 100, 70)

if st.button("Predict"):
    input_df = pd.DataFrame([{
        "gender": gender,
        "race_ethnicity": race,
        "parental_level_of_education": parent_edu,
        "lunch": lunch,
        "test_preparation_course": test_prep,
        "reading_score": reading,
        "writing_score": writing,
    }])

    math = model.predict(input_df)[0]
    math = max(0, min(100, math))          # keep between 0 and 100
    average = (math + reading + writing) / 3

    if average >= 80:
        grade = "Excellent 🌟"
    elif average >= 65:
        grade = "Good 👍"
    elif average >= 50:
        grade = "Average 🙂"
    else:
        grade = "Needs Improvement 📚"

    st.subheader("Results")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Math (predicted)", f"{math:.1f}")
    c2.metric("Reading (input)", reading)
    c3.metric("Writing (input)", writing)
    c4.metric("Average", f"{average:.1f}")

    st.success(f"Performance: {grade}")
    st.progress(int(average))