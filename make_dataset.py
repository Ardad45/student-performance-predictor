"""
Creates a SIMULATED student dataset (data/students_extended.csv).
It is NOT real data. Use it to build and test the project.
When you collect a real survey (Google Form), save it with the SAME column
names and skip this file.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 1000

# ---- Effects you can edit (marks added/removed). 0 = no effect assumed. ----
DIVISION_EFFECT = {"A": 0, "B": 0, "C": 0, "D": 0}
QUOTA_EFFECT = {"Merit": 0, "Management/Donation": 0}
EDU_EFFECT = {"high school": 0, "some college": 2, "bachelor's degree": 4, "master's degree": 6}

df = pd.DataFrame({
    "gender": rng.choice(["female", "male"], N),
    "division": rng.choice(["A", "B", "C", "D"], N),
    "admission_quota": rng.choice(["Merit", "Management/Donation"], N, p=[0.75, 0.25]),
    "parental_education": rng.choice(list(EDU_EFFECT), N),
    "study_hours": np.round(rng.uniform(0.5, 6, N), 1),      # hours per day
    "attendance": np.round(rng.uniform(50, 100, N), 0),      # percent
    "test_prep": rng.choice(["none", "completed"], N),
})

ability = rng.normal(0, 7, N)   # student's overall ability (hidden factor)
base = (
    35
    + 4.5 * df["study_hours"]
    + 0.25 * (df["attendance"] - 50)
    + df["parental_education"].map(EDU_EFFECT)
    + np.where(df["test_prep"] == "completed", 4, 0)
    + df["division"].map(DIVISION_EFFECT)
    + df["admission_quota"].map(QUOTA_EFFECT)
    + ability
)

for subject, shift in [("math", 0), ("science", 1), ("english", 3)]:
    df[f"{subject}_score"] = np.clip(np.round(base + shift + rng.normal(0, 5, N)), 0, 100)

df.to_csv("data/students_extended.csv", index=False)
print("Saved data/students_extended.csv", df.shape)
print(df.head())
