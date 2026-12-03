import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv("data/students_extended.csv")

cat_cols = ["gender", "division", "admission_quota", "parental_education", "test_prep"]
num_cols = ["study_hours", "attendance"]
subjects = ["math_score", "science_score", "english_score"]

X = df[cat_cols + num_cols]

def make_preprocessor():
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
        remainder="passthrough",
    )

models = {}
for target in subjects:
    X_train, X_test, y_train, y_test = train_test_split(
        X, df[target], test_size=0.2, random_state=42
    )
    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42),
    }
    best_r2, best_pipe, best_name = -1, None, ""
    for name, algo in candidates.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", algo)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        r2 = r2_score(y_test, pred)
        mae = mean_absolute_error(y_test, pred)
        print(f"{target:14s} {name:18s} R2={r2:.3f}  MAE={mae:.2f}")
        if r2 > best_r2:
            best_r2, best_pipe, best_name = r2, pipe, name
    models[target] = best_pipe
    print(f"  -> best for {target}: {best_name}\n")

joblib.dump(models, "models_extended.pkl")
print("Saved models_extended.pkl")
