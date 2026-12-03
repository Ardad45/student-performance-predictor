import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Load and clean
df = pd.read_csv("data/StudentsPerformance.csv")
df.columns = df.columns.str.replace(" ", "_").str.replace("/", "_")
df = df.drop_duplicates()

# 2. Features (X) = inputs, target (y) = what we predict
X = df.drop("math_score", axis=1)
y = df["math_score"]

cat_cols = ["gender", "race_ethnicity", "parental_level_of_education",
            "lunch", "test_preparation_course"]

# 3. Convert text columns to numbers
preprocessor = ColumnTransformer(
    transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
    remainder="passthrough"
)

# 4. Split: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Model 1: Linear Regression
lr_pipe = Pipeline([("prep", preprocessor), ("model", LinearRegression())])
lr_pipe.fit(X_train, y_train)
lr_pred = lr_pipe.predict(X_test)
lr_r2 = r2_score(y_test, lr_pred)
print(f"Linear Regression -> R2: {lr_r2:.3f}, MAE: {mean_absolute_error(y_test, lr_pred):.2f}")

# 6. Model 2: Random Forest + GridSearchCV
rf_pipe = Pipeline([("prep", preprocessor),
                    ("model", RandomForestRegressor(random_state=42))])

param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [None, 5, 10],
    "model__min_samples_split": [2, 5],
}

grid = GridSearchCV(rf_pipe, param_grid, cv=5, scoring="r2", n_jobs=-1)
grid.fit(X_train, y_train)
rf_pred = grid.best_estimator_.predict(X_test)
rf_r2 = r2_score(y_test, rf_pred)

print("Best parameters:", grid.best_params_)
print(f"Tuned Random Forest -> R2: {rf_r2:.3f}, MAE: {mean_absolute_error(y_test, rf_pred):.2f}")

# 7. Save the better model
if lr_r2 >= rf_r2:
    best, name = lr_pipe, "Linear Regression"
else:
    best, name = grid.best_estimator_, "Tuned Random Forest"

joblib.dump(best, "model.pkl")
print("Saved best model:", name)