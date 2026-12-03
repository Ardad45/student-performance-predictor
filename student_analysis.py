import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import os
os.makedirs("images", exist_ok=True)

# ---------- 1. LOAD ----------
df = pd.read_csv("data/StudentsPerformance.csv")
print("First 5 rows:")
print(df.head())
print("\nShape:", df.shape)
print("\nMissing values:", df.isnull().sum().sum())

# ---------- 2. CLEAN ----------
# "math score" -> "math_score", "race/ethnicity" -> "race_ethnicity"
df.columns = df.columns.str.replace(" ", "_").str.replace("/", "_")
df = df.drop_duplicates()
df["average_score"] = df[["math_score", "reading_score", "writing_score"]].mean(axis=1)
print("\nColumns now:", list(df.columns))

# ---------- 3. EDA (graphs saved in images/) ----------
sns.histplot(df["math_score"], kde=True)
plt.title("Math Score Distribution")
plt.savefig("images/math_dist.png")
plt.close()

sns.boxplot(x="test_preparation_course", y="average_score", data=df)
plt.title("Test Preparation vs Average Score")
plt.savefig("images/test_prep.png")
plt.close()

df.groupby("parental_level_of_education")["average_score"].mean().sort_values().plot(kind="barh")
plt.title("Parental Education vs Average Score")
plt.tight_layout()
plt.savefig("images/parent_edu.png")
plt.close()

sns.heatmap(df[["math_score", "reading_score", "writing_score"]].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Between Scores")
plt.savefig("images/corr.png")
plt.close()

print("\nGraphs saved in the images folder.")