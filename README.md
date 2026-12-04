# 🎓 Student Performance Analysis & Prediction

A data science mini project that analyzes what affects students' exam marks and predicts subject scores using machine learning. It includes a web app built with Streamlit.

**🌐 Live App:** ( https://ardad45-student-performance-predictor-app-extended-jqrlri.streamlit.app/ )

---

## 📌 Problem Statement
Student marks depend on many factors such as study habits, attendance and family background. This project studies these factors and builds models to predict student scores.

## 📂 Datasets

**1. Real dataset:** Kaggle "Students Performance in Exams" (1000 students, 8 columns). Used for analysis and Model 1.

**2. Simulated dataset:** `data/students_extended.csv`, created by `make_dataset.py`. It adds division, admission quota, study hours and attendance, and covers Math, Science and English. It is used for Model 2 and the web app.

> ⚠️ The second dataset is simulated, not collected from real students. Division and admission quota have no assumed effect in it, so results for them are not real findings. With real survey data in the same format, the same code would learn real effects.

## 🛠️ Tools Used
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Streamlit, GitHub

## 🔍 Steps Followed
1. Data loading and cleaning
2. Exploratory Data Analysis (EDA) with graphs
3. One-Hot Encoding inside a scikit-learn Pipeline
4. Comparing Linear Regression and Random Forest
5. Hyperparameter tuning with GridSearchCV
6. Saving the model and building a Streamlit web app

## 📊 Graphs

![Math Distribution](images/math_dist.png)
![Test Prep](images/test_prep.png)
![Parental Education](images/parent_edu.png)
![Correlation](images/corr.png)

## 🤖 Model Results (Kaggle data)

| Model | R² | MAE |
|-------|-----|-----|
| Linear Regression | 0.880 | 4.21 |
| Random Forest (tuned) | 0.856 | 4.58 |

Linear Regression performed best, so it was chosen. R² shows how much of the variation in marks the model explains (closer to 1 is better). MAE is the average error in marks.

## 💻 How to Run

```bash
pip install -r requirements.txt
python make_dataset.py
python train_extended.py
streamlit run app_extended.py
```

## ⚠️ Limitations
- The extended dataset is simulated, so its results are not real-world conclusions.
- Predictions are estimates and should not be used to judge real students.

## 🚀 Future Improvements
- Replace the simulated data with a real survey
- Add more factors such as sleep and tuition
- Try other models

## 👤 Author
PRANAV ARDAD | Dr. D. Y. Patil Institute of Management and Entrepreneur Development
