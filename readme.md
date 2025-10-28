
# Predicting Mortality of Heart Failure Patients

### End-to-End Machine Learning & Deep Learning Project using Python, SVM & ANN

---

## Overview

This project focuses on predicting the **mortality (death event)** of heart failure patients using machine learning and deep learning models.
It leverages **clinical health records** and applies **data preprocessing, visualization, feature scaling, classification modeling**, and **performance evaluation** to assist in medical prognosis.

---

## Objective

To develop an intelligent model that predicts whether a patient with heart failure is likely to survive, based on medical attributes such as age, ejection fraction, serum creatinine, and more.
Such models can support **doctors and healthcare systems** in early diagnosis and critical decision-making.

---

## Dataset Details

**Dataset Name:** `heart_failure_clinical_records_dataset.csv`
**Source:** [Kaggle - Heart Failure Clinical Records Dataset](https://www.kaggle.com/datasets/andrewmvd/heart-failure-clinical-data)

**Attributes (12 features + target):**

* Age
* Anaemia
* Creatinine Phosphokinase
* Diabetes
* Ejection Fraction
* High Blood Pressure
* Platelets
* Serum Creatinine
* Serum Sodium
* Sex
* Smoking
* Time
* **DEATH_EVENT (Target: 1 = Death, 0 = Survived)**

---

## Tech Stack

**Languages & Tools:**

* Python 3.13+
* Jupyter / VS Code
* TensorFlow / Keras
* Scikit-learn
* Pandas, NumPy, Matplotlib, Seaborn
* Joblib

---

## Project Workflow

1. **Data Loading & Exploration** — Importing and analyzing dataset structure.
2. **Exploratory Data Analysis (EDA)** — Visualizing correlations and death event distribution.
3. **Preprocessing** — Handling scaling and feature normalization.
4. **Model Training:**

   * **Support Vector Machine (SVM)** – as a baseline ML model.
   * **Artificial Neural Network (ANN)** – for deep learning-based prediction.
5. **Evaluation:** Accuracy, precision, recall, F1-score, and confusion matrix.
6. **Comparison & Visualization** — Comparing SVM vs. ANN performance.
7. **Model Saving:** Exporting trained models (`.pkl` and `.h5`).

---

##  Results & Insights

| Model                     | Accuracy | Type             |
| ------------------------- | -------- | ---------------- |
| Support Vector Machine    | ~80%     | Machine Learning |
| Artificial Neural Network | ~84%     | Deep Learning    |

 ANN outperformed SVM due to its capability to learn complex nonlinear relationships in clinical data.
 The most influential features were *ejection fraction*, *serum creatinine*, and *age* — aligning with real medical findings.

---

## Key Visualizations

* Death Event Distribution (Survived vs. Died)
* Correlation Heatmap of medical features
* Model Accuracy & Loss Curves over Epochs

---

## How to Run

1. Clone this repository:

   ```bash
   git clone https://github.com/yourusername/heart-failure-prediction.git
   cd heart-failure-prediction
   ```
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```
3. Run the main script:

   ```bash
   python heart_failure_prediction_major_project.py
   ```
4. (Optional) Open in Jupyter Notebook for EDA and visualization.

---

## Saved Models

| File                          | Description                     |
| ----------------------------- | ------------------------------- |
| `heart_failure_svm_model.pkl` | Trained SVM classifier          |
| `heart_failure_ann_model.h5`  | Trained ANN deep learning model |

---

## Future Improvements

* Implement **hyperparameter tuning** using GridSearchCV or RandomizedSearchCV.
* Explore **ensemble methods** like Random Forest and XGBoost.
* Deploy model as a **web app** using Streamlit or Flask.
* Integrate **Explainable AI (SHAP)** to interpret model predictions.

---

## 🧍‍♂️ Author

**[Maila Yuvraj]**
💼 *B.Tech Electrical & Electronics Engineering*
📧 [[yuvinayan1109@gmail.com](mailto:yuvinayan1109@gmail.com)]
🌐 [GitHub Profile](https://github.com/Yuvi3111)

---

## Tags

`machine-learning` `deep-learning` `healthcare` `data-science` `nlp` `classification` `heart-failure` `tensorflow` `scikit-learn`

---
 License

This project is licensed under the **MIT License** — free for educational and research use.

---

Would you like me to now generate a **short (300-character)** description and **GitHub topic tags** (for the repo “About” section) that match this README perfectly?
That helps your project appear in searches and look even more professional on your GitHub profile.
