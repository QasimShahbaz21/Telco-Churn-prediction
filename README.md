# Telco Customer Churn Predictor

An end-to-end Machine Learning classification project that predicts whether a telecom customer is likely to churn, deployed with **Streamlit**.

## Project Contents
- `app.py` — Interactive Streamlit web app for real-time churn prediction & retention recommendations
- `lab13.ipynb` — Exploratory Data Analysis, data cleaning, feature engineering, model comparison, and hyperparameter tuning
- `Telco-Customer-Churn.csv` — Dataset (7,043 customer records)
- `churn_model.joblib` — Saved best `Pipeline` (`ColumnTransformer` + tuned classifier)
- `requirements.txt` — Python dependencies for deployment

## Key Workflow & Techniques
1. **Data Cleaning:** Detected and converted 11 hidden blank strings in `TotalCharges` to numeric.
2. **Feature Engineering:** Added `NumServices`, `AvgMonthly`, `ChargeIncrease`, and `Fiber_Monthly`.
3. **Leak-Free Preprocessing:** `train_test_split(..., stratify=y)` before fitting `StandardScaler`, `OrdinalEncoder`, and `OneHotEncoder` inside a `ColumnTransformer`.
4. **Class Imbalance Handling:** Used `class_weight='balanced'` and evaluated with **F1-Score**, **Recall**, and **ROC-AUC** alongside Accuracy.
5. **Hyperparameter Tuning:** Tuned tree models with `GridSearchCV` (`scoring='f1'`).

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
