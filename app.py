from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="Telco Customer Churn Predictor",
    page_icon="📡",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "churn_model.joblib"

SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the exact row-level features used during model training."""
    out = df.copy()
    out["NumServices"] = (out[SERVICE_COLS] == "Yes").sum(axis=1)
    out["AvgMonthly"] = out["TotalCharges"] / (out["tenure"] + 1)
    out["ChargeIncrease"] = out["MonthlyCharges"] - out["AvgMonthly"]
    out["Fiber_Monthly"] = (
        (out["InternetService"] == "Fiber optic")
        & (out["Contract"] == "Month-to-month")
    ).astype(int)
    return out


@st.cache_data
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    return df


@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        # Fallback: retrain cleanly if cloud environment has a different sklearn version
        df = load_dataset().drop(columns=["customerID"])
        df = add_engineered_features(df)
        X = df.drop(columns=["Churn"])
        y = df["Churn"].map({"No": 0, "Yes": 1})

        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        numeric_cols = [
            "tenure",
            "MonthlyCharges",
            "TotalCharges",
            "NumServices",
            "AvgMonthly",
            "ChargeIncrease",
        ]
        ordinal_cols = ["Contract"]
        nominal_cols = [
            "gender",
            "Partner",
            "Dependents",
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "PaperlessBilling",
            "PaymentMethod",
        ]

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), numeric_cols),
                (
                    "ord",
                    OrdinalEncoder(
                        categories=[["Month-to-month", "One year", "Two year"]]
                    ),
                    ordinal_cols,
                ),
                (
                    "nom",
                    OneHotEncoder(drop="first", handle_unknown="ignore"),
                    nominal_cols,
                ),
            ],
            remainder="passthrough",
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=5,
                        min_samples_split=2,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )
        pipeline.fit(X_train, y_train)
        return pipeline


def get_retention_tips(row: dict, churn_prob: float) -> list[str]:
    tips = []
    if row["Contract"] == "Month-to-month":
        tips.append("Offer a 1-year or 2-year contract upgrade with a loyalty discount.")
    if row["InternetService"] == "Fiber optic" and row["TechSupport"] == "No":
        tips.append("Bundle complimentary Tech Support or Online Security for 3 months.")
    if row["PaymentMethod"] == "Electronic check":
        tips.append("Incentivize switching to automatic bank transfer or credit card billing.")
    if row["tenure"] <= 12:
        tips.append("Schedule a 90-day onboarding check-in — early-tenure customers have the highest churn risk.")
    if row["ChargeIncrease"] > 5:
        tips.append("Monthly bill is above historical average — offer a rate-lock or plan review.")
    if not tips:
        if churn_prob >= 0.5:
            tips.append("Reach out with a personalized loyalty perk or proactive account check-in.")
        else:
            tips.append("Customer profile looks stable. Maintain standard engagement.")
    return tips


# --- Header ---
st.title("📡 Telco Customer Churn Predictor")
st.caption(
    "Predict customer churn risk in real time using a tuned scikit-learn pipeline "
    "with engineered behavioral features."
)

model = load_model()
df_raw = load_dataset()

tab_predict, tab_insights = st.tabs(["🔮 Predict Churn", "📊 Dataset & Model Insights"])

with tab_predict:
    with st.form("churn_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("👤 Customer Profile")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)

        with col2:
            st.subheader("💳 Contract & Billing")
            contract = st.selectbox(
                "Contract Type", ["Month-to-month", "One year", "Two year"]
            )
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly_charges = st.number_input(
                "Monthly Charges ($)", min_value=18.0, max_value=120.0, value=70.0, step=0.5
            )
            default_total = round(float(monthly_charges * max(tenure, 1)), 2)
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=10000.0,
                value=default_total,
                step=10.0,
            )

        with col3:
            st.subheader("🌐 Services")
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
                if phone_service == "Yes"
                else ["No phone service"],
            )
            internet_service = st.selectbox(
                "Internet Service", ["Fiber optic", "DSL", "No"]
            )

            inet_opts = ["No", "Yes"] if internet_service != "No" else ["No internet service"]
            online_security = st.selectbox("Online Security", inet_opts)
            online_backup = st.selectbox("Online Backup", inet_opts)
            device_protection = st.selectbox("Device Protection", inet_opts)
            tech_support = st.selectbox("Tech Support", inet_opts)
            streaming_tv = st.selectbox("Streaming TV", inet_opts)
            streaming_movies = st.selectbox("Streaming Movies", inet_opts)

        submitted = st.form_submit_button("Predict Churn Risk", type="primary", use_container_width=True)

    if submitted:
        raw_input = {
            "gender": gender,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        input_df = add_engineered_features(pd.DataFrame([raw_input]))
        pred = int(model.predict(input_df)[0])
        prob = float(model.predict_proba(input_df)[0][1])

        st.divider()
        res_left, res_right = st.columns([1, 1.4])

        with res_left:
            st.subheader("Prediction Result")
            if prob >= 0.65:
                st.error(f"⚠️ **High Churn Risk** — {prob:.1%} probability")
            elif prob >= 0.40:
                st.warning(f"🟠 **Moderate Churn Risk** — {prob:.1%} probability")
            else:
                st.success(f"✅ **Low Churn Risk (Likely to Stay)** — {prob:.1%} probability")

            st.progress(min(max(prob, 0.0), 1.0))

            m1, m2 = st.columns(2)
            m1.metric("Predicted Class", "Churn (Yes)" if pred == 1 else "Stay (No)")
            m2.metric("Churn Probability", f"{prob:.1%}")

        with res_right:
            st.subheader("Recommended Retention Actions")
            row_dict = input_df.iloc[0].to_dict()
            for tip in get_retention_tips(row_dict, prob):
                st.markdown(f"- {tip}")

            with st.expander("View Engineered Features Sent to Model"):
                st.dataframe(
                    input_df[
                        ["NumServices", "AvgMonthly", "ChargeIncrease", "Fiber_Monthly"]
                    ].round(2),
                    use_container_width=True,
                )

with tab_insights:
    st.subheader("Dataset Overview (Telco Customer Churn)")
    k1, k2, k3, k4 = st.columns(4)
    churn_rate = (df_raw["Churn"] == "Yes").mean()
    k1.metric("Total Customers", f"{len(df_raw):,}")
    k2.metric("Overall Churn Rate", f"{churn_rate:.1%}")
    k3.metric("Avg Tenure", f"{df_raw['tenure'].mean():.1f} mos")
    k4.metric("Avg Monthly Bill", f"${df_raw['MonthlyCharges'].mean():.2f}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Churn Rate by Contract Type**")
        contract_churn = (
            df_raw.assign(ChurnFlag=(df_raw["Churn"] == "Yes").astype(int))
            .groupby("Contract")["ChurnFlag"]
            .mean()
            .sort_values(ascending=False)
        )
        st.bar_chart(contract_churn)

    with c2:
        st.markdown("**Churn Rate by Internet Service**")
        inet_churn = (
            df_raw.assign(ChurnFlag=(df_raw["Churn"] == "Yes").astype(int))
            .groupby("InternetService")["ChurnFlag"]
            .mean()
            .sort_values(ascending=False)
        )
        st.bar_chart(inet_churn)

    st.info(
        f"**Active Model:** `{type(model.named_steps['classifier']).__name__}` "
        "inside a `ColumnTransformer` + `Pipeline` with `class_weight='balanced'` "
        "and 4 engineered features (`NumServices`, `AvgMonthly`, `ChargeIncrease`, `Fiber_Monthly`)."
    )
