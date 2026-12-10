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

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "churn_model.joblib"

st.set_page_config(
    page_title="ChurnScope | Customer Risk Intelligence",
    page_icon=str(BASE_DIR / "assets" / "signal.svg"),
    layout="wide",
    initial_sidebar_state="collapsed",
)


ICONS = {
    "signal": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 16a9.9 9.9 0 0 1 14 0M8.5 12.5a4.95 4.95 0 0 1 7 0M11 9a1.4 1.4 0 0 1 2 0"/><circle cx="12" cy="18" r="1.25" fill="currentColor" stroke="none"/></svg>',
    "user": '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="8" r="4"/><path d="M4.5 21a7.5 7.5 0 0 1 15 0"/></svg>',
    "card": '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 10h18M7 15h3"/></svg>',
    "services": '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="4" width="7" height="7" rx="1.5"/><rect x="14" y="4" width="7" height="7" rx="1.5"/><rect x="3" y="15" width="7" height="6" rx="1.5"/><rect x="14" y="15" width="7" height="6" rx="1.5"/></svg>',
    "chart": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg>',
    "shield": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 20 6v5c0 5-3.4 8.5-8 10-4.6-1.5-8-5-8-10V6l8-3Z"/><path d="m9 12 2 2 4-4"/></svg>',
    "spark": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m12 3 1.1 4.1L17 9l-3.9 1.9L12 15l-1.1-4.1L7 9l3.9-1.9L12 3ZM5 15l.7 2.3L8 18l-2.3.7L5 21l-.7-2.3L2 18l2.3-.7L5 15ZM19 13l.7 2.3 2.3.7-2.3.7L19 19l-.7-2.3L16 16l2.3-.7L19 13Z"/></svg>',
}


def icon(name: str) -> str:
    return ICONS[name]


def section_heading(icon_name: str, eyebrow: str, title: str) -> None:
    st.markdown(
        f"""
        <div class="section-heading">
            <span class="section-icon">{icon(icon_name)}</span>
            <div><span>{eyebrow}</span><h3>{title}</h3></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

    :root {
        --ink: #18202f;
        --muted: #667085;
        --line: #e6e9ef;
        --surface: #ffffff;
        --soft: #f7f8fb;
        --brand: #4f46e5;
        --brand-dark: #3730a3;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
        background:
            radial-gradient(circle at 6% 0%, rgba(79,70,229,.08), transparent 28rem),
            #f7f8fb;
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stDecoration"] { display: none; }
    [data-testid="stToolbar"] { right: 1.25rem; }
    .block-container { max-width: 1320px; padding: 2.1rem 2rem 4rem; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; color: var(--ink); }

    .hero {
        position: relative; overflow: hidden; display: flex; align-items: center;
        justify-content: space-between; gap: 2rem; padding: 2.25rem 2.5rem;
        border-radius: 24px; color: white;
        background: linear-gradient(125deg, #171a3b 0%, #29265e 55%, #4338ca 100%);
        box-shadow: 0 22px 55px rgba(35, 33, 91, .18); margin-bottom: 1.5rem;
    }
    .hero::after { content: ''; position: absolute; width: 320px; height: 320px;
        right: -80px; top: -150px; border-radius: 50%;
        border: 70px solid rgba(255,255,255,.055); }
    .hero-copy { position: relative; z-index: 1; max-width: 760px; }
    .brand { display: inline-flex; align-items: center; gap: .65rem; font-size: .76rem;
        font-weight: 700; letter-spacing: .13em; text-transform: uppercase; color: #c7d2fe; }
    .brand svg { width: 19px; height: 19px; stroke: currentColor; fill: none; stroke-width: 1.8; }
    .hero h1 { margin: .85rem 0 .6rem; color: white; font-size: clamp(2rem, 4vw, 3.45rem);
        line-height: 1.06; letter-spacing: -.045em; }
    .hero p { margin: 0; color: #d4d8ea; font-size: 1.02rem; line-height: 1.7; max-width: 650px; }
    .hero-badge { position: relative; z-index: 1; flex: 0 0 auto; width: 132px; height: 132px;
        border: 1px solid rgba(255,255,255,.16); background: rgba(255,255,255,.08);
        border-radius: 28px; display: grid; place-items: center; backdrop-filter: blur(8px); }
    .hero-badge svg { width: 56px; height: 56px; stroke: #c7d2fe; fill: none; stroke-width: 1.35; }

    .stTabs [data-baseweb="tab-list"] { gap: .4rem; background: white; border: 1px solid var(--line);
        padding: .38rem; border-radius: 14px; width: fit-content; box-shadow: 0 4px 16px rgba(16,24,40,.04); }
    .stTabs [data-baseweb="tab"] { height: 42px; padding: 0 1.15rem; border-radius: 10px;
        color: var(--muted); font-weight: 600; }
    .stTabs [aria-selected="true"] { background: #eeedff !important; color: var(--brand) !important; }
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
    .stTabs [data-baseweb="tab-panel"] { padding-top: 1.5rem; }

    [data-testid="stForm"] { background: var(--surface); border: 1px solid var(--line);
        border-radius: 20px; padding: 1.5rem 1.6rem 1.7rem; box-shadow: 0 10px 34px rgba(16,24,40,.055); }
    .section-heading { display: flex; align-items: center; gap: .8rem; margin: .1rem 0 1.1rem; }
    .section-heading .section-icon { display: grid; place-items: center; width: 38px; height: 38px;
        color: var(--brand); background: #eeedff; border-radius: 11px; }
    .section-heading svg { width: 19px; height: 19px; fill: none; stroke: currentColor; stroke-width: 1.7; }
    .section-heading span:not(.section-icon) { display: block; color: #8a93a3; font-size: .65rem;
        font-weight: 700; letter-spacing: .11em; text-transform: uppercase; }
    .section-heading h3 { font-size: 1rem; margin: .05rem 0 0; letter-spacing: -.02em; }

    [data-testid="stWidgetLabel"] p { font-size: .82rem; color: #4b5565; font-weight: 600; }
    [data-baseweb="select"] > div, [data-testid="stNumberInputContainer"],
    [data-testid="stTextInputRootElement"] { border-color: #dfe3ea !important; border-radius: 10px !important; background: #fbfcfd; }
    [data-baseweb="select"] > div:focus-within, [data-testid="stNumberInputContainer"]:focus-within {
        border-color: var(--brand) !important; box-shadow: 0 0 0 3px rgba(79,70,229,.1) !important; }
    .stButton > button, [data-testid="stFormSubmitButton"] > button { border-radius: 11px; min-height: 46px;
        font-weight: 700; border: 0; transition: transform .16s ease, box-shadow .16s ease; }
    [data-testid="stFormSubmitButton"] > button { background: linear-gradient(135deg, #4f46e5, #4338ca);
        box-shadow: 0 8px 18px rgba(79,70,229,.2); }
    [data-testid="stFormSubmitButton"] > button:hover { transform: translateY(-1px); box-shadow: 0 11px 24px rgba(79,70,229,.28); }

    [data-testid="stMetric"] { background: white; border: 1px solid var(--line); border-radius: 16px;
        padding: 1.15rem 1.25rem; box-shadow: 0 6px 20px rgba(16,24,40,.04); }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { font-family: 'Manrope', sans-serif; color: var(--ink); letter-spacing: -.035em; }
    .result-card { border-radius: 18px; padding: 1.35rem 1.4rem; margin: .65rem 0 1rem;
        border: 1px solid; background: white; }
    .result-card .status { display: flex; align-items: center; gap: .65rem; font-weight: 800;
        font-family: 'Manrope', sans-serif; font-size: 1.08rem; }
    .result-card .status svg { width: 21px; height: 21px; fill: none; stroke: currentColor; stroke-width: 1.8; }
    .result-card p { margin: .45rem 0 0 1.75rem; color: #525c6d; }
    .risk-high { background: #fff4f3; border-color: #ffd4cf; color: #b42318; }
    .risk-medium { background: #fff8eb; border-color: #fee4b1; color: #b54708; }
    .risk-low { background: #effbf5; border-color: #c5ead6; color: #067647; }
    .recommendations { background: white; border: 1px solid var(--line); border-radius: 18px;
        padding: 1.2rem 1.4rem .8rem; }
    .recommendations li { margin-bottom: .65rem; color: #4b5565; line-height: 1.55; }
    [data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 12px; background: white; }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
    [data-testid="stChart"] { background: white; border: 1px solid var(--line); border-radius: 18px;
        padding: .7rem; box-shadow: 0 6px 20px rgba(16,24,40,.04); }
    [data-testid="stAlert"] { border-radius: 14px; border: 1px solid #dcd9ff; background: #f5f4ff; }
    hr { border-color: var(--line) !important; }

    @media (max-width: 700px) {
        .block-container { padding: 1.1rem .85rem 3rem; }
        .hero { padding: 1.65rem 1.35rem; border-radius: 19px; }
        .hero-badge { display: none; }
        .hero h1 { font-size: 2rem; }
        [data-testid="stForm"] { padding: 1.1rem; }
        .stTabs [data-baseweb="tab-list"] { width: 100%; }
        .stTabs [data-baseweb="tab"] { flex: 1; padding: 0 .65rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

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


st.markdown(
    f"""
    <section class="hero">
        <div class="hero-copy">
            <div class="brand">{icon("signal")} ChurnScope Intelligence</div>
            <h1>Know who needs attention before they leave.</h1>
            <p>Turn customer, contract, and service signals into an immediate churn-risk score with practical retention actions.</p>
        </div>
        <div class="hero-badge">{icon("chart")}</div>
    </section>
    """,
    unsafe_allow_html=True,
)

model = load_model()
df_raw = load_dataset()

tab_predict, tab_insights = st.tabs(["Risk assessment", "Portfolio insights"])

with tab_predict:
    with st.form("churn_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            section_heading("user", "Step 01", "Customer profile")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)

        with col2:
            section_heading("card", "Step 02", "Contract and billing")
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
            section_heading("services", "Step 03", "Services")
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

        submitted = st.form_submit_button(
            "Calculate risk score",
            type="primary",
            icon=":material/arrow_forward:",
            width="stretch",
        )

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
            section_heading("chart", "Assessment", "Prediction result")
            if prob >= 0.65:
                risk_class = "risk-high"
                risk_label = "High churn risk"
            elif prob >= 0.40:
                risk_class = "risk-medium"
                risk_label = "Moderate churn risk"
            else:
                risk_class = "risk-low"
                risk_label = "Low churn risk"

            st.markdown(
                f"""
                <div class="result-card {risk_class}">
                    <div class="status">{icon("shield")} {risk_label}</div>
                    <p>Estimated probability: <strong>{prob:.1%}</strong></p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.progress(min(max(prob, 0.0), 1.0))

            m1, m2 = st.columns(2)
            m1.metric("Predicted Class", "Churn (Yes)" if pred == 1 else "Stay (No)")
            m2.metric("Churn Probability", f"{prob:.1%}")

        with res_right:
            section_heading("spark", "Next best actions", "Recommended retention plan")
            row_dict = input_df.iloc[0].to_dict()
            tips_html = "".join(f"<li>{tip}</li>" for tip in get_retention_tips(row_dict, prob))
            st.markdown(
                f'<div class="recommendations"><ol>{tips_html}</ol></div>',
                unsafe_allow_html=True,
            )

            with st.expander("View model input features"):
                st.dataframe(
                    input_df[
                        ["NumServices", "AvgMonthly", "ChargeIncrease", "Fiber_Monthly"]
                    ].round(2),
                    width="stretch",
                )

with tab_insights:
    section_heading("chart", "Customer portfolio", "Dataset overview")
    k1, k2, k3, k4 = st.columns(4)
    churn_rate = (df_raw["Churn"] == "Yes").mean()
    k1.metric("Total Customers", f"{len(df_raw):,}")
    k2.metric("Overall Churn Rate", f"{churn_rate:.1%}")
    k3.metric("Avg Tenure", f"{df_raw['tenure'].mean():.1f} mos")
    k4.metric("Avg Monthly Bill", f"${df_raw['MonthlyCharges'].mean():.2f}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Churn rate by contract type**")
        contract_churn = (
            df_raw.assign(ChurnFlag=(df_raw["Churn"] == "Yes").astype(int))
            .groupby("Contract")["ChurnFlag"]
            .mean()
            .sort_values(ascending=False)
        )
        st.bar_chart(contract_churn)

    with c2:
        st.markdown("**Churn rate by internet service**")
        inet_churn = (
            df_raw.assign(ChurnFlag=(df_raw["Churn"] == "Yes").astype(int))
            .groupby("InternetService")["ChurnFlag"]
            .mean()
            .sort_values(ascending=False)
        )
        st.bar_chart(inet_churn)

    st.info(
        f"**Active model:** `{type(model.named_steps['classifier']).__name__}` "
        "inside a `ColumnTransformer` and `Pipeline`, balanced for churn classes and enhanced "
        "with four behavioral features."
    )
