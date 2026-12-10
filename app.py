from pathlib import Path
import joblib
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
    "card": '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 10h18M7 15h3"/></svg>',
    "chart": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg>',
    "shield": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 20 6v5c0 5-3.4 8.5-8 10-4.6-1.5-8-5-8-10V6l8-3Z"/><path d="m9 12 2 2 4-4"/></svg>',
    "spark": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m12 3 1.1 4.1L17 9l-3.9 1.9L12 15l-1.1-4.1L7 9l3.9-1.9L12 3ZM5 15l.7 2.3L8 18l-2.3.7L5 21l-.7-2.3L2 18l2.3-.7L5 15ZM19 13l.7 2.3 2.3.7-2.3.7L19 19l-.7-2.3L16 16l2.3-.7L19 13Z"/></svg>',
}


def icon(name: str) -> str:
    return ICONS[name]


def section_heading(icon_name: str, title: str) -> None:
    st.markdown(
        f"""
        <div class="section-heading">
            <span class="section-icon">{icon(icon_name)}</span>
            <h2>{title}</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

    [data-testid="stDecoration"] { display: none; }
    .block-container { max-width: 1100px; padding: 4rem 2rem; }

    .hero {
        position: relative; overflow: hidden; padding: 1.65rem 2rem;
        border-radius: 20px; color: white;
        background: linear-gradient(115deg, #171a3b 0%, #312e81 72%, #4338ca 100%);
        margin-bottom: .35rem;
    }
    .hero::after { content: ''; position: absolute; width: 320px; height: 320px;
        right: -80px; top: -150px; border-radius: 50%;
        border: 70px solid rgba(255,255,255,.055); }
    .hero-copy { position: relative; z-index: 1; }
    .brand { display: inline-flex; align-items: center; gap: .65rem; font-size: .76rem;
        font-weight: 700; letter-spacing: .13em; text-transform: uppercase; color: #c7d2fe; }
    .brand svg { width: 19px; height: 19px; stroke: currentColor; fill: none; stroke-width: 1.8; }
    .hero h1 { margin: .35rem 0 .45rem; padding: 0; color: white;
        font: 800 clamp(1.75rem, 4vw, 2.65rem)/1.12 'Manrope', sans-serif; letter-spacing: -.04em; }
    .hero p { margin: 0; color: #e0e7ff; font-size: .98rem; line-height: 1.5; }

    .st-key-assessment { border-radius: 18px; padding: .3rem; }
    .section-heading { display: flex; align-items: center; gap: .75rem; }
    .section-heading .section-icon { display: grid; place-items: center; flex: 0 0 36px; height: 36px;
        color: #4338ca; background: #eeedff; border-radius: 10px; }
    .section-heading svg { width: 19px; height: 19px; fill: none; stroke: currentColor; stroke-width: 1.7; }
    .section-heading h2 { font: 800 1.15rem/1.3 'Manrope', sans-serif; margin: 0; padding: 0; }
    .st-key-assessment [data-testid="stWidgetLabel"] p { font-weight: 600; }
    .st-key-assessment .stButton button { min-height: 44px; border-radius: 10px; font-weight: 700; }
    .result-card { border-radius: 18px; padding: 1.35rem 1.4rem; margin: .65rem 0 1rem;
        border: 1px solid; background: white; }
    .result-card .status { display: flex; align-items: center; gap: .65rem; font-weight: 800;
        font-family: 'Manrope', sans-serif; font-size: 1.08rem; }
    .result-card .status svg { width: 21px; height: 21px; fill: none; stroke: currentColor; stroke-width: 1.8; }
    .result-card p { margin: .45rem 0 0 1.75rem; color: #525c6d; }
    .risk-high { background: #fff4f3; border-color: #ffd4cf; color: #b42318; }
    .risk-medium { background: #fff8eb; border-color: #fee4b1; color: #b54708; }
    .risk-low { background: #effbf5; border-color: #c5ead6; color: #067647; }
    .recommendations li { margin-bottom: .55rem; line-height: 1.55; }

    @media (max-width: 700px) {
        .block-container { padding: 3.75rem 1rem 3rem; }
        .hero { padding: 1.35rem; border-radius: 16px; }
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
            <div class="brand">{icon("signal")} ChurnScope</div>
            <h1>Customer churn assessment</h1>
            <p>Estimate a customer's risk of leaving and see suggested retention actions.</p>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

model = load_model()
df_raw = load_dataset()

tab_predict, tab_insights = st.tabs(["Risk assessment", "Portfolio insights"])

with tab_predict:
    with st.container(key="assessment", border=True):
        section_heading("card", "Customer details")
        account, billing = st.columns(2, gap="medium")
        with account:
            contract = st.selectbox(
                "Contract type", ["Month-to-month", "One year", "Two year"]
            )
            internet_service = st.selectbox(
                "Internet service", ["Fiber optic", "DSL", "No"],
                format_func=lambda value: "No internet service" if value == "No" else value,
            )
            tenure = st.number_input(
                "Time as a customer (months)", min_value=0, max_value=72, value=12, step=1
            )
        with billing:
            monthly_charges = st.number_input(
                "Monthly bill ($)", min_value=18.0, max_value=120.0,
                value=70.0, step=0.5, format="%.2f",
            )
            payment_method = st.selectbox(
                "Payment method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )

        with st.expander("Optional customer details", icon=":material/tune:"):
            st.caption("Review the default values below and update any details you know.")
            profile, services = st.columns(2, gap="medium")
            with profile:
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior = st.checkbox("Senior citizen")
                partner = st.checkbox("Has a partner")
                dependents = st.checkbox("Has dependents")
            with services:
                phone_plan = st.selectbox(
                    "Phone plan", ["Single line", "Multiple lines", "No phone service"]
                )
                paperless = st.checkbox("Paperless billing", value=True)
                service_labels = {
                    "OnlineSecurity": "Online security",
                    "OnlineBackup": "Online backup",
                    "DeviceProtection": "Device protection",
                    "TechSupport": "Tech support",
                    "StreamingTV": "Streaming TV",
                    "StreamingMovies": "Streaming movies",
                }
                has_internet = internet_service != "No"
                add_ons = st.multiselect(
                    "Internet add-ons",
                    SERVICE_COLS,
                    format_func=service_labels.get,
                    placeholder="Select add-ons" if has_internet else "No internet service",
                    disabled=not has_internet,
                )
                total_charges = st.number_input(
                    "Total billed to date ($)", min_value=0.0, max_value=10000.0,
                    value=None, step=10.0, format="%.2f",
                    placeholder="Leave blank to estimate",
                    help="If blank, the estimate is the monthly bill multiplied by the number of months.",
                )

        st.caption("The score uses the default values shown under Optional customer details unless you edit them.")
        submitted = st.button(
            "Calculate risk score",
            type="primary",
            icon=":material/arrow_forward:",
            width="stretch",
        )

    if submitted:
        if has_internet:
            internet_add_ons = {service: "Yes" if service in add_ons else "No" for service in SERVICE_COLS}
        else:
            internet_add_ons = dict.fromkeys(SERVICE_COLS, "No internet service")

        phone_service, multiple_lines = {
            "Single line": ("Yes", "No"),
            "Multiple lines": ("Yes", "Yes"),
            "No phone service": ("No", "No phone service"),
        }[phone_plan]
        raw_input = {
            "gender": gender,
            "SeniorCitizen": int(senior),
            "Partner": "Yes" if partner else "No",
            "Dependents": "Yes" if dependents else "No",
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            **internet_add_ons,
            "Contract": contract,
            "PaperlessBilling": "Yes" if paperless else "No",
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": (
                total_charges if total_charges is not None else round(monthly_charges * tenure, 2)
            ),
        }

        input_df = add_engineered_features(pd.DataFrame([raw_input]))
        pred = int(model.predict(input_df)[0])
        prob = float(model.predict_proba(input_df)[0][1])

        st.divider()
        res_left, res_right = st.columns([1, 1.4])

        with res_left:
            section_heading("chart", "Prediction result")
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

            st.caption(f"Model prediction: {'Likely to leave' if pred == 1 else 'Likely to stay'}")

        with res_right:
            section_heading("spark", "Recommended retention actions")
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
    section_heading("chart", "Dataset overview")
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
