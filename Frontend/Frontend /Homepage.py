from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


st.set_page_config(
    page_title="Banking IT Ticket Prioritization",
    page_icon="🏦",
    layout="wide",
)

st.markdown("""
<style>
.stApp {
    background:
        radial-gradient(circle at 85% 10%, rgba(216, 180, 254, 0.24), transparent 28%),
        linear-gradient(135deg, #170a2e 0%, #32105a 52%, #4c1d78 100%);
    color: #faf5ff;
    font-family: "Segoe UI", Arial, sans-serif;
}
h1, h2, h3 {
    color: #ffffff !important;
    font-weight: 800 !important;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #210b3d, #35115a);
}
[data-testid="stMetric"] {
    background: rgba(91, 33, 143, 0.48);
    border: 1px solid rgba(216, 180, 254, 0.4);
    border-radius: 16px;
    padding: 18px;
    box-shadow: 0 8px 24px rgba(10, 3, 20, 0.25);
}
[data-testid="stMetricLabel"] {
    color: #e9d5ff !important;
    font-weight: 700 !important;
}
[data-testid="stMetricValue"] {
    color: #f0abfc !important;
    font-weight: 800 !important;
}
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, #a855f7, #ec4899);
    color: white;
    border: 0;
    border-radius: 10px;
    font-weight: 800;
}
.hero {
    padding: 28px;
    margin: 8px 0 24px;
    border: 1px solid rgba(233, 213, 255, 0.35);
    border-radius: 20px;
    background: linear-gradient(110deg, rgba(76, 29, 120, 0.92), rgba(49, 16, 90, 0.78));
    box-shadow: 0 12px 32px rgba(10, 3, 20, 0.3);
}
.hero-title {
    font-size: 32px;
    font-weight: 900;
    color: #fff;
}
.hero-subtitle {
    color: #e9d5ff;
    font-size: 16px;
}
.hero-art {
    font-size: 46px;
    text-align: center;
    padding: 18px;
    border-radius: 16px;
    background: rgba(216, 180, 254, 0.12);
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="hero-title">🏦 Banking IT Ticket Command Center</div>
  <div class="hero-subtitle">
    🎟️ Prioritize support tickets, estimate SLA risk, and track delays.
  </div>
  <div class="hero-art">🏛️　🎫　🎟️　📊</div>
</div>
""", unsafe_allow_html=True)


def priority_tier(probability):
    if probability >= 0.75:
        return "P1 - Critical"
    if probability >= 0.50:
        return "P2 - High"
    if probability >= 0.25:
        return "P3 - Medium"
    return "P4 - Low"


def rule_based_risk(ticket):
    score = 0.18
    drivers = []

    priority = str(ticket.get("priority", "")).upper()
    if "P1" in priority:
        score += 0.22
        drivers.append(("P1 ticket priority", 0.22))
    elif "P2" in priority:
        score += 0.12
        drivers.append(("P2 ticket priority", 0.12))

    reassignments = float(ticket.get("num_reassignments", 0) or 0)
    if reassignments > 0:
        impact = min(0.26, reassignments * 0.085)
        score += impact
        drivers.append(("Team reassignments", impact))

    escalations = float(ticket.get("escalation_count", 0) or 0)
    if escalations > 0:
        impact = min(0.20, escalations * 0.09)
        score += impact
        drivers.append(("Escalations", impact))

    if str(ticket.get("initial_assignment_correct", "Yes")).lower() == "no":
        score += 0.19
        drivers.append(("Incorrect initial assignment", 0.19))

    if str(ticket.get("requires_vendor_involvement", "No")).lower() == "yes":
        score += 0.15
        drivers.append(("Vendor involvement", 0.15))

    if str(ticket.get("requires_change_approval", "No")).lower() == "yes":
        score += 0.10
        drivers.append(("Change approval", 0.10))

    response = float(ticket.get("time_to_first_response_hrs", 1) or 1)
    sla = max(float(ticket.get("sla_resolution_target_hrs", 24) or 24), 0.5)
    if response / sla > 0.20:
        impact = min(0.24, (response / sla) * 0.35)
        score += impact
        drivers.append(("Slow first response relative to SLA", impact))

    if not drivers:
        drivers = [
            ("Baseline queue load", 0.10),
            ("Standard SLA window", 0.05),
            ("Normal routing path", 0.03),
        ]

    drivers.sort(key=lambda item: item[1], reverse=True)
    return float(np.clip(score, 0.03, 0.98)), drivers[:3]


def find_dataset():
    frontend = Path(__file__).resolve().parent
    project = frontend.parent

    paths = [
        project / "Backend" / "Datasets" / "Finance_IT.csv",
        project / "Backend" / "Datasets" / "Finance_IT (1).csv",
        project / "Backend" / "Datasets" / "Finance_IT (2).csv",
        project / "Finance_IT.csv",
    ]
    return next((path for path in paths if path.exists()), None)


@st.cache_resource
def train_model(csv_path, modified_time):
    data = pd.read_csv(csv_path)
    data.columns = [str(column).strip() for column in data.columns]

    lookup = {column.lower(): column for column in data.columns}
    target = next(
        (
            lookup[name]
            for name in ("sla_breached", "sla_breach", "actual_sla_breach")
            if name in lookup
        ),
        None,
    )
    if target is None:
        raise ValueError(
            "CSV needs a target column named sla_breached, sla_breach, "
            "or actual_sla_breach."
        )

    data = data.dropna(subset=[target]).drop_duplicates()
    raw_y = data[target]

    if raw_y.dtype == object:
        y = raw_y.astype(str).str.strip().str.lower().map({
            "yes": 1, "true": 1, "1": 1, "breached": 1,
            "no": 0, "false": 0, "0": 0, "not breached": 0,
            "not_breached": 0,
        })
    else:
        y = pd.to_numeric(raw_y, errors="coerce")

    valid = y.notna()
    data = data.loc[valid].copy()
    y = y.loc[valid].astype(int)
    if y.nunique() < 2:
        raise ValueError("Target column must contain both 0 and 1 examples.")

    X = data.drop(columns=[target])
    ignored = {
        "ticket_id", "incident_id", "id", "resolution_time",
        "resolution_time_hours", "actual_resolution_time",
        "closed_date", "resolved_at",
    }
    X = X.drop(
        columns=[column for column in X.columns if column.lower() in ignored],
        errors="ignore",
    )

    if "created_date" in X.columns:
        dates = pd.to_datetime(X["created_date"], errors="coerce")
        X["created_year"] = dates.dt.year
        X["created_month"] = dates.dt.month
        X["created_day"] = dates.dt.day
        X = X.drop(columns=["created_date"])

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [column for column in X.columns if column not in numeric]

    steps = []
    if numeric:
        steps.append(("numbers", SimpleImputer(strategy="median"), numeric))
    if categorical:
        steps.append((
            "categories",
            Pipeline([
                ("fill", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))
    if not steps:
        raise ValueError("No usable feature columns found in the CSV.")

    model = Pipeline([
        ("prepare", ColumnTransformer(transformers=steps)),
        ("forest", RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced",
            random_state=42,
        )),
    ])
    model.fit(X, y)
    return model, X, numeric


dataset = find_dataset()
model = None
features = pd.DataFrame()
numeric_columns = []

if dataset:
    try:
        model, features, numeric_columns = train_model(
            str(dataset), dataset.stat().st_mtime
        )
        st.success(f"Model trained from {dataset.name}.")
    except Exception as error:
        st.warning(f"Could not train model: {error}")
else:
    st.info(
        "No Finance_IT CSV found. Rule based scoring works without it. "
        "Put your CSV in Backend/Datasets to enable model predictions."
    )


simulator, batch_tab, data_tab = st.tabs([
    "🎫 Ticket Simulator", "📂 Batch CSV Scoring", "📊 Dataset"
])

with simulator:
    st.subheader("Estimate risk for one ticket")
    c1, c2, c3 = st.columns(3)

    with c1:
        priority = st.selectbox(
            "Priority", ["P1-Critical", "P2-High", "P3-Medium", "P4-Low"]
        )
        reassigned = st.number_input("Team reassignments", min_value=0, value=1)
        escalations = st.number_input("Escalations", min_value=0, value=0)

    with c2:
        assignment = st.selectbox("Initial assignment correct?", ["Yes", "No"])
        vendor = st.selectbox("Requires vendor?", ["No", "Yes"])
        approval = st.selectbox("Requires change approval?", ["No", "Yes"])

    with c3:
        response = st.number_input("First response time (hours)", min_value=0.0, value=3.0)
        sla = st.number_input("SLA target (hours)", min_value=0.5, value=8.0)
        system = st.text_input("Affected system", "Core Banking")

    if st.button("Calculate ticket risk", type="primary"):
        ticket = {
            "priority": priority,
            "num_reassignments": reassigned,
            "escalation_count": escalations,
            "initial_assignment_correct": assignment,
            "requires_vendor_involvement": vendor,
            "requires_change_approval": approval,
            "time_to_first_response_hrs": response,
            "sla_resolution_target_hrs": sla,
            "affected_system": system,
        }

        risk, drivers = rule_based_risk(ticket)
        left, right = st.columns(2)

        with left:
            st.metric("Rule based risk estimate", f"{risk:.1%}")
            st.write("Priority tier:", priority_tier(risk))

        with right:
            if model is not None:
                row = {
                    column: ticket.get(
                        column, 0 if column in numeric_columns else "Unknown"
                    )
                    for column in features.columns
                }
                prediction = model.predict_proba(pd.DataFrame([row]))[0, 1]
                st.metric("Trained model prediction", f"{prediction:.1%}")
                st.write("Model tier:", priority_tier(prediction))
            else:
                st.metric("Trained model prediction", "Dataset required")

        st.write("Top rule based risk drivers")
        st.dataframe(
            pd.DataFrame(drivers, columns=["Driver", "Impact"]),
            use_container_width=True,
            hide_index=True,
        )


with batch_tab:
    st.subheader("Score tickets from a CSV")
    uploaded = st.file_uploader("Choose a ticket CSV", type=["csv"])

    if uploaded is not None:
        batch = pd.read_csv(uploaded)
        st.write(f"Loaded {len(batch):,} tickets.")

        if model is not None:
            model_batch = batch.copy()
            if "created_date" in model_batch.columns:
                dates = pd.to_datetime(model_batch["created_date"], errors="coerce")
                model_batch["created_year"] = dates.dt.year
                model_batch["created_month"] = dates.dt.month
                model_batch["created_day"] = dates.dt.day
                model_batch = model_batch.drop(columns=["created_date"])

            for column in features.columns:
                if column not in model_batch.columns:
                    model_batch[column] = (
                        0 if column in numeric_columns else "Unknown"
                    )

            probabilities = model.predict_proba(
                model_batch[features.columns]
            )[:, 1]
            batch["Model_Breach_Probability"] = probabilities.round(4)
            batch["Model_Priority_Tier"] = [
                priority_tier(value) for value in probabilities
            ]

        rule_scores = batch.apply(
            lambda row: rule_based_risk(row.to_dict())[0], axis=1
        )
        batch["Rule_Based_Risk_Estimate"] = rule_scores.round(4)
        batch["Rule_Based_Priority_Tier"] = [
            priority_tier(value) for value in rule_scores
        ]

        st.dataframe(batch.head(250), use_container_width=True)
        st.download_button(
            "Download scored CSV",
            data=batch.to_csv(index=False).encode("utf-8"),
            file_name="scored_tickets.csv",
            mime="text/csv",
        )


with data_tab:
    st.subheader("Training dataset")
    if dataset is not None:
        st.caption(f"Source: {dataset}")
        st.dataframe(features.head(100), use_container_width=True)
    else:
        st.write("Place Finance_IT.csv in the project's Backend/Datasets folder.")
