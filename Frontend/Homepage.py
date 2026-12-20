from pathlib import Path
import base64

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from lightgbm import LGBMClassifier

st.set_page_config(
    page_title="Banking IT Ticket Command Center",
    page_icon="🏦",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "Backend" / "Models" / "model_comparison" / "LightGBM.pkl"
DATA_PATH = ROOT / "Backend" / "Datasets" / "Finance_IT.csv"

# Original decorative artwork, embedded so the header works offline.
columns_svg = "".join(
    f'<g><rect x="{x}" y="105" width="19" height="65" rx="3" fill="url(#column)"/>'
    f'<path d="M{x+5} 110v54 M{x+13} 110v54" stroke="#f3dcff" opacity=".32"/>'
    f'<rect x="{x-3}" y="101" width="25" height="7" rx="2" fill="#d9b8ff"/>'
    f'<rect x="{x-3}" y="167" width="25" height="7" rx="2" fill="#b890ed"/></g>'
    for x in (99, 132, 165, 198)
)
BANK_ART = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 230">
<defs>
  <linearGradient id="column" x2="1" y2="1"><stop stop-color="#f0d9ff"/>
    <stop offset="1" stop-color="#9565d3"/></linearGradient>
  <linearGradient id="roof" x2=".9" y2="1"><stop stop-color="#f0d5ff"/>
    <stop offset="1" stop-color="#9e70df"/></linearGradient>
  <radialGradient id="glow"><stop stop-color="#ba83ff" stop-opacity=".32"/>
    <stop offset="1" stop-color="#ba83ff" stop-opacity="0"/></radialGradient>
</defs>
<ellipse cx="203" cy="111" rx="192" ry="111" fill="url(#glow)"/>
<g fill="none" stroke="#cba7ff" stroke-opacity=".23">
  <path d="M14 151h49l20-20 M275 82h37l21-21h54 M24 181h35l23-23
           M276 163h37l18 18h55 M47 69h30l17 17"/>
  <circle cx="15" cy="151" r="3"/><circle cx="387" cy="61" r="3"/>
  <circle cx="386" cy="181" r="3"/><circle cx="47" cy="69" r="3"/>
</g>
<g>
  <path d="M81 91 156 48 231 91Z" fill="url(#roof)" stroke="#e2c4ff" stroke-width="2"/>
  <path d="M100 86 156 56 212 86Z" fill="#674196" opacity=".75"/>
  <circle cx="156" cy="75" r="8" fill="#dcb7ff"/>
  <rect x="84" y="91" width="143" height="10" rx="3" fill="#cfadff"/>
  <rect x="93" y="102" width="126" height="72" rx="2" fill="#41255e"/>
  {columns_svg}
  <rect x="84" y="174" width="143" height="8" rx="2" fill="#d8b7ff"/>
  <rect x="77" y="183" width="157" height="8" rx="3" fill="#a578e5"/>
</g>
<g transform="translate(260 98) rotate(9)">
  <rect x="3" y="5" width="94" height="64" rx="9" fill="#211237" opacity=".5"/>
  <rect width="94" height="64" rx="9" fill="#56347f" stroke="#d0a5ff" stroke-width="1.5"/>
  <rect x="11" y="12" width="17" height="17" rx="4" fill="#c99eff"/>
  <path d="M36 17h42 M36 24h29 M12 39h65 M12 47h50" stroke="#e0c4ff"
        stroke-width="3" stroke-linecap="round" opacity=".85"/>
</g>
<g transform="translate(245 39) rotate(-10)">
  <rect width="63" height="37" rx="7" fill="#68429a" stroke="#caa2ff"/>
  <path d="M10 25v-6 M20 25V13 M30 25V8 M40 25V15 M50 25V10"
        stroke="#e9c8ff" stroke-width="4" stroke-linecap="round"/>
</g>
</svg>"""
art = base64.b64encode(BANK_ART.encode("utf-8")).decode("ascii")

css = """
<style>
.stApp {
    background:
      radial-gradient(ellipse at 95% 0%, #3e2460 0%, transparent 35%),
      linear-gradient(145deg, #120b20 0%, #211235 53%, #301a49 100%);
    background-attachment: fixed;
    color: #f5efff;
    font-family: "Segoe UI", Arial, sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMain"] { background: transparent; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1b102b, #2a1740);
}
.stApp h1, .stApp h2, .stApp h3 {
    color: #faf5ff;
    font-weight: 750;
    letter-spacing: -.025em;
}
.bank-banner {
    position: relative;
    overflow: hidden;
    min-height: 210px;
    padding: 30px 34px;
    border: 1px solid #77539f;
    border-radius: 22px;
    background:
      radial-gradient(ellipse at 90% 25%, #7544a4 0%, transparent 43%),
      linear-gradient(115deg, #34204f 0%, #492470 60%, #382052 100%);
    box-shadow: 0 14px 36px rgba(9, 3, 20, .3);
    margin: 0 0 20px;
}
.bank-banner-copy { position: relative; z-index: 1; max-width: 66%; }
.bank-eyebrow {
    color: #e0c5ff;
    font-size: .76rem;
    font-weight: 750;
    letter-spacing: .15em;
    margin-bottom: 12px;
}
.bank-banner h1 {
    margin: 0 0 8px;
    padding: 0;
    font-size: clamp(1.65rem, 3vw, 2.65rem);
    line-height: 1.12;
    color: #fff;
}
.bank-banner p { color: #eadcf8; font-size: 1rem; margin: 0; line-height: 1.5; }
.bank-art {
    position: absolute;
    right: 1%;
    top: 0;
    height: 100%;
    width: 36%;
    background: url("data:image/svg+xml;base64,ART_DATA") center right / contain no-repeat;
    pointer-events: none;
}
[data-testid="stMetric"], [data-testid="stForm"] {
    background: linear-gradient(145deg, #302044, #261737);
    border: 1px solid #624680;
    border-radius: 14px;
}
[data-testid="stMetric"] { padding: 14px 18px; }
[data-testid="stMetricValue"] { color: #e6caff; font-weight: 750; }
[data-testid="stBaseButton-primary"] {
    background: linear-gradient(100deg, #7034c5, #8846d8);
    color: white;
    border: 1px solid #b48bef;
    border-radius: 10px;
    font-weight: 700;
}
[data-baseweb="tab"][aria-selected="true"] { color: #e0b8ff; font-weight: 700; }
[data-baseweb="tab-highlight"] { background-color: #c084fc; }
@media (max-width: 700px) {
    .bank-banner { padding: 22px; min-height: auto; }
    .bank-banner-copy { max-width: 100%; }
    .bank-art { display: none; }
}
</style>
""".replace("ART_DATA", art)
st.markdown(css, unsafe_allow_html=True)
st.markdown(
    """<div class="bank-banner">
      <div class="bank-art" aria-hidden="true"></div>
      <div class="bank-banner-copy">
        <div class="bank-eyebrow">BANKING OPERATIONS</div>
        <h1>Banking IT Ticket Command Center</h1>
        <p>Monitor service levels, estimate ticket breach risk and review ticket data.</p>
      </div>
    </div>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(path, modified):
    pipeline = joblib.load(path)
    if not isinstance(pipeline.named_steps["model"], LGBMClassifier):
        raise ValueError("The saved estimator is not a LightGBM classifier.")
    if list(pipeline.classes_) != [0, 1]:
        raise ValueError("Expected classes 0 (met SLA) and 1 (breached SLA).")
    return pipeline


@st.cache_data
def load_data(path, modified):
    frame = pd.read_csv(path)
    frame.columns = frame.columns.astype(str).str.strip().str.lower()
    return frame


def model_fields(pipeline):
    numeric, categorical = {}, {}
    for name, transform, fields in pipeline.named_steps["prepare"].transformers_:
        if name == "numeric":
            for field, default in zip(fields, transform.named_steps["impute"].statistics_):
                numeric[field] = float(default) if pd.notna(default) else 0.0
        elif name == "categorical":
            encoder = transform.named_steps["encode"]
            defaults = transform.named_steps["impute"].statistics_
            for field, values, default in zip(fields, encoder.categories_, defaults):
                options = [value for value in values if pd.notna(value)]
                if not options:
                    raise ValueError(f"No categories available for {field}.")
                categorical[field] = (options, default)
    fields = list(pipeline.feature_names_in_)
    if set(fields) != set(numeric) | set(categorical):
        raise ValueError("The saved preprocessing format is not supported.")
    return fields, numeric, categorical


def prepare_input(frame, fields, numeric, categorical):
    frame = frame.copy()
    frame.columns = frame.columns.astype(str).str.strip().str.lower()
    if frame.columns.duplicated().any():
        raise ValueError("Column names must be unique.")
    missing = [field for field in fields if field not in frame]
    if missing:
        raise ValueError("Missing model columns: " + ", ".join(missing))
    frame = frame[fields].copy()
    for field in numeric:
        frame[field] = pd.to_numeric(frame[field], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
    for field, (options, _) in categorical.items():
        lookup = {str(value).strip().casefold(): value for value in options}
        frame[field] = frame[field].map(
            lambda value: np.nan if pd.isna(value)
            else lookup.get(str(value).strip().casefold(), np.nan)
        )
    return frame


def priority_tier(probability):
    # Illustrative routing thresholds. Review with the service desk before use.
    if probability >= .75:
        return "P1 - Critical"
    if probability >= .50:
        return "P2 - High"
    if probability >= .25:
        return "P3 - Medium"
    return "P4 - Low"


dataset = None
if DATA_PATH.is_file():
    try:
        dataset = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
    except Exception:
        st.warning("The dataset could not be read. Check Finance_IT.csv.")
else:
    st.warning("Dataset missing from Backend/Datasets/Finance_IT.csv.")

pipeline = None
if MODEL_PATH.is_file():
    try:
        pipeline = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
        fields, numeric, categorical = model_fields(pipeline)
    except Exception as error:
        pipeline = None
        st.error("LightGBM could not be loaded. Check the model and package versions.")
        st.caption(f"Model error type · {type(error).__name__}")
else:
    st.error("LightGBM.pkl is missing from Backend/Models/model_comparison/.")

if pipeline is not None:
    st.caption("● LightGBM connected · Saved model ready for scoring")

if dataset is not None:
    metric_columns = st.columns(3)
    metric_columns[0].metric("Ticket records", f"{len(dataset):,}", border=True)
    metric_columns[1].metric("Dataset columns", f"{len(dataset.columns):,}", border=True)
    if "sla_breached" in dataset:
        labels = pd.to_numeric(dataset["sla_breached"], errors="coerce")
        labels = labels[labels.isin([0, 1])]
        rate = f"{labels.mean():.1%}" if len(labels) else "Unavailable"
    else:
        rate = "Unavailable"
    metric_columns[2].metric("Historical SLA breach rate", rate, border=True)

simulator, batch, overview = st.tabs(["Ticket simulator", "Batch CSV scoring", "Dataset overview"])

with simulator:
    st.subheader("Estimate risk for one ticket")
    if pipeline is None:
        st.info("Connect the saved LightGBM model to score tickets.")
    else:
        st.caption("Defaults are training-data values. Update every field for your ticket.")
        st.info(
            "Some inputs, such as response time or status changes, may only be known later. "
            "Use this model only at a stage when its inputs are available."
        )
        with st.form("ticket_form"):
            inputs = {}
            for start in range(0, len(fields), 12):
                with st.expander(
                    f"Ticket fields {start + 1}–{min(start + 12, len(fields))}",
                    expanded=start == 0,
                ):
                    left, right = st.columns(2)
                    for index, field in enumerate(fields[start:start + 12]):
                        with (left if index % 2 == 0 else right):
                            label = field.replace("_", " ").title()
                            if field in numeric:
                                inputs[field] = st.number_input(
                                    label, value=numeric[field], key=f"num_{field}"
                                )
                            else:
                                options, default = categorical[field]
                                default_index = next(
                                    (i for i, value in enumerate(options)
                                     if str(value) == str(default)), 0
                                )
                                inputs[field] = st.selectbox(
                                    label, options, index=default_index,
                                    format_func=str, key=f"cat_{field}",
                                )
            submitted = st.form_submit_button("Calculate ticket risk", type="primary")
        if submitted:
            try:
                row = prepare_input(pd.DataFrame([inputs]), fields, numeric, categorical)
                probability = float(pipeline.predict_proba(row)[0, 1])
                result = st.columns(2)
                result[0].metric("Estimated breach probability", f"{probability:.1%}", border=True)
                result[1].metric("Suggested priority", priority_tier(probability), border=True)
                st.caption("Priority thresholds are illustrative and require service-desk review.")
            except Exception as error:
                st.error(f"Scoring failed ({type(error).__name__}).")

with batch:
    st.subheader("Score tickets from a CSV")
    if pipeline is None:
        st.info("Connect the saved LightGBM model to score CSV files.")
    else:
        st.download_button(
            "Download input template",
            data=pd.DataFrame(columns=fields).to_csv(index=False).encode("utf-8"),
            file_name="ticket_template.csv", mime="text/csv",
        )
        uploaded = st.file_uploader("Choose a ticket CSV", type=["csv"])
        if uploaded is not None:
            try:
                records = pd.read_csv(uploaded)
                if records.empty:
                    st.warning("The CSV has no ticket rows.")
                else:
                    prepared = prepare_input(records, fields, numeric, categorical)
                    if prepared.isna().any().any():
                        st.warning(
                            "Some values are missing or unrecognized. The saved pipeline "
                            "will fill them using training-data defaults."
                        )
                    probabilities = pipeline.predict_proba(prepared)[:, 1]
                    records["Model_Breach_Probability"] = probabilities.round(4)
                    records["Suggested_Priority"] = [priority_tier(p) for p in probabilities]
                    st.dataframe(records.head(250), width="stretch")
                    st.download_button(
                        "Download scored CSV", records.to_csv(index=False).encode("utf-8"),
                        file_name="scored_tickets.csv", mime="text/csv",
                    )
            except Exception as error:
                st.error(f"CSV could not be scored ({type(error).__name__}): {error}")

with overview:
    st.subheader("Dataset overview")
    if dataset is None:
        st.info("Add Finance_IT.csv to view the dataset.")
    else:
        st.caption("Historical data from Finance_IT.csv.")
        schema = pd.DataFrame({
            "Column": dataset.columns,
            "Data type": dataset.dtypes.astype(str).values,
            "Missing values": dataset.isna().sum().values,
        })
        st.dataframe(schema, width="stretch", hide_index=True)
        if st.checkbox("Show first 100 records"):
            preview = dataset.drop(columns=["ticket_id"], errors="ignore").head(100)
            st.dataframe(preview, width="stretch", hide_index=True)
            st.caption("Ticket IDs are hidden in this preview.")

