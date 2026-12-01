
import streamlit as st
import pandas as pd
import requests
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Government Tender Risk Intelligence",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = "http://127.0.0.1:5000"

# ============================================================
# 2. MODEL FEATURES
# ============================================================

NUMERIC_FEATURES = [
    "contractor_experience_years",
    "contractor_previous_projects",
    "contractor_previous_delays",
    "number_of_bidders",
    "planned_duration_days",
    "monsoon_overlap_ratio",
    "contractor_historical_delay_rate",
    "planned_start_year",
    "planned_start_month",
    "planned_start_quarter"
]

CATEGORICAL_FEATURES = [
    "state",
    "department",
    "project_type",
    "procurement_method",
    "contractor_class",
    "terrain_type",
    "site_accessibility",
    "funding_status",
    "land_acquisition_required",
    "utility_shifting_required",
    "environmental_clearance_required"
]

REQUIRED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Dropdown options for the single prediction form
OPTIONS = {
    "state": [
        "Maharashtra", "Gujarat", "Madhya Pradesh", "Rajasthan",
        "Uttar Pradesh", "Karnataka", "Tamil Nadu", "Delhi",
        "West Bengal", "Bihar", "Telangana", "Kerala"
    ],
    "department": [
        "PWD", "NHAI", "Railways", "Irrigation",
        "Urban Development", "Rural Development", "Energy"
    ],
    "project_type": [
        "Road Construction", "Bridge Construction",
        "Building Construction", "Water Supply",
        "Railway Infrastructure", "Power Infrastructure",
        "Irrigation", "Other"
    ],
    "procurement_method": [
        "Open Tender", "Limited Tender", "Single Tender",
        "E-Procurement"
    ],
    "contractor_class": [
        "Class A", "Class B", "Class C", "Class D"
    ],
    "terrain_type": [
        "Plain", "Hilly", "Coastal", "Desert", "Mixed"
    ],
    "site_accessibility": [
        "Easy", "Moderate", "Difficult"
    ],
    "funding_status": [
        "Approved", "Pending", "Partially Approved"
    ],
    "land_acquisition_required": ["Yes", "No"],
    "utility_shifting_required": ["Yes", "No"],
    "environmental_clearance_required": ["Yes", "No"]
}

# ============================================================
# 3. SESSION STATE
# ============================================================

if "ui_theme" not in st.session_state:
    st.session_state.ui_theme = "Light"

if "single_result" not in st.session_state:
    st.session_state.single_result = None

if "batch_results" not in st.session_state:
    st.session_state.batch_results = None

if "batch_filename" not in st.session_state:
    st.session_state.batch_filename = None

if "last_page" not in st.session_state:
    st.session_state.last_page = "Executive Dashboard"

# ============================================================
# 4. THEME COLORS AND CUSTOM CSS
# ============================================================

DARK_MODE = st.session_state.ui_theme == "Dark"

if DARK_MODE:
    COLORS = {
        "background": "#0B1220",
        "sidebar": "#111C30",
        "card": "#18263D",
        "card_border": "#2B3C56",
        "text": "#F1F5F9",
        "muted": "#AAB8CC",
        "accent": "#F59E0B",
        "secondary": "#263750",
        "chart": "#18263D",
        "grid": "#34445B"
    }
    PLOT_TEMPLATE = "plotly_dark"
else:
    COLORS = {
        "background": "#F4F7FB",
        "sidebar": "#FFFFFF",
        "card": "#FFFFFF",
        "card_border": "#E1E8F0",
        "text": "#172B4D",
        "muted": "#64748B",
        "accent": "#F59E0B",
        "secondary": "#EDF2F7",
        "chart": "#FFFFFF",
        "grid": "#E2E8F0"
    }
    PLOT_TEMPLATE = "plotly_white"


st.markdown(
    f"""
    <style>

    /* Main application */
    .stApp {{
        background-color: {COLORS["background"]};
        color: {COLORS["text"]};
    }}

    [data-testid="stAppViewContainer"] {{
        background-color: {COLORS["background"]};
    }}

    /* Sidebar */
    [data-testid="stSidebar"] {{
        background-color: {COLORS["sidebar"]};
        border-right: 1px solid {COLORS["card_border"]};
    }}

    [data-testid="stSidebar"] * {{
        color: {COLORS["text"]};
    }}

    /* Main text */
    h1, h2, h3, h4, h5, h6 {{
        color: {COLORS["text"]} !important;
    }}

    p, label, li {{
        color: {COLORS["text"]};
    }}

    [data-testid="stCaptionContainer"] {{
        color: {COLORS["muted"]} !important;
    }}

    /* Header */
    .main-header {{
        background: {COLORS["card"]};
        border: 1px solid {COLORS["card_border"]};
        border-left: 6px solid {COLORS["accent"]};
        border-radius: 15px;
        padding: 28px 32px;
        margin-bottom: 25px;
        box-shadow: 0 5px 18px rgba(0,0,0,0.06);
    }}

    .main-header h1 {{
        color: {COLORS["text"]} !important;
        font-size: 30px;
        font-weight: 750;
        margin: 0;
    }}

    .main-header p {{
        color: {COLORS["muted"]} !important;
        font-size: 15px;
        margin-top: 12px;
        margin-bottom: 0;
    }}

    /* Metric cards */
    .metric-card {{
        background: {COLORS["card"]};
        border: 1px solid {COLORS["card_border"]};
        border-radius: 13px;
        padding: 20px;
        min-height: 125px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.05);
    }}

    .metric-label {{
        color: {COLORS["muted"]};
        font-size: 13px;
        font-weight: 600;
        margin-bottom: 12px;
    }}

    .metric-value {{
        color: {COLORS["text"]};
        font-size: 29px;
        font-weight: 750;
    }}

    .metric-description {{
        color: {COLORS["muted"]};
        font-size: 12px;
        margin-top: 7px;
    }}

    /* General cards */
    .info-card {{
        background: {COLORS["card"]};
        border: 1px solid {COLORS["card_border"]};
        border-radius: 13px;
        padding: 20px;
        margin-bottom: 15px;
    }}

    /* Inputs */
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextArea"] textarea {{
        background-color: {COLORS["card"]} !important;
        color: {COLORS["text"]} !important;
        border: 1px solid {COLORS["card_border"]} !important;
    }}

    [data-testid="stSelectbox"] [data-baseweb="select"] > div {{
        background-color: {COLORS["card"]} !important;
        color: {COLORS["text"]} !important;
        border-color: {COLORS["card_border"]} !important;
    }}

    [data-testid="stSelectbox"] [data-baseweb="select"] * {{
        color: {COLORS["text"]} !important;
    }}

    [data-baseweb="popover"] ul,
    [data-baseweb="popover"] li {{
        background-color: {COLORS["card"]} !important;
        color: {COLORS["text"]} !important;
    }}

    /* Buttons */
    .stButton > button,
    .stDownloadButton > button {{
        background-color: {COLORS["accent"]};
        color: #172B4D !important;
        border: none;
        border-radius: 9px;
        font-weight: 700;
        padding: 9px 18px;
    }}

    .stButton > button:hover,
    .stDownloadButton > button:hover {{
        background-color: #D97706;
        color: white !important;
        border: none;
    }}

    /* Alerts */
    [data-testid="stAlert"] {{
        border-radius: 10px;
    }}

    /* Dataframes */
    [data-testid="stDataFrame"] {{
        border: 1px solid {COLORS["card_border"]};
        border-radius: 10px;
    }}

    /* Footer */
    .app-footer {{
        border-top: 1px solid {COLORS["card_border"]};
        padding-top: 18px;
        margin-top: 40px;
        text-align: center;
        color: {COLORS["muted"]};
        font-size: 12px;
    }}

    /* Image gallery */
    [data-testid="stImage"] img {{
        border-radius: 12px;
    }}

    /* Form border */
    [data-testid="stForm"] {{
        background-color: {COLORS["card"]};
        border: 1px solid {COLORS["card_border"]};
        border-radius: 13px;
        padding: 20px;
    }}

    </style>
    """,
    unsafe_allow_html=True
)

# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def api_health():
    """Check whether Flask prediction API is running."""
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def metric_card(label, value, description=""):
    """Display a custom metric card."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def make_chart_layout(fig, title=None):
    """Apply consistent chart styling for both themes."""
    fig.update_layout(
        template=PLOT_TEMPLATE,
        paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["chart"],
        font=dict(color=COLORS["text"]),
        margin=dict(l=20, r=20, t=50, b=20),
        title=title,
        title_font=dict(size=18, color=COLORS["text"]),
        legend=dict(
            font=dict(color=COLORS["text"])
        )
    )

    fig.update_xaxes(
        gridcolor=COLORS["grid"],
        zerolinecolor=COLORS["grid"]
    )

    fig.update_yaxes(
        gridcolor=COLORS["grid"],
        zerolinecolor=COLORS["grid"]
    )

    return fig


def create_sample_csv():
    """Create a downloadable sample CSV template."""

    sample = {
        "contractor_experience_years": 12,
        "contractor_previous_projects": 20,
        "contractor_previous_delays": 4,
        "number_of_bidders": 8,
        "planned_duration_days": 365,
        "monsoon_overlap_ratio": 0.25,
        "contractor_historical_delay_rate": 0.20,
        "planned_start_year": 2024,
        "planned_start_month": 6,
        "planned_start_quarter": 2,
        "state": "Maharashtra",
        "department": "PWD",
        "project_type": "Road Construction",
        "procurement_method": "Open Tender",
        "contractor_class": "Class A",
        "terrain_type": "Plain",
        "site_accessibility": "Easy",
        "funding_status": "Approved",
        "land_acquisition_required": "No",
        "utility_shifting_required": "No",
        "environmental_clearance_required": "No"
    }

    return pd.DataFrame([sample])[REQUIRED_FEATURES]


def get_risk_category(probability):
    """Convert probability into risk category."""

    if probability < 0.10:
        return "Low"
    elif probability < 0.20:
        return "Moderate"
    else:
        return "High"


def normalize_prediction(result):
    """Normalize API prediction response into a common format."""

    probability = result.get(
        "delay_probability",
        result.get("probability", 0)
    )

    probability = float(probability)

    if probability > 1:
        probability = probability / 100

    predicted_status = result.get(
        "predicted_status",
        result.get("prediction", "Unknown")
    )

    risk_category = result.get(
        "risk_category",
        get_risk_category(probability)
    )

    return {
        "delay_probability": probability,
        "predicted_status": predicted_status,
        "risk_category": risk_category
    }


def get_batch_predictions(response_data):
    """Extract prediction list from Flask batch response."""

    if isinstance(response_data, list):
        return response_data

    if isinstance(response_data, dict):
        for key in ["predictions", "results", "data"]:
            if isinstance(response_data.get(key), list):
                return response_data[key]

    return []


def show_prediction_result(result):
    """Display single prediction details."""

    prediction = normalize_prediction(result)

    probability = prediction["delay_probability"]
    status = prediction["predicted_status"]
    risk = prediction["risk_category"]

    st.markdown("### Prediction Result")

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "Delay Probability",
            f"{probability:.2%}",
            "Estimated probability of project delay"
        )

    with col2:
        metric_card(
            "Predicted Status",
            status,
            "Model classification"
        )

    with col3:
        metric_card(
            "Risk Category",
            risk,
            "Probability-based risk band"
        )

    st.progress(
        min(max(probability, 0.0), 1.0),
        text=f"Delay Probability: {probability:.2%}"
    )

    st.caption(
        "Risk bands: Low below 10%, Moderate from 10% to below 20%, "
        "High at 20% or above."
    )


def show_batch_analytics(df):
    """Display charts for batch prediction results."""

    if df is None or df.empty:
        st.info("No batch prediction data available yet.")
        return

    st.markdown("### Batch Risk Distribution")

    col1, col2 = st.columns(2)

    with col1:
        risk_counts = (
            df["risk_category"]
            .value_counts()
            .reindex(["Low", "Moderate", "High"], fill_value=0)
            .reset_index()
        )

        risk_counts.columns = ["Risk Category", "Projects"]

        fig = px.bar(
            risk_counts,
            x="Risk Category",
            y="Projects",
            color="Risk Category",
            color_discrete_map={
                "Low": "#16A34A",
                "Moderate": "#F59E0B",
                "High": "#DC2626"
            }
        )

        fig = make_chart_layout(
            fig,
            "Projects by Risk Category"
        )

        st.plotly_chart(fig, width="stretch")

    with col2:
        status_counts = (
            df["predicted_status"]
            .value_counts()
            .reset_index()
        )

        status_counts.columns = ["Predicted Status", "Projects"]

        fig = px.bar(
            status_counts,
            x="Predicted Status",
            y="Projects",
            color="Predicted Status",
            color_discrete_map={
                "Delayed": "#DC2626",
                "On-time": "#16A34A",
                "On-time ": "#16A34A"
            }
        )

        fig = make_chart_layout(
            fig,
            "Predicted Project Status"
        )

        st.plotly_chart(fig, width="stretch")

    st.markdown("### Delay Probability Distribution")

    fig = px.histogram(
        df,
        x="delay_probability",
        nbins=15,
        labels={
            "delay_probability": "Delay Probability"
        }
    )

    fig.update_traces(
        marker_color=COLORS["accent"]
    )

    fig = make_chart_layout(
        fig,
        "Distribution of Predicted Delay Probabilities"
    )

    st.plotly_chart(fig, width="stretch")


# ============================================================
# 6. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 🏗️ Tender Intelligence")

    st.caption("Government Infrastructure Risk Platform")

    st.divider()

    st.markdown("### Appearance")

    selected_theme = st.selectbox(
        "Choose display mode",
        ["Light", "Dark"],
        index=0 if st.session_state.ui_theme == "Light" else 1,
        key="theme_selector"
    )

    if selected_theme != st.session_state.ui_theme:
        st.session_state.ui_theme = selected_theme
        st.rerun()

    st.divider()

    st.markdown("### Navigation")

    pages = [
        "Executive Dashboard",
        "Single Prediction",
        "Batch Prediction",
        "Risk Analytics",
        "About Project"
    ]

    page = st.radio(
        "Go to",
        pages,
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### System Status")

    health = api_health()

    if health:
        st.success("Prediction API Online")
    else:
        st.error("Prediction API Offline")

    st.caption("Model: Logistic Regression")
    st.caption("Prediction threshold: 20%")

    st.divider()

    st.caption("Government Tender Risk Intelligence")
    st.caption("Supervised Machine Learning Project")


# ============================================================
# 7. MAIN HEADER
# ============================================================

st.markdown(
    """
    <div class="main-header">
        <h1>Government Tender Risk Intelligence</h1>
        <p>
            Smart infrastructure monitoring |
            AI-powered delay prediction |
            Project risk analytics
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

if health:
    st.success("Prediction service is online and ready.")
else:
    st.error(
        "Prediction service is unavailable. "
        "Please start the Flask API in another terminal."
    )

# ============================================================
# 8. EXECUTIVE DASHBOARD
# ============================================================

if page == "Executive Dashboard":

    st.title("Executive Overview")

    st.write(
        "Monitor infrastructure tender risks and explore "
        "AI-generated project completion delay predictions."
    )

    # Infrastructure gallery
    st.markdown("### Infrastructure Project Gallery")

    photo1, photo2, photo3 = st.columns(3)

    with photo1:
        st.image(
            "https://images.unsplash.com/photo-1708064235945-227876771bbb?auto=format&fit=crop&w=900&q=85",
            caption="Road Infrastructure Development",
            width="stretch"
        )

    with photo2:
        st.image(
            "https://images.unsplash.com/photo-1791094028788-58a3c649efd1?auto=format&fit=crop&w=900&q=85",
            caption="Bridge Construction",
            width="stretch"
        )

    with photo3:
        st.image(
            "https://images.unsplash.com/photo-1779943741801-cad518a17c4f?auto=format&fit=crop&w=900&q=85",
            caption="Power Transmission Infrastructure",
            width="stretch"
        )

    st.divider()

    st.markdown("### Prediction Activity")

    batch_df = st.session_state.batch_results

    if batch_df is not None and not batch_df.empty:

        total = len(batch_df)

        delayed = (
            batch_df["predicted_status"]
            .astype(str)
            .str.lower()
            .str.strip()
            .eq("delayed")
            .sum()
        )

        low_risk = (
            batch_df["risk_category"]
            .eq("Low")
            .sum()
        )

        high_risk = (
            batch_df["risk_category"]
            .eq("High")
            .sum()
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card(
                "Projects Analysed",
                total,
                "Latest batch"
            )

        with c2:
            metric_card(
                "Predicted Delayed",
                delayed,
                "Model classification"
            )

        with c3:
            metric_card(
                "Low Risk",
                low_risk,
                "Probability below 10%"
            )

        with c4:
            metric_card(
                "High Risk",
                high_risk,
                "Probability 20% or above"
            )

        show_batch_analytics(batch_df)

        st.markdown("### Latest Batch Predictions")

        st.dataframe(
            batch_df,
            width="stretch",
            hide_index=True
        )

    else:

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card(
                "Projects Analysed",
                "0",
                "No batch uploaded yet"
            )

        with c2:
            metric_card(
                "Predicted Delayed",
                "0",
                "No prediction data"
            )

        with c3:
            metric_card(
                "Low Risk",
                "0",
                "No prediction data"
            )

        with c4:
            metric_card(
                "High Risk",
                "0",
                "No prediction data"
            )

        st.info(
            "Upload a CSV from the Batch Prediction page "
            "to view project risk analytics here."
        )

    if st.session_state.single_result is not None:

        st.divider()

        st.markdown("### Latest Single Prediction")

        show_prediction_result(
            st.session_state.single_result
        )


# ============================================================
# 9. SINGLE PREDICTION
# ============================================================

elif page == "Single Prediction":

    st.title("Single Tender Prediction")

    st.write(
        "Enter project and contractor details to estimate "
        "the probability of project completion delay."
    )

    st.info(
        "Prediction stage: Post-award. "
        "Provide information available after contractor award "
        "and before project execution."
    )

    with st.form("single_prediction_form"):

        st.markdown("### Contractor Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            experience = st.number_input(
                "Contractor Experience (Years)",
                min_value=0,
                max_value=100,
                value=12
            )

        with c2:
            previous_projects = st.number_input(
                "Previous Projects",
                min_value=0,
                max_value=10000,
                value=20
            )

        with c3:
            previous_delays = st.number_input(
                "Previous Delayed Projects",
                min_value=0,
                max_value=10000,
                value=4
            )

        st.markdown("### Tender Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            bidders = st.number_input(
                "Number of Bidders",
                min_value=1,
                max_value=1000,
                value=8
            )

        with c2:
            duration = st.number_input(
                "Planned Duration (Days)",
                min_value=1,
                max_value=5000,
                value=365
            )

        with c3:
            monsoon = st.number_input(
                "Monsoon Overlap Ratio",
                min_value=0.0,
                max_value=1.0,
                value=0.25,
                step=0.05
            )

        st.markdown("### Project Schedule")

        c1, c2, c3 = st.columns(3)

        with c1:
            start_year = st.number_input(
                "Planned Start Year",
                min_value=2000,
                max_value=2100,
                value=2024
            )

        with c2:
            start_month = st.selectbox(
                "Planned Start Month",
                list(range(1, 13)),
                index=5
            )

        with c3:
            start_quarter = ((start_month - 1) // 3) + 1

            st.number_input(
                "Planned Start Quarter",
                min_value=1,
                max_value=4,
                value=start_quarter,
                disabled=True
            )

        st.markdown("### Contractor Historical Performance")

        historical_rate = (
            previous_delays / previous_projects
            if previous_projects > 0
            else 0.0
        )

        st.metric(
            "Historical Delay Rate",
            f"{historical_rate:.2%}"
        )

        st.caption(
            "Calculated as previous delayed projects divided "
            "by total previous projects."
        )

        st.markdown("### Project Location and Department")

        c1, c2, c3 = st.columns(3)

        with c1:
            state = st.selectbox(
                "State",
                OPTIONS["state"]
            )

        with c2:
            department = st.selectbox(
                "Department",
                OPTIONS["department"]
            )

        with c3:
            project_type = st.selectbox(
                "Project Type",
                OPTIONS["project_type"]
            )

        st.markdown("### Procurement and Contractor Category")

        c1, c2, c3 = st.columns(3)

        with c1:
            procurement = st.selectbox(
                "Procurement Method",
                OPTIONS["procurement_method"]
            )

        with c2:
            contractor_class = st.selectbox(
                "Contractor Class",
                OPTIONS["contractor_class"]
            )

        with c3:
            terrain = st.selectbox(
                "Terrain Type",
                OPTIONS["terrain_type"]
            )

        st.markdown("### Site and Approval Conditions")

        c1, c2, c3 = st.columns(3)

        with c1:
            accessibility = st.selectbox(
                "Site Accessibility",
                OPTIONS["site_accessibility"]
            )

        with c2:
            funding = st.selectbox(
                "Funding Status",
                OPTIONS["funding_status"]
            )

        with c3:
            land = st.selectbox(
                "Land Acquisition Required",
                OPTIONS["land_acquisition_required"]
            )

        c1, c2 = st.columns(2)

        with c1:
            utility = st.selectbox(
                "Utility Shifting Required",
                OPTIONS["utility_shifting_required"]
            )

        with c2:
            environmental = st.selectbox(
                "Environmental Clearance Required",
                OPTIONS["environmental_clearance_required"]
            )

        submitted = st.form_submit_button(
            "Predict Tender Risk",
            width="stretch"
        )

    if submitted:

        if previous_delays > previous_projects:
            st.error(
                "Previous delayed projects cannot exceed "
                "total previous projects."
            )

        elif not health:
            st.error(
                "Flask API is offline. Start the API first."
            )

        else:

            payload = {
                "contractor_experience_years": experience,
                "contractor_previous_projects": previous_projects,
                "contractor_previous_delays": previous_delays,
                "number_of_bidders": bidders,
                "planned_duration_days": duration,
                "monsoon_overlap_ratio": monsoon,
                "contractor_historical_delay_rate": historical_rate,
                "planned_start_year": start_year,
                "planned_start_month": start_month,
                "planned_start_quarter": start_quarter,
                "state": state,
                "department": department,
                "project_type": project_type,
                "procurement_method": procurement,
                "contractor_class": contractor_class,
                "terrain_type": terrain,
                "site_accessibility": accessibility,
                "funding_status": funding,
                "land_acquisition_required": land,
                "utility_shifting_required": utility,
                "environmental_clearance_required": environmental
            }

            try:

                with st.spinner("Analysing tender risk..."):

                    response = requests.post(
                        f"{API_URL}/predict",
                        json=payload,
                        timeout=30
                    )

                    response.raise_for_status()

                    result = response.json()

                    st.session_state.single_result = result

                st.success("Prediction generated successfully!")

                show_prediction_result(result)

            except requests.RequestException as e:

                st.error(
                    f"Prediction request failed: {e}"
                )

                if getattr(e, "response", None) is not None:
                    st.code(e.response.text)


# ============================================================
# 10. BATCH PREDICTION
# ============================================================

elif page == "Batch Prediction":

    st.title("Batch Tender Prediction")

    st.write(
        "Upload a CSV containing multiple tender records "
        "to generate predictions in one request."
    )

    st.info(
        "Maximum supported batch size: 100 records."
    )

    st.markdown("### Step 1: Download CSV Template")

    template = create_sample_csv()

    st.download_button(
        "Download Sample CSV Template",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="tender_prediction_template.csv",
        mime="text/csv"
    )

    st.markdown("### Step 2: Upload Your CSV")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            input_df = pd.read_csv(uploaded_file)

            st.markdown("### Uploaded Data Preview")

            st.write(
                f"Rows: {input_df.shape[0]} | "
                f"Columns: {input_df.shape[1]}"
            )

            st.dataframe(
                input_df.head(10),
                width="stretch"
            )

            missing_columns = [
                col for col in REQUIRED_FEATURES
                if col not in input_df.columns
            ]

            extra_columns = [
                col for col in input_df.columns
                if col not in REQUIRED_FEATURES
            ]

            if missing_columns:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )

            elif extra_columns:

                st.warning(
                    "Extra columns will be ignored: "
                    + ", ".join(extra_columns)
                )

            elif len(input_df) == 0:

                st.error("The uploaded CSV is empty.")

            elif len(input_df) > 100:

                st.error(
                    "Batch size exceeds 100 records. "
                    "Please upload a smaller file."
                )

            elif not health:

                st.error(
                    "Flask API is offline. "
                    "Start the API before batch prediction."
                )

            else:

                if st.button(
                    "Run Batch Prediction",
                    width="stretch"
                ):

                    try:

                        with st.spinner(
                            "Processing tender records..."
                        ):

                            clean_df = input_df[
                                REQUIRED_FEATURES
                            ].copy()

                            # Convert pandas NaN values to JSON null
                            clean_df = clean_df.astype(object)
                            clean_df = clean_df.where(
                                pd.notna(clean_df),
                                None
                            )

                            records = clean_df.to_dict(
                                orient="records"
                            )

                            response = requests.post(
                                f"{API_URL}/predict/batch",
                                json=records,
                                timeout=120
                            )

                            response.raise_for_status()

                            response_data = response.json()

                            predictions = get_batch_predictions(
                                response_data
                            )

                            if not predictions:
                                st.error(
                                    "No predictions were returned "
                                    "by the API. Check the API response."
                                )

                            else:

                                result_df = pd.DataFrame(
                                    predictions
                                )

                                # Normalize prediction columns
                                normalized = result_df.apply(
                                    lambda row: normalize_prediction(
                                        row.to_dict()
                                    ),
                                    axis=1
                                )

                                normalized_df = pd.DataFrame(
                                    normalized.tolist()
                                )

                                # Keep original feature data and add results
                                final_df = pd.concat(
                                    [
                                        input_df.reset_index(drop=True),
                                        normalized_df.reset_index(drop=True)
                                    ],
                                    axis=1
                                )

                                # Sort by highest delay probability
                                final_df = final_df.sort_values(
                                    "delay_probability",
                                    ascending=False
                                ).reset_index(drop=True)

                                st.session_state.batch_results = final_df
                                st.session_state.batch_filename = uploaded_file.name

                                st.success(
                                    f"Successfully processed "
                                    f"{len(final_df)} records."
                                )

                                st.rerun()

                    except requests.RequestException as e:

                        st.error(
                            f"Batch prediction failed: {e}"
                        )

                        if getattr(e, "response", None) is not None:
                            st.code(e.response.text)

                    except Exception as e:

                        st.error(
                            f"Unexpected error: {e}"
                        )

        except Exception as e:

            st.error(
                f"Could not read CSV file: {e}"
            )

    # Show saved batch results
    batch_df = st.session_state.batch_results

    if batch_df is not None and not batch_df.empty:

        st.divider()

        st.markdown("### Batch Prediction Results")

        st.caption(
            f"Source file: {st.session_state.batch_filename}"
        )

        total = len(batch_df)

        delayed = (
            batch_df["predicted_status"]
            .astype(str)
            .str.lower()
            .str.strip()
            .eq("delayed")
            .sum()
        )

        high_risk = (
            batch_df["risk_category"]
            .eq("High")
            .sum()
        )

        moderate_risk = (
            batch_df["risk_category"]
            .eq("Moderate")
            .sum()
        )

        low_risk = (
            batch_df["risk_category"]
            .eq("Low")
            .sum()
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card("Total Records", total, "Analysed")

        with c2:
            metric_card("Predicted Delayed", delayed, "Model classification")

        with c3:
            metric_card("High Risk", high_risk, "20% probability or above")

        with c4:
            metric_card("Moderate Risk", moderate_risk, "10% to below 20%")

        st.markdown("#### Prediction Results Table")

        st.dataframe(
            batch_df,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download Prediction Results CSV",
            data=batch_df.to_csv(index=False).encode("utf-8"),
            file_name="government_tender_prediction_results.csv",
            mime="text/csv",
            width="stretch"
        )

        show_batch_analytics(batch_df)


# ============================================================
# 11. RISK ANALYTICS
# ============================================================

elif page == "Risk Analytics":

    st.title("Tender Risk Analytics")

    st.write(
        "Explore project risk distribution and predicted "
        "completion delay probabilities."
    )

    df = st.session_state.batch_results

    if df is None or df.empty:

        st.info(
            "No batch data available. "
            "Run a batch prediction to unlock risk analytics."
        )

    else:

        total = len(df)

        delayed = (
            df["predicted_status"]
            .astype(str)
            .str.lower()
            .str.strip()
            .eq("delayed")
            .sum()
        )

        low = df["risk_category"].eq("Low").sum()
        moderate = df["risk_category"].eq("Moderate").sum()
        high = df["risk_category"].eq("High").sum()

        avg_probability = df["delay_probability"].mean()

        st.markdown("### Key Risk Indicators")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card(
                "Total Projects",
                total,
                "Records analysed"
            )

        with c2:
            metric_card(
                "Predicted Delayed",
                delayed,
                "Model classification"
            )

        with c3:
            metric_card(
                "High Risk Projects",
                high,
                "Probability 20% or above"
            )

        with c4:
            metric_card(
                "Average Delay Probability",
                f"{avg_probability:.2%}",
                "Across analysed records"
            )

        st.divider()

        show_batch_analytics(df)

        st.divider()

        st.markdown("### Risk Category Breakdown")

        breakdown = pd.DataFrame({
            "Risk Category": ["Low", "Moderate", "High"],
            "Projects": [low, moderate, high]
        })

        fig = px.pie(
            breakdown,
            names="Risk Category",
            values="Projects",
            hole=0.55,
            color="Risk Category",
            color_discrete_map={
                "Low": "#16A34A",
                "Moderate": "#F59E0B",
                "High": "#DC2626"
            }
        )

        fig = make_chart_layout(
            fig,
            "Overall Risk Composition"
        )

        st.plotly_chart(fig, width="stretch")

        st.markdown("### Highest Risk Projects")

        top_df = df.sort_values(
            "delay_probability",
            ascending=False
        ).head(10)

        st.dataframe(
            top_df,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download Highest Risk Projects",
            data=top_df.to_csv(index=False).encode("utf-8"),
            file_name="highest_risk_tenders.csv",
            mime="text/csv"
        )


# ============================================================
# 12. ABOUT PROJECT
# ============================================================

elif page == "About Project":

    st.title("About This Project")

    st.write(
        "Government Tender Completion Risk Prediction is a "
        "supervised machine learning project designed to estimate "
        "the probability of delay in government infrastructure projects."
    )

    st.markdown("### Project Objective")

    st.write(
        "The objective is to identify tenders that may face "
        "completion delays using information available after "
        "contractor award and before project execution."
    )

    st.markdown("### Machine Learning Model")

    c1, c2 = st.columns(2)

    with c1:

        st.markdown(
            """
            <div class="info-card">
                <h4>Selected Algorithm</h4>
                <h2>Logistic Regression</h2>
                <p>Binary Classification</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:

        st.markdown(
            """
            <div class="info-card">
                <h4>Prediction Target</h4>
                <h2>Delay Status</h2>
                <p>Delayed / On-time</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### Model Evaluation")

    metrics = pd.DataFrame({
        "Evaluation Metric": [
            "Accuracy",
            "Precision (Delayed)",
            "Recall (Delayed)",
            "F1-Score (Delayed)",
            "ROC-AUC",
            "Average Precision"
        ],
        "Test Score": [
            "70.88%",
            "29.34%",
            "48.01%",
            "36.42%",
            "67.97%",
            "32.09%"
        ]
    })

    st.dataframe(
        metrics,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "These results are from the held-out temporal test set. "
        "The classification threshold used is 0.20."
    )

    st.markdown("### Technology Stack")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:
        st.markdown(
            """
            **Machine Learning**
            - Python
            - Pandas
            - NumPy
            - Scikit-learn
            - Logistic Regression
            """
        )

    with tech2:
        st.markdown(
            """
            **Backend**
            - Flask
            - REST API
            - Joblib
            - JSON
            """
        )

    with tech3:
        st.markdown(
            """
            **Frontend**
            - Streamlit
            - Plotly
            - Pandas
            - Custom CSS
            """
        )

    st.markdown("### Project Workflow")

    st.markdown(
        """
        1. Data Understanding and Exploratory Data Analysis
        2. Data Cleaning and Feature Engineering
        3. Data Preprocessing
        4. Temporal Train-Test Split
        5. Logistic Regression Model Training
        6. Model Evaluation and Threshold Selection
        7. Model Persistence using Joblib
        8. Flask Prediction API
        9. Streamlit Interactive Dashboard
        """
    )

    st.markdown("### Important Limitations")

    st.warning(
        """
        - The dataset used in this project is synthetic and is not official government data.
        - Model predictions are experimental and should not be treated as actual government project assessments.
        - Model performance depends on the quality and representativeness of the training data.
        - The prediction is intended for risk screening, not as a guarantee of project delay.
        """
    )


# ============================================================
# 13. FOOTER
# ============================================================

st.markdown(
    """
    <div class="app-footer">
        <p>
            Government Tender Risk Intelligence |
            Supervised Machine Learning Project
        </p>
        <p>
            Experimental predictions only. Not an official
            government risk assessment system.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
