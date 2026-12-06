from pathlib import Path
import json
import textwrap

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from streamlit_option_menu import option_menu

from auth import (
    authenticate,
    load_users,
    add_user,
    update_role,
    set_user_status,
    reset_password,
    delete_user
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Enterprise Backup Prediction System",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

DEFAULT_DATA = (
    DATA_DIR /
    "backup_jobs_synthetic.csv"
)

MODEL_PATH = (
    ARTIFACTS_DIR /
    "best_model.joblib"
)

METRICS_PATH = (
    ARTIFACTS_DIR /
    "metrics.json"
)

METADATA_PATH = (
    ARTIFACTS_DIR /
    "model_metadata.json"
)

IMPORTANCE_PATH = (
    ARTIFACTS_DIR /
    "feature_importance.csv"
)


# ============================================================
# MODEL FEATURES
# ============================================================

MODEL_FEATURES = [
    "Backup_Type",
    "Workload_Type",
    "Backup_Size_GB",
    "Throughput_MBps",
    "CPU_Usage_Pct",
    "Memory_Usage_Pct",
    "Storage_Utilization_Pct",
    "Compression_Ratio",
    "Deduplication_Ratio",
    "Concurrent_Jobs",
    "Retry_Count",
    "Backup_Hour",
    "Day_Of_Week",
    "Weekend"
]


# ============================================================
# SESSION STATE
# ============================================================

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "user" not in st.session_state:
    st.session_state.user = None

if "theme" not in st.session_state:
    st.session_state.theme = "dark"

if "dataset" not in st.session_state:
    st.session_state.dataset = None

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


# ============================================================
# THEME CSS
# ============================================================

def apply_theme():

    dark = (
        st.session_state.theme == "dark"
    )

    if dark:

        css = """
        <style>

        :root {
            --background: #020c1b;
            --background2: #061a33;
            --sidebar: #041126;

            --card: rgba(
                8,
                30,
                62,
                0.90
            );

            --card2: rgba(
                9,
                40,
                80,
                0.85
            );

            --border: rgba(
                255,
                255,
                255,
                .07
            );

            --text: #ffffff;
            --muted: #92a8c7;

            --blue: #0788ff;
            --purple: #713cff;

            --green: #00d084;
            --red: #ff5370;
            --yellow: #ffb833;
        }


        html,
        body,
        [class*="css"] {

            font-family:
                Inter,
                "Segoe UI",
                sans-serif;
        }


        .stApp {

            background:

                radial-gradient(
                    circle at 60% 0%,
                    rgba(
                        0,
                        119,
                        255,
                        .25
                    ),
                    transparent 32%
                ),

                radial-gradient(
                    circle at 90% 100%,
                    rgba(
                        0,
                        90,
                        255,
                        .20
                    ),
                    transparent 35%
                ),

                linear-gradient(
                    145deg,
                    #020b19,
                    #06172f,
                    #031225
                );

            color: var(--text);
        }


        [data-testid="stSidebar"] {

            background:

                linear-gradient(
                    180deg,
                    rgba(
                        3,
                        14,
                        33,
                        .99
                    ),
                    rgba(
                        5,
                        25,
                        53,
                        .99
                    )
                );

            border-right:

                1px solid
                rgba(
                    255,
                    255,
                    255,
                    .06
                );
        }


        [data-testid="stSidebar"]
        * {

            color:
                #d7e5fa;
        }


        .block-container {

            padding-top:
                1.4rem;

            padding-bottom:
                3rem;

            max-width:
                1650px;
        }


        .vision-card {

            background:

                linear-gradient(
                    145deg,
                    rgba(
                        9,
                        32,
                        66,
                        .92
                    ),
                    rgba(
                        6,
                        27,
                        58,
                        .93
                    )
                );

            border:
                1px solid
                rgba(
                    255,
                    255,
                    255,
                    .07
                );

            border-radius:
                18px;

            padding:
                20px;

            box-shadow:

                0 15px 45px
                rgba(
                    0,
                    0,
                    0,
                    .25
                );

            backdrop-filter:
                blur(15px);
        }


        .metric-card {

            background:

                linear-gradient(
                    145deg,
                    rgba(
                        8,
                        30,
                        63,
                        .95
                    ),
                    rgba(
                        8,
                        42,
                        80,
                        .85
                    )
                );

            border:
                1px solid
                rgba(
                    255,
                    255,
                    255,
                    .07
                );

            border-radius:
                18px;

            padding:
                20px;

            min-height:
                122px;

            box-shadow:

                0 12px 35px
                rgba(
                    0,
                    0,
                    0,
                    .22
                );
        }


        .metric-label {

            font-size:
                12px;

            color:
                #8ca5c7;

            margin-bottom:
                10px;

            font-weight:
                600;
        }


        .metric-value {

            font-size:
                30px;

            color:
                white;

            font-weight:
                760;

            line-height:
                1;
        }


        .metric-subtitle {

            margin-top:
                8px;

            font-size:
                11px;

            color:
                #7890b2;
        }


        .page-title {

            font-size:
                27px;

            font-weight:
                760;

            color:
                white;

            margin-bottom:
                2px;
        }


        .page-subtitle {

            color:
                #8da3c2;

            font-size:
                13px;

            margin-bottom:
                18px;
        }


        .section-title {

            color:
                white;

            font-size:
                18px;

            font-weight:
                700;

            margin-top:
                6px;

            margin-bottom:
                4px;
        }


        .section-description {

            color:
                #879fbe;

            font-size:
                12px;

            margin-bottom:
                14px;
        }


        .gradient-line {

            height:
                4px;

            border-radius:
                999px;

            background:

                linear-gradient(
                    90deg,
                    #007cff,
                    #00a8ff,
                    #7048ff
                );

            margin-bottom:
                16px;
        }


        .profile-avatar {

            width:
                60px;

            height:
                60px;

            border-radius:
                16px;

            display:
                flex;

            align-items:
                center;

            justify-content:
                center;

            font-size:
                26px;

            font-weight:
                bold;

            color:
                white;

            background:

                linear-gradient(
                    135deg,
                    #168cff,
                    #7042ff
                );

            box-shadow:

                0 10px 30px
                rgba(
                    50,
                    110,
                    255,
                    .30
                );
        }


        .risk-low {

            color:
                #38e69a;
        }


        .risk-medium {

            color:
                #ffc14d;
        }


        .risk-high {

            color:
                #ff667d;
        }


        .recommend-card {

            padding:
                14px 16px;

            border-radius:
                13px;

            background:

                rgba(
                    10,
                    43,
                    82,
                    .70
                );

            border-left:

                4px solid
                #0788ff;

            border-top:
                1px solid
                rgba(
                    255,
                    255,
                    255,
                    .05
                );

            border-right:
                1px solid
                rgba(
                    255,
                    255,
                    255,
                    .05
                );

            border-bottom:
                1px solid
                rgba(
                    255,
                    255,
                    255,
                    .05
                );

            margin-bottom:
                8px;

            color:
                #d8e7fa;
        }


        div[data-testid="stMetric"] {

            background:

                linear-gradient(
                    145deg,
                    rgba(
                        8,
                        29,
                        60,
                        .94
                    ),
                    rgba(
                        8,
                        42,
                        82,
                        .85
                    )
                );

            border:

                1px solid
                rgba(
                    255,
                    255,
                    255,
                    .06
                );

            border-radius:
                16px;

            padding:
                18px;
        }


        div[data-testid="stMetricValue"] {

            color:
                white;
        }


        .stButton > button,
        .stDownloadButton > button,
        .stFormSubmitButton > button {

            border-radius:
                9px !important;

            border:
                none !important;

            min-height:
                41px;

            background:

                linear-gradient(
                    135deg,
                    #007cff,
                    #1d8fff
                ) !important;

            color:
                white !important;

            font-weight:
                650 !important;

            box-shadow:

                0 7px 22px
                rgba(
                    0,
                    126,
                    255,
                    .25
                );
        }


        .stButton > button:hover,
        .stDownloadButton > button:hover {

            filter:
                brightness(1.08);
        }


        div[data-baseweb="select"]
        > div,

        .stTextInput input,

        .stNumberInput input,

        textarea {

            background:
                rgba(
                    3,
                    18,
                    39,
                    .85
                ) !important;

            border-color:
                rgba(
                    255,
                    255,
                    255,
                    .09
                ) !important;

            color:
                white !important;
        }


        [data-testid="stDataFrame"] {

            border:

                1px solid
                rgba(
                    255,
                    255,
                    255,
                    .06
                );

            border-radius:
                14px;

            overflow:
                hidden;
        }


        hr {

            border-color:
                rgba(
                    255,
                    255,
                    255,
                    .07
                ) !important;
        }


        #MainMenu {
            visibility:
                hidden;
        }


        footer {
            visibility:
                hidden;
        }


        header {
            visibility:
                hidden;
        }

        </style>
        """

    else:

        css = """
        <style>

        :root {
            --background: #edf5ff;
            --sidebar: #ffffff;

            --card: #ffffff;

            --border: #d9e5f2;

            --text: #142237;

            --muted: #6d7f98;

            --blue: #0579ef;

            --green: #10b981;

            --red: #ef4444;

            --yellow: #f59e0b;
        }


        html,
        body,
        [class*="css"] {

            font-family:
                Inter,
                "Segoe UI",
                sans-serif;
        }


        .stApp {

            background:

                radial-gradient(
                    circle at 70% 0%,
                    #d6ebff,
                    transparent 30%
                ),

                linear-gradient(
                    145deg,
                    #eef6ff,
                    #f8fbff
                );

            color:
                #142237;
        }


        [data-testid="stSidebar"] {

            background:

                linear-gradient(
                    180deg,
                    #ffffff,
                    #edf5ff
                );

            border-right:

                1px solid
                #dbe7f3;
        }


        [data-testid="stSidebar"]
        * {

            color:
                #273c57;
        }


        .block-container {

            padding-top:
                1.4rem;

            padding-bottom:
                3rem;

            max-width:
                1650px;
        }


        .vision-card {

            background:
                rgba(
                    255,
                    255,
                    255,
                    .95
                );

            border:

                1px solid
                #dce7f2;

            border-radius:
                18px;

            padding:
                20px;

            box-shadow:

                0 12px 34px
                rgba(
                    45,
                    84,
                    130,
                    .10
                );
        }


        .metric-card {

            background:
                white;

            border:

                1px solid
                #dae7f3;

            border-radius:
                18px;

            padding:
                20px;

            min-height:
                122px;

            box-shadow:

                0 10px 30px
                rgba(
                    57,
                    88,
                    126,
                    .10
                );
        }


        .metric-label {

            font-size:
                12px;

            color:
                #73859d;

            margin-bottom:
                10px;

            font-weight:
                600;
        }


        .metric-value {

            font-size:
                30px;

            color:
                #152337;

            font-weight:
                760;

            line-height:
                1;
        }


        .metric-subtitle {

            margin-top:
                8px;

            font-size:
                11px;

            color:
                #8698ad;
        }


        .page-title {

            font-size:
                27px;

            font-weight:
                760;

            color:
                #152337;

            margin-bottom:
                2px;
        }


        .page-subtitle {

            color:
                #71849c;

            font-size:
                13px;

            margin-bottom:
                18px;
        }


        .section-title {

            color:
                #17263a;

            font-size:
                18px;

            font-weight:
                700;

            margin-top:
                6px;

            margin-bottom:
                4px;
        }


        .section-description {

            color:
                #71849c;

            font-size:
                12px;

            margin-bottom:
                14px;
        }


        .gradient-line {

            height:
                4px;

            border-radius:
                999px;

            background:

                linear-gradient(
                    90deg,
                    #007cff,
                    #00a8ff,
                    #7048ff
                );

            margin-bottom:
                16px;
        }


        .profile-avatar {

            width:
                60px;

            height:
                60px;

            border-radius:
                16px;

            display:
                flex;

            align-items:
                center;

            justify-content:
                center;

            font-size:
                26px;

            font-weight:
                bold;

            color:
                white;

            background:

                linear-gradient(
                    135deg,
                    #168cff,
                    #7042ff
                );
        }


        .recommend-card {

            padding:
                14px 16px;

            border-radius:
                13px;

            background:
                #f6faff;

            border-left:
                4px solid
                #0788ff;

            border-top:
                1px solid
                #e0eaf5;

            border-right:
                1px solid
                #e0eaf5;

            border-bottom:
                1px solid
                #e0eaf5;

            margin-bottom:
                8px;

            color:
                #334a66;
        }


        .stButton > button,
        .stDownloadButton > button,
        .stFormSubmitButton > button {

            border-radius:
                9px !important;

            border:
                none !important;

            min-height:
                41px;

            background:

                linear-gradient(
                    135deg,
                    #007cff,
                    #1d8fff
                ) !important;

            color:
                white !important;

            font-weight:
                650 !important;
        }


        div[data-testid="stMetric"] {

            background:
                white;

            border:

                1px solid
                #dce7f2;

            border-radius:
                16px;

            padding:
                18px;
        }


        [data-testid="stDataFrame"] {

            border:
                1px solid
                #dce7f2;

            border-radius:
                14px;

            overflow:
                hidden;
        }


        #MainMenu {
            visibility:
                hidden;
        }


        footer {
            visibility:
                hidden;
        }


        header {
            visibility:
                hidden;
        }

        </style>
        """

    st.markdown(
        css,
        unsafe_allow_html=True
    )


apply_theme()


# ============================================================
# DATA FUNCTIONS
# ============================================================

def prepare_time_columns(df):

    df = df.copy()

    if "Timestamp" in df.columns:

        df["Timestamp"] = (
            pd.to_datetime(
                df["Timestamp"],
                errors="coerce"
            )
        )

        if "Backup_Hour" not in df.columns:

            df["Backup_Hour"] = (
                df["Timestamp"]
                .dt
                .hour
            )

        if "Day_Of_Week" not in df.columns:

            df["Day_Of_Week"] = (
                df["Timestamp"]
                .dt
                .day_name()
            )

        if "Weekend" not in df.columns:

            df["Weekend"] = (
                df["Timestamp"]
                .dt
                .dayofweek
                .isin(
                    [5, 6]
                )
                .astype(int)
            )

    return df


@st.cache_data
def load_default_data():

    if not DEFAULT_DATA.exists():

        return pd.DataFrame()

    return prepare_time_columns(
        pd.read_csv(
            DEFAULT_DATA
        )
    )


@st.cache_resource
def load_model():

    if MODEL_PATH.exists():

        return joblib.load(
            MODEL_PATH
        )

    return None


def load_json(path):

    if not path.exists():

        return {}

    try:

        return json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

    except Exception:

        return {}


def normalize_metrics(
    raw_metrics
):

    normalized = {}

    for name, values in raw_metrics.items():

        if not isinstance(
            values,
            dict
        ):
            continue

        normalized[name] = {

            "accuracy":
                values.get(
                    "accuracy",
                    values.get(
                        "Accuracy",
                        np.nan
                    )
                ),

            "precision":
                values.get(
                    "precision",
                    values.get(
                        "Precision",
                        np.nan
                    )
                ),

            "recall":
                values.get(
                    "recall",
                    values.get(
                        "Recall",
                        np.nan
                    )
                ),

            "f1":
                values.get(
                    "f1",
                    values.get(
                        "f1_score",
                        values.get(
                            "F1-Score",
                            np.nan
                        )
                    )
                ),

            "roc_auc":
                values.get(
                    "roc_auc",
                    values.get(
                        "ROC-AUC",
                        np.nan
                    )
                ),

            "training_time_sec":
                values.get(
                    "training_time_sec",
                    values.get(
                        "Training Time",
                        np.nan
                    )
                ),

            "confusion_matrix":
                values.get(
                    "confusion_matrix",
                    values.get(
                        "Confusion Matrix"
                    )
                ),

            "cv_f1_mean":
                values.get(
                    "cv_f1_mean",
                    values.get(
                        "CV F1"
                    )
                )
        }

    return normalized


# ============================================================
# HELPERS
# ============================================================

def risk_level(
    probability
):

    if probability >= 0.70:
        return "High"

    if probability >= 0.40:
        return "Medium"

    return "Low"


def safe_predict_probability(
    model,
    frame
):

    if hasattr(
        model,
        "predict_proba"
    ):

        probabilities = (
            model.predict_proba(
                frame
            )
        )

        if (
            probabilities.ndim == 2
            and
            probabilities.shape[1] >= 2
        ):

            return probabilities[:, 1]

    predictions = (
        model.predict(
            frame
        )
    )

    return np.asarray(
        predictions,
        dtype=float
    )


def generate_recommendations(
    row,
    probability
):

    recommendations = []

    if probability >= 0.70:

        recommendations.append(
            "Review this backup job before the next scheduled execution."
        )

    elif probability >= 0.40:

        recommendations.append(
            "Monitor this backup job closely during the next execution."
        )


    try:

        if (
            float(
                row[
                    "Storage_Utilization_Pct"
                ]
            )
            >= 90
        ):

            recommendations.append(
                "Review available backup repository capacity."
            )

    except Exception:
        pass


    try:

        if (
            float(
                row[
                    "Throughput_MBps"
                ]
            )
            < 50
        ):

            recommendations.append(
                "Investigate low backup throughput or data-path performance."
            )

    except Exception:
        pass


    try:

        if (
            float(
                row[
                    "CPU_Usage_Pct"
                ]
            )
            >= 85
        ):

            recommendations.append(
                "Review CPU utilisation on the backup processing infrastructure."
            )

    except Exception:
        pass


    try:

        if (
            float(
                row[
                    "Memory_Usage_Pct"
                ]
            )
            >= 88
        ):

            recommendations.append(
                "Review memory utilisation on the backup processing infrastructure."
            )

    except Exception:
        pass


    try:

        if (
            int(
                row[
                    "Concurrent_Jobs"
                ]
            )
            >= 9
        ):

            recommendations.append(
                "Consider reducing the number of concurrent backup jobs."
            )

    except Exception:
        pass


    try:

        if (
            int(
                row[
                    "Retry_Count"
                ]
            )
            >= 1
        ):

            recommendations.append(
                "Review previous retry events for recurring backup issues."
            )

    except Exception:
        pass


    if not recommendations:

        recommendations.append(
            "No significant operational risk indicators were identified."
        )


    return recommendations


def metric_card(
    label,
    value,
    subtitle
):

    st.markdown(

        f"""
        <div class="metric-card">

            <div
                class="metric-label"
            >
                {label}
            </div>

            <div
                class="metric-value"
            >
                {value}
            </div>

            <div
                class="metric-subtitle"
            >
                {subtitle}
            </div>

        </div>
        """,

        unsafe_allow_html=True
    )


def page_title(
    title,
    subtitle
):

    st.markdown(

        f"""
        <div
            class="page-title"
        >
            {title}
        </div>

        <div
            class="page-subtitle"
        >
            {subtitle}
        </div>

        <div
            class="gradient-line"
        ></div>
        """,

        unsafe_allow_html=True
    )


def style_plot(
    fig,
    height=330
):

    dark = (
        st.session_state.theme
        == "dark"
    )

    font_color = (
        "#d6e4f5"
        if dark
        else "#334a66"
    )

    grid = (
        "rgba(255,255,255,.06)"
        if dark
        else
        "rgba(40,70,110,.10)"
    )

    fig.update_layout(

        height=height,

        paper_bgcolor=
            "rgba(0,0,0,0)",

        plot_bgcolor=
            "rgba(0,0,0,0)",

        font=dict(
            color=font_color
        ),

        margin=dict(
            l=15,
            r=15,
            t=25,
            b=15
        ),

        xaxis=dict(
            gridcolor=grid
        ),

        yaxis=dict(
            gridcolor=grid
        )
    )

    return fig


# ============================================================
# LOGIN PAGE
# ============================================================

def login_page():

    left, right = st.columns(
        [1.15, 0.85],
        gap="large"
    )


    with left:

        st.markdown(
            """
            <div
                style="
                    min-height:650px;
                    border-radius:22px;
                    background:
                        radial-gradient(
                            circle at 30% 20%,
                            rgba(103,58,255,.70),
                            transparent 30%
                        ),
                        radial-gradient(
                            circle at 75% 70%,
                            rgba(0,126,255,.65),
                            transparent 35%
                        ),
                        linear-gradient(
                            145deg,
                            #090736,
                            #17075e,
                            #042e65
                        );
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    text-align:center;
                    border:
                        1px solid
                        rgba(255,255,255,.08);
                    box-shadow:
                        0 20px 60px
                        rgba(0,0,0,.30);
                "
            >

                <div>

                    <div
                        style="
                            font-size:12px;
                            letter-spacing:4px;
                            color:#bdcaff;
                        "
                    >
                        ENTERPRISE BACKUP ANALYTICS
                    </div>

                    <div
                        style="
                            font-size:38px;
                            font-weight:760;
                            color:white;
                            margin-top:10px;
                        "
                    >
                        Backup Prediction
                    </div>

                    <div
                        style="
                            font-size:17px;
                            color:#c1d5ff;
                            margin-top:6px;
                        "
                    >
                        Decision Support Dashboard
                    </div>

                    <div
                        style="
                            margin-top:30px;
                            width:80px;
                            height:4px;
                            border-radius:999px;
                            background:
                                linear-gradient(
                                    90deg,
                                    #00a6ff,
                                    #8b48ff
                                );
                            margin-left:auto;
                            margin-right:auto;
                        "
                    >
                    </div>

                </div>

            </div>
            """,

            unsafe_allow_html=True
        )


    with right:

        st.write("")
        st.write("")
        st.write("")

        st.markdown(
            """
            <div
                style="
                    padding:20px 5px;
                "
            >

                <div
                    style="
                        font-size:31px;
                        font-weight:760;
                    "
                >
                    Nice to see you!
                </div>

                <div
                    style="
                        margin-top:6px;
                        opacity:.65;
                        font-size:13px;
                    "
                >
                    Enter your username and password to sign in.
                </div>

            </div>
            """,

            unsafe_allow_html=True
        )


        with st.form(
            "login_form"
        ):

            username = st.text_input(
                "Username",
                placeholder=
                    "Enter username"
            )

            password = st.text_input(
                "Password",
                type="password",
                placeholder=
                    "Enter password"
            )

            submit = (
                st.form_submit_button(
                    "SIGN IN",
                    use_container_width=True
                )
            )


            if submit:

                user = authenticate(
                    username,
                    password
                )

                if user:

                    st.session_state.authenticated = True

                    st.session_state.user = user

                    st.rerun()

                else:

                    st.error(
                        "Incorrect username, password, or account is disabled."
                    )


        st.caption(
            "Accounts are created and managed by the system administrator."
        )


# ============================================================
# AUTH GATE
# ============================================================

if not st.session_state.authenticated:

    login_page()

    st.stop()


# ============================================================
# INITIAL DATA
# ============================================================

if (
    st.session_state.dataset
    is None
):

    st.session_state.dataset = (
        load_default_data()
    )


df = (
    st.session_state.dataset
    .copy()
)

model = load_model()

metrics = normalize_metrics(
    load_json(
        METRICS_PATH
    )
)

metadata = load_json(
    METADATA_PATH
)


# ============================================================
# SIDEBAR
# ============================================================

user = (
    st.session_state.user
)

role = user["role"]


with st.sidebar:

    st.markdown(
        """
        <div
            style="
                padding:
                    18px 8px 28px 8px;
            "
        >

            <div
                style="
                    font-size:12px;
                    font-weight:800;
                    letter-spacing:2.2px;
                "
            >
                BACKUP PREDICT
            </div>

            <div
                style="
                    opacity:.55;
                    font-size:10px;
                    margin-top:4px;
                "
            >
                ENTERPRISE EDITION
            </div>

        </div>
        """,

        unsafe_allow_html=True
    )


    if role == "Admin":

        menu_items = [
            "Dashboard",
            "Dataset",
            "Model Evaluation",
            "Prediction",
            "Batch Prediction",
            "Reports",
            "Profile",
            "User Management"
        ]


    elif role == "Backup Operation":

        menu_items = [
            "Dashboard",
            "Dataset",
            "Model Evaluation",
            "Prediction",
            "Batch Prediction",
            "Reports",
            "Profile"
        ]


    else:

        menu_items = [
            "Dashboard",
            "Prediction",
            "Profile"
        ]


    icon_map = {

        "Dashboard":
            "speedometer2",

        "Dataset":
            "database",

        "Model Evaluation":
            "bar-chart-line",

        "Prediction":
            "activity",

        "Batch Prediction":
            "files",

        "Reports":
            "file-earmark-text",

        "Profile":
            "person",

        "User Management":
            "people"
    }


    selected = option_menu(

        menu_title=None,

        options=
            menu_items,

        icons=[
            icon_map[x]
            for x in menu_items
        ],

        default_index=0,

        styles={

            "container": {

                "padding":
                    "0px",

                "background-color":
                    "transparent"
            },

            "icon": {

                "font-size":
                    "15px"
            },

            "nav-link": {

                "font-size":
                    "13px",

                "font-weight":
                    "600",

                "text-align":
                    "left",

                "margin":
                    "4px 0",

                "padding":
                    "11px 12px",

                "border-radius":
                    "10px"
            },

            "nav-link-selected": {

                "background":
                    "linear-gradient(135deg,#077cff,#1a8dff)",

                "color":
                    "white"
            }
        }
    )


    st.write("")
    st.divider()


    if (
        st.session_state.theme
        == "dark"
    ):

        theme_button = (
            "☀  Day Mode"
        )

    else:

        theme_button = (
            "🌙  Night Mode"
        )


    if st.button(
        theme_button,
        use_container_width=True
    ):

        st.session_state.theme = (
            "light"
            if
            st.session_state.theme
            == "dark"
            else
            "dark"
        )

        st.rerun()


    st.write("")


    st.markdown(

        f"""
        <div
            style="
                padding:12px 4px;
            "
        >

            <div
                style="
                    font-size:13px;
                    font-weight:700;
                "
            >
                {user['name']}
            </div>

            <div
                style="
                    opacity:.60;
                    font-size:11px;
                    margin-top:2px;
                "
            >
                {user['role']}
            </div>

        </div>
        """,

        unsafe_allow_html=True
    )


    if st.button(
        "Log Out",
        use_container_width=True
    ):

        st.session_state.authenticated = False

        st.session_state.user = None

        st.rerun()


# ============================================================
# DASHBOARD
# ============================================================

if selected == "Dashboard":

    page_title(
        "Dashboard",
        "Enterprise backup operational overview and prediction analytics"
    )


    if df.empty:

        st.warning(
            "No dataset is currently loaded."
        )

        st.stop()


    total_jobs = len(df)


    if "Status" in df.columns:

        success_count = int(
            (
                df["Status"]
                .astype(str)
                .str
                .lower()
                == "success"
            ).sum()
        )

        failed_count = int(
            (
                df["Status"]
                .astype(str)
                .str
                .lower()
                == "failed"
            ).sum()
        )

    else:

        success_count = 0
        failed_count = 0


    success_rate = (
        success_count /
        total_jobs *
        100
        if total_jobs
        else 0
    )


    avg_size = (

        df["Backup_Size_GB"]
        .mean()

        if
        "Backup_Size_GB"
        in df.columns

        else 0
    )


    avg_duration = (

        df[
            "Backup_Duration_Min"
        ]
        .mean()

        if
        "Backup_Duration_Min"
        in df.columns

        else 0
    )


    a, b, c, d = (
        st.columns(4)
    )


    with a:

        metric_card(
            "Success Rate",
            f"{success_rate:.1f}%",
            f"{success_count:,} successful jobs"
        )


    with b:

        metric_card(
            "Failed Jobs",
            f"{failed_count:,}",
            f"{total_jobs:,} total records"
        )


    with c:

        metric_card(
            "Average Data Size",
            f"{avg_size:.1f} GB",
            "Mean backup data volume"
        )


    with d:

        metric_card(
            "Average Duration",
            f"{avg_duration:.1f} min",
            "Historical average"
        )


    st.write("")


    left, right = st.columns(
        [1, 1.4]
    )


    with left:

        st.markdown(
            '<div class="section-title">Backup Job Outcomes</div>',
            unsafe_allow_html=True
        )


        if "Status" in df.columns:

            counts = (

                df[
                    "Status"
                ]
                .value_counts()
                .reset_index()
            )

            counts.columns = [
                "Status",
                "Count"
            ]


            donut = go.Figure(

                data=[
                    go.Pie(

                        labels=
                            counts[
                                "Status"
                            ],

                        values=
                            counts[
                                "Count"
                            ],

                        hole=
                            .68
                    )
                ]
            )


            donut.update_layout(

                height=
                    330,

                paper_bgcolor=
                    "rgba(0,0,0,0)",

                font=dict(

                    color=(
                        "#d9e7f9"

                        if
                        st.session_state.theme
                        == "dark"

                        else
                        "#334a66"
                    )
                ),

                margin=dict(
                    l=5,
                    r=5,
                    t=5,
                    b=5
                )
            )


            st.plotly_chart(
                donut,
                use_container_width=True
            )


    with right:

        st.markdown(
            '<div class="section-title">Recent Backup Jobs</div>',
            unsafe_allow_html=True
        )


        preview_columns = [

            x
            for x in [

                "Backup_Job_ID",
                "Timestamp",
                "Backup_Type",
                "Workload_Type",
                "Status"

            ]

            if x in df.columns
        ]


        recent = (
            df[
                preview_columns
            ]
            .tail(10)
        )


        st.dataframe(

            recent,

            use_container_width=True,

            hide_index=True
        )


    st.write("")


    left, right = st.columns(2)


    with left:

        st.markdown(
            '<div class="section-title">Model Performance</div>',
            unsafe_allow_html=True
        )


        if metrics:

            rows = []

            for name, values in metrics.items():

                rows.append({

                    "Model":
                        name,

                    "Accuracy":
                        values[
                            "accuracy"
                        ],

                    "Recall":
                        values[
                            "recall"
                        ],

                    "F1-Score":
                        values[
                            "f1"
                        ]
                })


            metric_df = (
                pd.DataFrame(
                    rows
                )
            )


            st.dataframe(

                metric_df,

                use_container_width=True,

                hide_index=True
            )

        else:

            st.info(
                "No model metrics are available."
            )


    with right:

        st.markdown(
            '<div class="section-title">Key Predictive Features</div>',
            unsafe_allow_html=True
        )


        if IMPORTANCE_PATH.exists():

            importance_df = (
                pd.read_csv(
                    IMPORTANCE_PATH
                )
            )


            if (
                "Feature"
                in importance_df.columns

                and

                "Importance"
                in importance_df.columns
            ):

                top_features = (

                    importance_df
                    .nlargest(
                        8,
                        "Importance"
                    )
                    .sort_values(
                        "Importance"
                    )
                )


                fig = px.bar(

                    top_features,

                    x=
                        "Importance",

                    y=
                        "Feature",

                    orientation=
                        "h"
                )


                st.plotly_chart(

                    style_plot(
                        fig
                    ),

                    use_container_width=True
                )


        else:

            st.info(
                "Feature importance is not available."
            )


# ============================================================
# DATASET
# ============================================================

elif selected == "Dataset":

    page_title(

        "Dataset",

        "Upload, validate and review backup operational data"
    )


    uploaded_file = (
        st.file_uploader(
            "Upload backup CSV",
            type=["csv"]
        )
    )


    if uploaded_file:

        try:

            uploaded_df = (
                prepare_time_columns(
                    pd.read_csv(
                        uploaded_file
                    )
                )
            )


            st.session_state.dataset = (
                uploaded_df
            )

            df = uploaded_df


            st.success(
                "Dataset loaded successfully."
            )


        except Exception as exc:

            st.error(
                f"Could not read CSV: {exc}"
            )


    a, b, c, d = (
        st.columns(4)
    )


    a.metric(
        "Records",
        len(df)
    )


    b.metric(
        "Attributes",
        len(df.columns)
    )


    c.metric(
        "Missing Values",
        int(
            df.isna()
            .sum()
            .sum()
        )
    )


    d.metric(
        "Duplicates",
        int(
            df
            .duplicated()
            .sum()
        )
    )


    st.write("")


    st.markdown(
        '<div class="section-title">Dataset Preview</div>',
        unsafe_allow_html=True
    )


    st.dataframe(

        df.head(100),

        use_container_width=True,

        hide_index=True
    )


    st.download_button(

        "Download Current Dataset",

        data=
            df.to_csv(
                index=False
            )
            .encode(
                "utf-8"
            ),

        file_name=
            "backup_dataset.csv",

        mime=
            "text/csv"
    )


# ============================================================
# MODEL EVALUATION
# ============================================================

elif selected == "Model Evaluation":

    page_title(

        "Model Evaluation",

        "Compare Decision Tree and ensemble-learning model performance"
    )


    if not metrics:

        st.warning(
            "No metrics found. Run train_models.py first."
        )


    else:

        rows = []


        for name, values in metrics.items():

            rows.append({

                "Model":
                    name,

                "Accuracy":
                    values[
                        "accuracy"
                    ],

                "Precision":
                    values[
                        "precision"
                    ],

                "Recall":
                    values[
                        "recall"
                    ],

                "F1-Score":
                    values[
                        "f1"
                    ],

                "ROC-AUC":
                    values[
                        "roc_auc"
                    ],

                "CV F1":
                    values[
                        "cv_f1_mean"
                    ],

                "Training Time":
                    values[
                        "training_time_sec"
                    ]
            })


        results_df = (
            pd.DataFrame(
                rows
            )
        )


        st.dataframe(

            results_df,

            use_container_width=True,

            hide_index=True
        )


        metric_choice = (
            st.selectbox(

                "Comparison Metric",

                [
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1-Score",
                    "ROC-AUC"
                ]
            )
        )


        fig = px.bar(

            results_df,

            x=
                "Model",

            y=
                metric_choice,

            text_auto=
                ".3f"
        )


        st.plotly_chart(

            style_plot(
                fig,
                height=400
            ),

            use_container_width=True
        )


        st.markdown(
            '<div class="section-title">Confusion Matrix</div>',
            unsafe_allow_html=True
        )


        selected_model = (
            st.selectbox(

                "Select Model",

                list(
                    metrics.keys()
                )
            )
        )


        matrix = (
            metrics[
                selected_model
            ]
            .get(
                "confusion_matrix"
            )
        )


        if matrix is not None:

            matrix = (
                np.asarray(
                    matrix
                )
            )


            if matrix.shape == (
                2,
                2
            ):

                heatmap = go.Figure(

                    data=
                        go.Heatmap(

                            z=
                                matrix,

                            x=[
                                "Predicted Success",
                                "Predicted Failed"
                            ],

                            y=[
                                "Actual Success",
                                "Actual Failed"
                            ],

                            text=
                                matrix,

                            texttemplate=
                                "%{text}",

                            colorscale=
                                "Blues"
                        )
                )


                st.plotly_chart(

                    style_plot(
                        heatmap,
                        370
                    ),

                    use_container_width=True
                )


# ============================================================
# PREDICTION
# ============================================================

elif selected == "Prediction":

    page_title(

        "Backup Prediction",

        "Estimate backup-job failure probability from operational conditions"
    )


    if model is None:

        st.error(
            "No trained model was found."
        )

        st.stop()


    left, right = st.columns(2)


    with left:

        backup_type = (
            st.selectbox(
                "Backup Type",
                [
                    "Incremental",
                    "Differential",
                    "Full"
                ]
            )
        )


        workload_type = (
            st.selectbox(
                "Workload Type",
                [
                    "VM",
                    "Database",
                    "File Server",
                    "NAS"
                ]
            )
        )


        backup_size = (
            st.number_input(
                "Backup Size (GB)",
                min_value=1.0,
                value=250.0
            )
        )


        throughput = (
            st.number_input(
                "Throughput (MB/s)",
                min_value=1.0,
                value=100.0
            )
        )


        backup_hour = (
            st.slider(
                "Backup Hour",
                0,
                23,
                22
            )
        )


        day = (
            st.selectbox(
                "Day of Week",

                [
                    "Monday",
                    "Tuesday",
                    "Wednesday",
                    "Thursday",
                    "Friday",
                    "Saturday",
                    "Sunday"
                ]
            )
        )


    with right:

        cpu = (
            st.slider(
                "CPU Usage (%)",
                0,
                100,
                55
            )
        )


        memory = (
            st.slider(
                "Memory Usage (%)",
                0,
                100,
                60
            )
        )


        storage = (
            st.slider(
                "Storage Utilisation (%)",
                0,
                100,
                75
            )
        )


        compression = (
            st.number_input(
                "Compression Ratio",
                min_value=1.0,
                value=1.7
            )
        )


        dedupe = (
            st.number_input(
                "Deduplication Ratio",
                min_value=1.0,
                value=3.0
            )
        )


        concurrent = (
            st.slider(
                "Concurrent Jobs",
                1,
                15,
                5
            )
        )


        retries = (
            st.slider(
                "Retry Count",
                0,
                5,
                0
            )
        )


    weekend = (
        1
        if
        day in [
            "Saturday",
            "Sunday"
        ]
        else
        0
    )


    input_df = (
        pd.DataFrame(
            [
                {

                    "Backup_Type":
                        backup_type,

                    "Workload_Type":
                        workload_type,

                    "Backup_Size_GB":
                        backup_size,

                    "Throughput_MBps":
                        throughput,

                    "CPU_Usage_Pct":
                        cpu,

                    "Memory_Usage_Pct":
                        memory,

                    "Storage_Utilization_Pct":
                        storage,

                    "Compression_Ratio":
                        compression,

                    "Deduplication_Ratio":
                        dedupe,

                    "Concurrent_Jobs":
                        concurrent,

                    "Retry_Count":
                        retries,

                    "Backup_Hour":
                        backup_hour,

                    "Day_Of_Week":
                        day,

                    "Weekend":
                        weekend
                }
            ]
        )
    )


    if st.button(
        "Run Prediction",
        use_container_width=True
    ):

        probability = float(

            safe_predict_probability(

                model,

                input_df

            )[0]
        )


        prediction = int(

            model.predict(
                input_df
            )[0]
        )


        result = (

            "Failed"

            if prediction == 1

            else "Success"
        )


        risk = risk_level(
            probability
        )


        a, b, c = (
            st.columns(3)
        )


        a.metric(
            "Predicted Outcome",
            result
        )


        b.metric(
            "Failure Probability",
            f"{probability * 100:.1f}%"
        )


        c.metric(
            "Risk Level",
            risk
        )


        st.progress(
            probability
        )


        st.write("")


        st.markdown(
            '<div class="section-title">Recommendations</div>',
            unsafe_allow_html=True
        )


        recommendations = (
            generate_recommendations(
                input_df.iloc[0],
                probability
            )
        )


        for item in recommendations:

            st.markdown(

                f"""
                <div
                    class="recommend-card"
                >
                    {item}
                </div>
                """,

                unsafe_allow_html=True
            )


        history = (
            input_df.iloc[0]
            .to_dict()
        )


        history.update({

            "Predicted_Outcome":
                result,

            "Failure_Probability":
                probability,

            "Risk_Level":
                risk,

            "Recommendations":
                " | ".join(
                    recommendations
                )
        })


        st.session_state.prediction_history.append(
            history
        )


# ============================================================
# BATCH PREDICTION
# ============================================================

elif selected == "Batch Prediction":

    page_title(

        "Batch Prediction",

        "Evaluate multiple backup records in a single operation"
    )


    if model is None:

        st.error(
            "No trained model was found."
        )

        st.stop()


    file = (
        st.file_uploader(
            "Upload CSV for batch prediction",
            type=["csv"]
        )
    )


    if file:

        batch_df = (
            prepare_time_columns(
                pd.read_csv(
                    file
                )
            )
        )


        missing = [

            feature

            for feature
            in MODEL_FEATURES

            if feature
            not in batch_df.columns
        ]


        if missing:

            st.error(
                "Missing required prediction features:"
            )

            st.code(
                "\n".join(
                    missing
                )
            )


        else:

            probabilities = (
                safe_predict_probability(
                    model,
                    batch_df[
                        MODEL_FEATURES
                    ]
                )
            )


            predictions = (
                model.predict(
                    batch_df[
                        MODEL_FEATURES
                    ]
                )
            )


            output = (
                batch_df.copy()
            )


            output[
                "Failure_Probability"
            ] = (
                probabilities *
                100
            )


            output[
                "Risk_Level"
            ] = [

                risk_level(
                    float(x)
                )

                for x in probabilities
            ]


            output[
                "Predicted_Outcome"
            ] = np.where(

                np.asarray(
                    predictions
                )
                == 1,

                "Failed",

                "Success"
            )


            st.dataframe(

                output,

                use_container_width=True,

                hide_index=True
            )


            st.download_button(

                "Download Results",

                data=
                    output
                    .to_csv(
                        index=False
                    )
                    .encode(
                        "utf-8"
                    ),

                file_name=
                    "batch_prediction_results.csv",

                mime=
                    "text/csv"
            )


# ============================================================
# REPORTS
# ============================================================

elif selected == "Reports":

    page_title(

        "Reports",

        "Export model results, predictions and dataset information"
    )


    if metrics:

        model_rows = []


        for name, values in metrics.items():

            model_rows.append({

                "Model":
                    name,

                "Accuracy":
                    values[
                        "accuracy"
                    ],

                "Precision":
                    values[
                        "precision"
                    ],

                "Recall":
                    values[
                        "recall"
                    ],

                "F1-Score":
                    values[
                        "f1"
                    ],

                "ROC-AUC":
                    values[
                        "roc_auc"
                    ]
            })


        model_report = (
            pd.DataFrame(
                model_rows
            )
        )


        st.markdown(
            '<div class="section-title">Model Evaluation Results</div>',
            unsafe_allow_html=True
        )


        st.dataframe(

            model_report,

            use_container_width=True,

            hide_index=True
        )


        st.download_button(

            "Download Model Results",

            model_report
            .to_csv(
                index=False
            )
            .encode(
                "utf-8"
            ),

            file_name=
                "model_results.csv",

            mime=
                "text/csv"
        )


    st.write("")


    st.markdown(
        '<div class="section-title">Prediction History</div>',
        unsafe_allow_html=True
    )


    if (
        st.session_state
        .prediction_history
    ):

        history_df = (
            pd.DataFrame(
                st.session_state
                .prediction_history
            )
        )


        st.dataframe(

            history_df,

            use_container_width=True,

            hide_index=True
        )


        st.download_button(

            "Download Prediction History",

            history_df
            .to_csv(
                index=False
            )
            .encode(
                "utf-8"
            ),

            file_name=
                "prediction_history.csv",

            mime=
                "text/csv"
        )


    else:

        st.info(
            "No prediction history is available."
        )


# ============================================================
# PROFILE
# ============================================================

elif selected == "Profile":

    page_title(

        "Profile",

        "Account information and system access level"
    )


    user = (
        st.session_state.user
    )


    st.markdown(

        f"""
        <div
            class="vision-card"
            style="
                margin-bottom:20px;
            "
        >

            <div
                style="
                    display:flex;
                    align-items:center;
                    gap:18px;
                "
            >

                <div
                    class="profile-avatar"
                >
                    {user['name'][0].upper()}
                </div>


                <div>

                    <div
                        style="
                            font-size:22px;
                            font-weight:720;
                        "
                    >
                        {user['name']}
                    </div>


                    <div
                        style="
                            opacity:.60;
                            font-size:12px;
                            margin-top:3px;
                        "
                    >
                        {user['email']}
                    </div>


                    <div
                        style="
                            margin-top:6px;
                            font-size:12px;
                            color:#22a4ff;
                        "
                    >
                        {user['role']}
                    </div>

                </div>

            </div>

        </div>
        """,

        unsafe_allow_html=True
    )


    left, right = (
        st.columns(
            [1, 2]
        )
    )


    with left:

        st.markdown(

            """
            <div
                class="vision-card"
            >

                <div
                    class="section-title"
                >
                    Access
                </div>

                <div
                    style="
                        opacity:.65;
                        font-size:12px;
                        margin-top:8px;
                    "
                >
                    Your available functions are controlled by your assigned role.
                </div>

            </div>
            """,

            unsafe_allow_html=True
        )


    with right:

        st.markdown(

            f"""
            <div
                class="vision-card"
            >

                <div
                    class="section-title"
                >
                    Profile Information
                </div>


                <br>


                <b>
                    Full Name
                </b>

                <div
                    style="
                        opacity:.70;
                        margin-top:4px;
                    "
                >
                    {user['name']}
                </div>


                <br>


                <b>
                    Username
                </b>

                <div
                    style="
                        opacity:.70;
                        margin-top:4px;
                    "
                >
                    {user['username']}
                </div>


                <br>


                <b>
                    Email
                </b>

                <div
                    style="
                        opacity:.70;
                        margin-top:4px;
                    "
                >
                    {user['email']}
                </div>


                <br>


                <b>
                    Assigned Role
                </b>

                <div
                    style="
                        opacity:.70;
                        margin-top:4px;
                    "
                >
                    {user['role']}
                </div>

            </div>
            """,

            unsafe_allow_html=True
        )


# ============================================================
# USER MANAGEMENT
# ============================================================

elif (
    selected
    == "User Management"
):

    if role != "Admin":

        st.error(
            "Administrator access is required."
        )

        st.stop()


    page_title(

        "User Management",

        "Create accounts, assign roles and manage system access"
    )


    tab_users, tab_create = (
        st.tabs(
            [
                "Users",
                "Create User"
            ]
        )
    )


    # ========================================================
    # USER LIST
    # ========================================================

    with tab_users:

        users = (
            load_users()
        )


        user_rows = []


        for username, data in users.items():

            user_rows.append({

                "Username":
                    username,

                "Full Name":
                    data.get(
                        "name",
                        ""
                    ),

                "Email":
                    data.get(
                        "email",
                        ""
                    ),

                "Role":
                    data.get(
                        "role",
                        "User"
                    ),

                "Status":
                    (
                        "Active"

                        if
                        data.get(
                            "enabled",
                            True
                        )

                        else
                        "Disabled"
                    )
            })


        users_df = (
            pd.DataFrame(
                user_rows
            )
        )


        st.dataframe(

            users_df,

            use_container_width=True,

            hide_index=True
        )


        st.write("")


        st.markdown(
            '<div class="section-title">Manage Account</div>',
            unsafe_allow_html=True
        )


        usernames = (
            list(
                users.keys()
            )
        )


        manage_username = (
            st.selectbox(
                "Select User",
                usernames
            )
        )


        account = (
            users[
                manage_username
            ]
        )


        left, right = (
            st.columns(2)
        )


        # ====================================================
        # ROLE
        # ====================================================

        with left:

            roles = [
                "Admin",
                "Backup Operation",
                "User"
            ]


            current_role = (
                account.get(
                    "role",
                    "User"
                )
            )


            role_index = (

                roles.index(
                    current_role
                )

                if
                current_role in roles

                else 2
            )


            new_role = (
                st.selectbox(

                    "Assigned Role",

                    roles,

                    index=
                        role_index
                )
            )


            if st.button(
                "Update Role",
                use_container_width=True
            ):

                ok, message = (
                    update_role(
                        manage_username,
                        new_role
                    )
                )


                if ok:

                    st.success(
                        message
                    )

                    st.rerun()

                else:

                    st.error(
                        message
                    )


        # ====================================================
        # ACCOUNT STATUS
        # ====================================================

        with right:

            enabled = (
                st.toggle(

                    "Account Enabled",

                    value=
                        account.get(
                            "enabled",
                            True
                        )
                )
            )


            if st.button(
                "Update Account Status",
                use_container_width=True
            ):

                ok, message = (
                    set_user_status(
                        manage_username,
                        enabled
                    )
                )


                if ok:

                    st.success(
                        message
                    )

                    st.rerun()

                else:

                    st.error(
                        message
                    )


        st.write("")


        # ====================================================
        # PASSWORD RESET
        # ====================================================

        st.markdown(
            '<div class="section-title">Reset Password</div>',
            unsafe_allow_html=True
        )


        new_password = (
            st.text_input(
                "New Password",
                type="password",
                key="reset_password"
            )
        )


        if st.button(
            "Reset Password"
        ):

            ok, message = (
                reset_password(
                    manage_username,
                    new_password
                )
            )


            if ok:

                st.success(
                    message
                )

            else:

                st.error(
                    message
                )


        st.write("")


        # ====================================================
        # DELETE USER
        # ====================================================

        st.markdown(
            '<div class="section-title">Delete Account</div>',
            unsafe_allow_html=True
        )


        st.warning(
            "Deleting a user permanently removes the account."
        )


        if st.button(
            "Delete User"
        ):

            if (
                manage_username
                ==
                st.session_state
                .user[
                    "username"
                ]
            ):

                st.error(
                    "You cannot delete the account currently in use."
                )


            else:

                ok, message = (
                    delete_user(
                        manage_username
                    )
                )


                if ok:

                    st.success(
                        message
                    )

                    st.rerun()

                else:

                    st.error(
                        message
                    )


    # ========================================================
    # CREATE USER
    # ========================================================

    with tab_create:

        st.markdown(
            '<div class="section-title">Create New User</div>',
            unsafe_allow_html=True
        )


        st.caption(
            "Only administrators can create accounts."
        )


        with st.form(
            "create_user_form"
        ):

            new_username = (
                st.text_input(
                    "Username"
                )
            )


            new_name = (
                st.text_input(
                    "Full Name"
                )
            )


            new_email = (
                st.text_input(
                    "Email"
                )
            )


            new_user_password = (
                st.text_input(
                    "Temporary Password",
                    type="password"
                )
            )


            new_user_role = (
                st.selectbox(

                    "Role",

                    [
                        "User",
                        "Backup Operation",
                        "Admin"
                    ]
                )
            )


            submit_user = (
                st.form_submit_button(
                    "Create User",
                    use_container_width=True
                )
            )


            if submit_user:

                ok, message = (
                    add_user(

                        new_username,

                        new_name,

                        new_email,

                        new_user_password,

                        new_user_role
                    )
                )


                if ok:

                    st.success(
                        message
                    )

                else:

                    st.error(
                        message
                    )