import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Theme (Black / White / Neon Mint / Dark Navy-Slate)
# --------------------------------------------------------------------------
MINT = "#39FF9E"
MINT_DIM = "#1F8F5C"
NAVY = "#111A2E"
NAVY_LIGHT = "#182543"
BG = "#0B0F12"
TEXT = "#F5F7FA"
MUTED = "#8A93A6"
DANGER = "#FF5C7A"

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {BG};
        color: {TEXT};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {NAVY};
        border-right: 1px solid #1E2A47;
    }}
    h1, h2, h3, h4 {{
        color: {TEXT} !important;
        font-weight: 700;
    }}
    p, label, span, div {{
        color: {TEXT};
    }}
    .subtle {{
        color: {MUTED};
    }}
    /* Metric cards */
    div[data-testid="stMetric"] {{
        background-color: {NAVY};
        border: 1px solid #1E2A47;
        border-radius: 14px;
        padding: 18px 20px;
    }}
    div[data-testid="stMetricValue"] {{
        color: {MINT} !important;
    }}
    /* Buttons */
    .stButton > button {{
        background-color: {MINT};
        color: #08110D;
        font-weight: 700;
        border: none;
        border-radius: 10px;
        padding: 0.6em 1.4em;
        transition: 0.2s;
    }}
    .stButton > button:hover {{
        background-color: {MINT_DIM};
        color: {TEXT};
    }}
    /* Sliders */
    div[data-baseweb="slider"] > div > div > div {{
        background: {MINT} !important;
    }}
    /* Card container */
    .app-card {{
        background-color: {NAVY};
        border: 1px solid #1E2A47;
        border-radius: 16px;
        padding: 24px;
    }}
    .result-ok {{
        border-left: 5px solid {MINT};
        background-color: {NAVY_LIGHT};
        padding: 18px 22px;
        border-radius: 10px;
    }}
    .result-alert {{
        border-left: 5px solid {DANGER};
        background-color: {NAVY_LIGHT};
        padding: 18px 22px;
        border-radius: 10px;
    }}
    hr {{
        border-color: #1E2A47;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_TEMPLATE = dict(
    layout=go.Layout(
        paper_bgcolor=NAVY,
        plot_bgcolor=NAVY,
        font=dict(color=TEXT),
        colorway=[MINT, "#5DA9FF", DANGER, "#FFD166"],
        xaxis=dict(gridcolor="#1E2A47"),
        yaxis=dict(gridcolor="#1E2A47"),
    )
)

# --------------------------------------------------------------------------
# Load model
# --------------------------------------------------------------------------
@st.cache_resource
def load_model():
    bundle = joblib.load("model/model.pkl")
    return bundle["model"], bundle["features"], bundle["metrics"]


try:
    model, FEATURES, METRICS = load_model()
    MODEL_LOADED = True
except FileNotFoundError:
    MODEL_LOADED = False

# --------------------------------------------------------------------------
# Sidebar — navigation + inputs
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f"<h2 style='color:{MINT};'>⚙️ Predictive<br>Maintenance</h2>",
        unsafe_allow_html=True,
    )
    st.markdown("<p class='subtle'>LightGBM classifier · sensor-driven</p>", unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio("Navigate", ["🔮 Predict", "📊 Batch Upload", "ℹ️ About the model"])
    st.markdown("---")
    if MODEL_LOADED:
        st.markdown("<p class='subtle'>Model performance (test set)</p>", unsafe_allow_html=True)
        st.metric("ROC-AUC", f"{METRICS['roc_auc']:.3f}")
        st.metric("F1-score", f"{METRICS['f1']:.3f}")
        st.metric("Accuracy", f"{METRICS['accuracy']:.3f}")

# --------------------------------------------------------------------------
# Page: Predict
# --------------------------------------------------------------------------
if page == "🔮 Predict":
    st.title("Machine Maintenance Predictor")
    st.markdown(
        "<p class='subtle'>Enter live sensor readings to check whether a machine "
        "is likely to require maintenance.</p>",
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    if not MODEL_LOADED:
        st.error("model/model.pkl not found. Run `python train_model.py` first.")
    else:
        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            st.markdown("<div class='app-card'>", unsafe_allow_html=True)
            st.subheader("Sensor Readings")
            temperature = st.slider("Temperature (°C)", 0.0, 150.0, 65.0, 0.5)
            vibration = st.slider("Vibration", 0.0, 10.0, 2.5, 0.1)
            humidity = st.slider("Humidity (%)", 0.0, 100.0, 45.0, 0.5)
            pressure = st.slider("Pressure", 0.0, 200.0, 95.0, 0.5)
            remaining_life = st.slider("Predicted Remaining Life (days)", 0, 500, 120, 1)
            st.markdown("</div>", unsafe_allow_html=True)

            predict_clicked = st.button("Run Prediction", use_container_width=True)

        with col2:
            st.markdown("<div class='app-card'>", unsafe_allow_html=True)
            st.subheader("Result")

            if predict_clicked:
                input_df = pd.DataFrame(
                    [[temperature, vibration, humidity, pressure, remaining_life]],
                    columns=FEATURES,
                )
                proba = model.predict_proba(input_df)[0, 1]
                pred = int(proba >= 0.5)

                if pred == 1:
                    st.markdown(
                        f"<div class='result-alert'><h3 style='color:{DANGER};margin:0;'>"
                        f"⚠️ Maintenance Required</h3>"
                        f"<p class='subtle'>Predicted probability: {proba:.1%}</p></div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"<div class='result-ok'><h3 style='color:{MINT};margin:0;'>"
                        f"✅ Machine Healthy</h3>"
                        f"<p class='subtle'>Predicted probability of maintenance: {proba:.1%}</p></div>",
                        unsafe_allow_html=True,
                    )

                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=proba * 100,
                        number={"suffix": "%", "font": {"color": TEXT}},
                        gauge={
                            "axis": {"range": [0, 100], "tickcolor": MUTED},
                            "bar": {"color": MINT if pred == 0 else DANGER},
                            "bgcolor": NAVY,
                            "steps": [
                                {"range": [0, 50], "color": NAVY_LIGHT},
                                {"range": [50, 100], "color": "#241A26"},
                            ],
                        },
                        title={"text": "Maintenance Risk", "font": {"color": TEXT}},
                    )
                )
                fig.update_layout(paper_bgcolor=NAVY, font=dict(color=TEXT), height=280,
                                   margin=dict(l=20, r=20, t=50, b=10))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.markdown(
                    "<p class='subtle'>Set the sensor values and click "
                    "<b>Run Prediction</b> to see the result.</p>",
                    unsafe_allow_html=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)

        # Feature importance
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<div class='app-card'>", unsafe_allow_html=True)
        st.subheader("What drives this model")
        importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=True)
        fig_imp = px.bar(
            importance, x=importance.values, y=importance.index, orientation="h",
            labels={"x": "Importance", "y": ""},
        )
        fig_imp.update_traces(marker_color=MINT)
        fig_imp.update_layout(**PLOTLY_TEMPLATE["layout"], height=320,
                               margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_imp, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Page: Batch Upload
# --------------------------------------------------------------------------
elif page == "📊 Batch Upload":
    st.title("Batch Prediction")
    st.markdown(
        "<p class='subtle'>Upload a CSV with columns: "
        f"<code>{', '.join(FEATURES)}</code></p>",
        unsafe_allow_html=True,
    ) if MODEL_LOADED else None

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded and MODEL_LOADED:
        batch_df = pd.read_csv(uploaded)
        missing = [f for f in FEATURES if f not in batch_df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            proba = model.predict_proba(batch_df[FEATURES])[:, 1]
            batch_df["maintenance_probability"] = proba.round(4)
            batch_df["maintenance_predicted"] = (proba >= 0.5).astype(int)

            st.success(f"Scored {len(batch_df)} rows.")
            st.dataframe(batch_df, use_container_width=True)

            fig = px.histogram(batch_df, x="maintenance_probability", nbins=30)
            fig.update_traces(marker_color=MINT)
            fig.update_layout(**PLOTLY_TEMPLATE["layout"], height=320,
                               title="Distribution of Predicted Maintenance Probability")
            st.plotly_chart(fig, use_container_width=True)

            st.download_button(
                "Download Scored CSV",
                batch_df.to_csv(index=False).encode("utf-8"),
                file_name="scored_predictions.csv",
                mime="text/csv",
            )
    elif not MODEL_LOADED:
        st.error("model/model.pkl not found. Run `python train_model.py` first.")

# --------------------------------------------------------------------------
# Page: About
# --------------------------------------------------------------------------
else:
    st.title("About This Model")
    st.markdown("<div class='app-card'>", unsafe_allow_html=True)
    st.markdown(
        f"""
        This app predicts whether an industrial machine needs maintenance,
        based on a **LightGBM classifier** trained on sensor and machine-condition data.

        **Leakage-safe features used:**
        - Temperature
        - Vibration
        - Humidity
        - Pressure
        - Predicted Remaining Life

        Variables like `machine_status`, `failure_type`, `anomaly_flag`, and `downtime_risk`
        were excluded from the final model because they were found during EDA to
        directly reflect the maintenance decision itself (target leakage).

        The train/test split is **chronological** (first two months train, final month test),
        not random — matching how the model would actually be used in production.
        """
    )
    if MODEL_LOADED:
        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        c1.metric("ROC-AUC", f"{METRICS['roc_auc']:.3f}")
        c2.metric("F1-score", f"{METRICS['f1']:.3f}")
        c3.metric("Accuracy", f"{METRICS['accuracy']:.3f}")
    st.markdown("</div>", unsafe_allow_html=True)
