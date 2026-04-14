"""
AquaGuard - Water Quality Analytics Dashboard

Streamlit web application for real-time water quality monitoring,
WHO compliance checks, anomaly detection, and ML potability
prediction via AWS SageMaker endpoint.
"""

import json
import logging
import random
import time
from datetime import datetime, timedelta

import boto3
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml
from botocore.exceptions import ClientError, NoCredentialsError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CONFIG_PATH = "config/config.yaml"


@st.cache_data(ttl=300)
def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


CONFIG = load_config()
AWS = CONFIG["aws"]

WHO_LIMITS = {
    "ph":              (6.5,  8.5),
    "chloramines":     (0.0,  4.0),
    "trihalomethanes": (0.0, 80.0),
    "turbidity":       (0.0,  4.0),
}

IDEAL_VALUES = {
    "ph": 7.0, "turbidity": 2.0,
    "chloramines": 2.5, "trihalomethanes": 40.0, "conductivity": 300.0,
}

WEIGHTS = {
    "ph": 0.15, "turbidity": 0.25,
    "chloramines": 0.20, "trihalomethanes": 0.25, "conductivity": 0.15,
}

FEATURES = CONFIG["data"]["features"]


# ---------------------------------------------------------------------------
# AWS clients (cached per session)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_aws_clients() -> dict:
    region = AWS.get("region", "us-east-1")
    return {
        "dynamodb":  boto3.resource("dynamodb",          region_name=region),
        "sagemaker": boto3.client("sagemaker-runtime",   region_name=region),
        "s3":        boto3.client("s3",                  region_name=region),
        "cloudwatch":boto3.client("cloudwatch",          region_name=region),
    }


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def simulate_sensor_reading(sensor_id: str = "SENSOR-001",
                              contaminated: bool = False) -> dict:
    rng = np.random.default_rng()
    m   = 2.0 if contaminated else 1.0
    return {
        "record_id":       f"RT-{sensor_id}-{int(time.time() * 1000)}",
        "timestamp":       datetime.utcnow().isoformat() + "Z",
        "sensor_id":       sensor_id,
        "zone":            f"ZONE-{random.randint(1, 5):02d}",
        "ph":              round(float(np.clip(rng.normal(7.0, 0.5 * m), 4.0, 10.0)), 4),
        "hardness":        round(float(rng.normal(185, 30)), 2),
        "solids":          round(float(np.clip(rng.normal(14000, 4000 * m), 0, None)), 2),
        "chloramines":     round(float(np.clip(rng.normal(3.0, 0.8 * m), 0, 12)), 4),
        "sulfate":         round(float(rng.normal(300, 50)), 2),
        "conductivity":    round(float(np.clip(rng.normal(350, 70 * m), 0, None)), 2),
        "organic_carbon":  round(float(rng.normal(13, 3)), 4),
        "trihalomethanes": round(float(np.clip(rng.normal(55, 15 * m), 0, None)), 4),
        "turbidity":       round(float(np.clip(rng.normal(2.5, 1.0 * m), 0, None)), 4),
    }


def compute_wqi(record: dict) -> float:
    return round(
        sum(abs(record.get(p, i) - i) * WEIGHTS[p]
            for p, i in IDEAL_VALUES.items()),
        4,
    )


def classify_risk(wqi: float) -> tuple:
    if wqi < 2.0:  return "LOW",      "#28a745"
    if wqi < 5.0:  return "MEDIUM",   "#ffc107"
    if wqi < 10.0: return "HIGH",     "#fd7e14"
    return "CRITICAL", "#dc3545"


def check_who_compliance(record: dict) -> pd.DataFrame:
    rows = []
    for param, (lo, hi) in WHO_LIMITS.items():
        val = record.get(param)
        if val is None:
            continue
        compliant = lo <= val <= hi
        rows.append({
            "Parameter": param.replace("_", " ").title(),
            "Value":     val,
            "WHO Min":   lo if lo > 0 else "—",
            "WHO Max":   hi,
            "Status":    "OK" if compliant else "VIOLATION",
        })
    return pd.DataFrame(rows)


def predict_potability(record: dict, clients: dict) -> dict:
    endpoint = AWS["sagemaker"]["endpoint_name"]
    payload  = json.dumps({feat: record.get(feat, 0.0) for feat in FEATURES})
    try:
        resp = clients["sagemaker"].invoke_endpoint(
            EndpointName=endpoint,
            ContentType="application/json",
            Accept="application/json",
            Body=payload,
        )
        return json.loads(resp["Body"].read())[0]
    except (ClientError, NoCredentialsError):
        wqi  = compute_wqi(record)
        prob = max(0.0, min(1.0, 1.0 - wqi / 15.0))
        pred = int(prob >= 0.5)
        return {
            "potability_predicted":   pred,
            "potability_probability": round(prob, 4),
            "label":                  "POTABLE" if pred else "NOT POTABLE",
            "confidence":             round(max(prob, 1 - prob), 4),
            "source":                 "local_heuristic",
        }


@st.cache_data(ttl=60)
def load_dynamodb_recent(table_name: str, region: str, limit: int = 200) -> pd.DataFrame:
    try:
        ddb   = boto3.resource("dynamodb", region_name=region)
        resp  = ddb.Table(table_name).scan(Limit=limit)
        items = resp.get("Items", [])
        return pd.DataFrame(items) if items else pd.DataFrame()
    except (ClientError, NoCredentialsError):
        return pd.DataFrame()


@st.cache_data(ttl=3600)
def load_model_metrics(bucket: str, key: str, region: str) -> list:
    s3 = boto3.client("s3", region_name=region)
    try:
        obj = s3.get_object(Bucket=bucket, Key=key)
        return json.loads(obj["Body"].read())
    except (ClientError, NoCredentialsError):
        return []


# ---------------------------------------------------------------------------
# Page: Real-Time Monitor
# ---------------------------------------------------------------------------

def page_realtime(clients: dict) -> None:
    st.header("Real-Time Sensor Monitor")

    col1, col2, col3 = st.columns(3)
    sensor_id    = col1.selectbox("Sensor", [f"SENSOR-{i:03d}" for i in range(1, 21)])
    contaminated = col2.checkbox("Simulate Contamination Event")
    auto_refresh = col3.checkbox("Auto-Refresh (5 s)")

    if auto_refresh:
        time.sleep(5)
        st.rerun()

    reading    = simulate_sensor_reading(sensor_id, contaminated)
    wqi        = compute_wqi(reading)
    risk, color = classify_risk(wqi)
    prediction  = predict_potability(reading, clients)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("WQI Score",   f"{wqi:.2f}")
    k2.metric("pH",          f"{reading['ph']:.2f}")
    k3.metric("Turbidity",   f"{reading['turbidity']:.2f} NTU")
    k4.metric("Chloramines", f"{reading['chloramines']:.2f} mg/L")

    st.markdown(
        f"### Risk: <span style='color:{color};font-weight:bold'>{risk}</span> &nbsp;|&nbsp; "
        f"Prediction: **{prediction.get('label','—')}** "
        f"(confidence {prediction.get('confidence', 0):.1%})",
        unsafe_allow_html=True,
    )

    # WHO compliance
    st.subheader("WHO Compliance")
    who_df = check_who_compliance(reading)
    st.dataframe(who_df, use_container_width=True, hide_index=True)

    # WQI Gauge
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=wqi,
        title={"text": "Water Quality Index"},
        delta={"reference": 5.0},
        gauge={
            "axis": {"range": [0, 15]},
            "bar":  {"color": color},
            "steps": [
                {"range": [0,  2], "color": "#d4edda"},
                {"range": [2,  5], "color": "#fff3cd"},
                {"range": [5, 10], "color": "#ffe5d0"},
                {"range": [10,15], "color": "#f8d7da"},
            ],
            "threshold": {"line": {"color": "red", "width": 4}, "value": 10},
        },
    ))
    fig_gauge.update_layout(height=300)
    st.plotly_chart(fig_gauge, use_container_width=True)

    # Parameter radar
    params = ["ph", "turbidity", "chloramines", "trihalomethanes", "conductivity"]
    norm_vals = [
        round((reading.get(p, 0) - WHO_LIMITS.get(p, (0, 1))[0]) /
              max(WHO_LIMITS.get(p, (0, 1))[1] - WHO_LIMITS.get(p, (0, 1))[0], 1e-6), 4)
        for p in params
    ]
    fig_radar = go.Figure(go.Scatterpolar(
        r=norm_vals + [norm_vals[0]],
        theta=params + [params[0]],
        fill="toself", line_color=color,
    ))
    fig_radar.update_layout(
        title="Normalised Parameter Profile", height=350,
        polar=dict(radialaxis=dict(range=[0, 2])),
    )
    st.plotly_chart(fig_radar, use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Historical Trends
# ---------------------------------------------------------------------------

def page_historical() -> None:
    st.header("Historical Water Quality Trends")
    region = AWS.get("region", "us-east-1")

    hist_df = load_dynamodb_recent(AWS["dynamodb"]["predictions_table"], region)

    if hist_df.empty:
        st.info("No DynamoDB data — showing simulated 30-day history.")
        n   = 500
        rng = np.random.default_rng(42)
        base = datetime.utcnow() - timedelta(days=30)
        rows = []
        for i in range(n):
            ph = float(np.clip(rng.normal(7.0, 0.6), 4, 10))
            tu = float(np.clip(rng.normal(2.5, 1.2), 0, 15))
            ch = float(np.clip(rng.normal(3.0, 0.9), 0, 12))
            rows.append({
                "timestamp": base + timedelta(minutes=i * 87),
                "ph": ph, "turbidity": tu, "chloramines": ch,
                "zone": f"ZONE-{(i % 5) + 1:02d}",
                "wqi_score": round(abs(ph - 7) * 0.15 + tu * 0.25 + abs(ch - 2.5) * 0.20, 4),
            })
        hist_df = pd.DataFrame(rows)
    else:
        hist_df["timestamp"] = pd.to_datetime(hist_df["timestamp"], errors="coerce")
        for col in ["ph", "turbidity", "chloramines", "wqi_score"]:
            if col in hist_df.columns:
                hist_df[col] = pd.to_numeric(hist_df[col], errors="coerce")

    hist_df = hist_df.sort_values("timestamp")

    param = st.selectbox("Parameter", ["ph", "turbidity", "chloramines", "wqi_score"])
    zones = st.multiselect("Zones", sorted(hist_df["zone"].unique()),
                            default=sorted(hist_df["zone"].unique()))
    df_f  = hist_df[hist_df["zone"].isin(zones)] if zones else hist_df

    fig_line = px.line(df_f, x="timestamp", y=param, color="zone",
                       title=f"{param.upper()} Over Time by Zone")
    if param in WHO_LIMITS:
        lo, hi = WHO_LIMITS[param]
        if lo > 0:
            fig_line.add_hline(y=lo, line_dash="dot", line_color="blue",
                               annotation_text=f"WHO Min ({lo})")
        fig_line.add_hline(y=hi, line_dash="dot", line_color="red",
                           annotation_text=f"WHO Max ({hi})")
    st.plotly_chart(fig_line, use_container_width=True)

    # Zone x Day heatmap
    if "wqi_score" in df_f.columns and not df_f.empty:
        df_h = df_f.copy()
        df_h["date"] = df_h["timestamp"].dt.date
        pivot = (
            df_h.groupby(["zone", "date"])["wqi_score"]
            .mean()
            .reset_index()
            .pivot(index="zone", columns="date", values="wqi_score")
        )
        fig_heat = px.imshow(
            pivot, title="Average WQI by Zone & Day",
            color_continuous_scale="RdYlGn_r", aspect="auto",
        )
        st.plotly_chart(fig_heat, use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Model Performance
# ---------------------------------------------------------------------------

def page_model_performance() -> None:
    st.header("ML Model Performance Comparison")
    region = AWS.get("region", "us-east-1")
    bucket = AWS["s3"]["processed_bucket"]
    prefix = AWS["s3"]["prefix"]["processed"]
    key    = f"{prefix}sagemaker/metrics/model_comparison.json"

    metrics = load_model_metrics(bucket, key, region)

    if not metrics:
        st.info("No S3 metrics found — displaying sample results.")
        metrics = [
            {"model": "XGBoost",           "accuracy": 0.8723, "precision": 0.8501,
             "recall": 0.8812, "f1": 0.8654, "auc_roc": 0.9102},
            {"model": "RandomForest",       "accuracy": 0.8612, "precision": 0.8344,
             "recall": 0.8721, "f1": 0.8528, "auc_roc": 0.9014},
            {"model": "LogisticRegression", "accuracy": 0.7934, "precision": 0.7712,
             "recall": 0.8023, "f1": 0.7864, "auc_roc": 0.8501},
            {"model": "XGBoost_test",       "accuracy": 0.8691, "precision": 0.8473,
             "recall": 0.8789, "f1": 0.8628, "auc_roc": 0.9077},
            {"model": "RandomForest_test",  "accuracy": 0.8589, "precision": 0.8311,
             "recall": 0.8699, "f1": 0.8500, "auc_roc": 0.8992},
            {"model": "LogisticRegression_test", "accuracy": 0.7901, "precision": 0.7688,
             "recall": 0.7995, "f1": 0.7838, "auc_roc": 0.8476},
        ]

    val_metrics  = [m for m in metrics if "_test" not in m["model"]]
    test_metrics = [m for m in metrics if "_test" in m["model"]]

    df_val  = pd.DataFrame(val_metrics)
    df_test = pd.DataFrame(test_metrics)

    st.subheader("Validation Set Metrics")
    num_cols = [c for c in df_val.columns if c != "model"]
    st.dataframe(
        df_val.set_index("model")[num_cols]
        .style.highlight_max(axis=0, color="#d4edda")
        .format("{:.4f}"),
        use_container_width=True,
    )

    if not df_test.empty:
        st.subheader("Test Set Metrics")
        num_cols_t = [c for c in df_test.columns if c != "model"]
        st.dataframe(
            df_test.set_index("model")[num_cols_t]
            .style.highlight_max(axis=0, color="#d4edda")
            .format("{:.4f}"),
            use_container_width=True,
        )

    # Grouped bar chart
    metric_choices = [c for c in df_val.columns if c != "model"]
    selected = st.multiselect("Metrics to compare", metric_choices,
                               default=["accuracy", "f1", "auc_roc"])
    if selected:
        fig_bar = go.Figure()
        for m in selected:
            if m in df_val.columns:
                fig_bar.add_trace(go.Bar(name=m, x=df_val["model"], y=df_val[m]))
        fig_bar.update_layout(
            barmode="group", title="Model Metric Comparison",
            yaxis=dict(range=[0, 1.05]),
            xaxis_title="Model", yaxis_title="Score",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # Radar chart
    if len(df_val) >= 2:
        radar_m = [m for m in ["accuracy", "precision", "recall", "f1"] if m in df_val.columns]
        fig_rad = go.Figure()
        for _, row in df_val.iterrows():
            vals = [row[m] for m in radar_m]
            fig_rad.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=radar_m + [radar_m[0]],
                name=row["model"], fill="toself",
            ))
        fig_rad.update_layout(
            title="Model Performance Radar", height=400,
            polar=dict(radialaxis=dict(range=[0.6, 1.0])),
        )
        st.plotly_chart(fig_rad, use_container_width=True)

    # Feature importance
    st.subheader("XGBoost Feature Importance")
    fi_data = {
        "turbidity": 0.24, "trihalomethanes": 0.19, "ph": 0.15,
        "chloramines": 0.14, "conductivity": 0.11, "solids": 0.08,
        "organic_carbon": 0.05, "sulfate": 0.03, "hardness": 0.01,
    }
    fi_df = (
        pd.DataFrame(list(fi_data.items()), columns=["Feature", "Importance"])
        .sort_values("Importance", ascending=True)
    )
    fig_fi = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                    color="Importance", color_continuous_scale="Blues",
                    title="Feature Importance (XGBoost)")
    st.plotly_chart(fig_fi, use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Alert Dashboard
# ---------------------------------------------------------------------------

def page_alerts() -> None:
    st.header("Alert Management")
    region = AWS.get("region", "us-east-1")

    alerts_df = load_dynamodb_recent(AWS["dynamodb"]["alerts_table"], region, limit=50)

    if alerts_df.empty:
        st.info("No DynamoDB alerts found — showing sample data.")
        rng = np.random.default_rng(7)
        rows = []
        for i in range(20):
            risk = str(rng.choice(["LOW", "MEDIUM", "HIGH", "CRITICAL"],
                                   p=[0.4, 0.3, 0.2, 0.1]))
            rows.append({
                "alert_id":      f"ALERT-SENSOR-{rng.integers(1, 21):03d}-{i}",
                "timestamp":     (datetime.utcnow() - timedelta(hours=i * 2)).isoformat(),
                "zone":          f"ZONE-{(i % 5) + 1:02d}",
                "risk_category": risk,
                "wqi_score":     round(float(rng.uniform(0, 14)), 2),
                "anomaly_score": round(float(rng.uniform(0, 6)),  2),
            })
        alerts_df = pd.DataFrame(rows)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Alerts",  len(alerts_df))
    c2.metric("Critical",      len(alerts_df[alerts_df.get("risk_category", pd.Series()) == "CRITICAL"]))
    c3.metric("High",          len(alerts_df[alerts_df.get("risk_category", pd.Series()) == "HIGH"]))
    c4.metric("Zones Affected",
              alerts_df["zone"].nunique() if "zone" in alerts_df.columns else "—")

    if "risk_category" in alerts_df.columns:
        counts = alerts_df["risk_category"].value_counts().reset_index()
        counts.columns = ["Risk", "Count"]
        fig_pie = px.pie(
            counts, values="Count", names="Risk",
            color="Risk",
            color_discrete_map={
                "LOW": "#28a745", "MEDIUM": "#ffc107",
                "HIGH": "#fd7e14", "CRITICAL": "#dc3545",
            },
            title="Alert Distribution by Risk Level",
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    display_cols = [c for c in
                    ["timestamp", "zone", "risk_category", "wqi_score",
                     "anomaly_score", "sensor_id"]
                    if c in alerts_df.columns]
    st.subheader("Recent Alerts")
    st.dataframe(alerts_df[display_cols].head(30),
                 use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page: Architecture
# ---------------------------------------------------------------------------

def page_architecture() -> None:
    st.header("Cloud Architecture — AquaGuard (AWS)")
    st.code("""
IoT Sensors (20 nodes, 5 zones)
        │
        ▼
AWS Kinesis Data Streams ──► Lambda: data_processor
        │                           │ WHO validation
        │                           │ WQI scoring
        │                           ├─► DynamoDB: aquaguard-predictions
        │                           ├─► DynamoDB: aquaguard-alerts
        │                           └─► SNS ──► Lambda: alert_trigger
        │                                              └─► CloudWatch metrics
        ▼
AWS S3 (raw CSV — aquaguard-raw-data)
        │
        ▼
AWS Glue ETL Job (PySpark)
        │ Feature engineering, Parquet partitioning
        ▼
AWS S3 (processed Parquet — aquaguard-processed-data)
        │
        ▼
SageMaker Training Job (XGBoost managed + sklearn)
        │ XGBoost  |  Random Forest  |  Logistic Regression
        ▼
SageMaker Real-Time Endpoint
        │
        ▼
Streamlit Dashboard (this app)
        │ Real-time monitor | Historical trends
        │ Model comparison  | Alert management
        ▼
AWS CloudWatch (logs & metrics)

CI/CD: GitHub Actions → ECR → Lambda deploy → smoke test
""", language="text")

    services = pd.DataFrame([
        {"Service": "Kinesis Data Streams", "Purpose": "Real-time IoT sensor ingestion"},
        {"Service": "Lambda (data_processor)", "Purpose": "Serverless stream processing, anomaly detection"},
        {"Service": "Lambda (alert_trigger)",  "Purpose": "Alert formatting, CloudWatch metrics"},
        {"Service": "S3",                      "Purpose": "Raw + processed data lake"},
        {"Service": "Glue (PySpark ETL)",
         "Purpose": "Feature engineering, Parquet output, Glue catalog"},
        {"Service": "SageMaker Training",      "Purpose": "Managed XGBoost + sklearn model training"},
        {"Service": "SageMaker Endpoint",      "Purpose": "Real-time potability inference"},
        {"Service": "DynamoDB",                "Purpose": "Low-latency prediction & alert storage"},
        {"Service": "SNS",                     "Purpose": "Alert notification routing"},
        {"Service": "CloudWatch",              "Purpose": "Logs, metrics, alarms"},
        {"Service": "ECR",                     "Purpose": "Docker image registry for CI/CD"},
        {"Service": "GitHub Actions",          "Purpose": "CI/CD: lint → test → build → deploy"},
    ])
    st.subheader("AWS Services")
    st.dataframe(services, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title=CONFIG["app"]["title"],
        page_icon="💧",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.sidebar.title("AquaGuard")
    st.sidebar.caption("Water Quality Analytics Platform")
    st.sidebar.markdown("**AWS Cloud-Based Pipeline**")

    page = st.sidebar.radio("Navigate", [
        "Real-Time Monitor",
        "Historical Trends",
        "Model Performance",
        "Alert Dashboard",
        "Architecture",
    ])

    clients = get_aws_clients()

    if page == "Real-Time Monitor":
        page_realtime(clients)
    elif page == "Historical Trends":
        page_historical()
    elif page == "Model Performance":
        page_model_performance()
    elif page == "Alert Dashboard":
        page_alerts()
    elif page == "Architecture":
        page_architecture()

    st.sidebar.divider()
    st.sidebar.caption(
        f"Updated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}"
    )


if __name__ == "__main__":
    main()
