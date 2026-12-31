import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, recall_score, precision_score, roc_auc_score

st.set_page_config(page_title="Credit Card Fraud Dashboard", layout="wide")
st.title("Credit Card Fraud Detection — Dynamic Dashboard")

@st.cache_data
def load_scored_data():
    prob_candidates = ["fraud_prob", "fraud_probability", "y_proba", "probability", "pred_prob"]

    try:
        df = pd.read_csv("fraud_test_predictions.csv")
        df.columns = [c.strip() for c in df.columns]
        prob_col = next((c for c in prob_candidates if c in df.columns), None)
        if prob_col is not None:
            df["fraud_prob"] = df[prob_col]
            return df, "precomputed"
    except FileNotFoundError:
        pass

    raw = pd.read_csv("credit_card_fraud_10k.csv")
    raw.columns = [c.strip() for c in raw.columns]
    enc = pd.get_dummies(
        raw.drop(columns=["transaction_id"]),
        columns=["merchant_category"],
        drop_first=True,
    )
    X = enc.drop(columns=["is_fraud"])
    y = enc["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=181,
        max_depth=30,
        max_features="sqrt",
        min_samples_split=19,
        min_samples_leaf=7,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    out = raw.loc[X_test.index].copy()
    out["fraud_prob"] = model.predict_proba(X_test)[:, 1]
    return out, "auto_scored_from_10k"

df, source_mode = load_scored_data()

st.sidebar.header("Control Panel")
threshold = st.sidebar.slider("Fraud Decision Threshold", 0.05, 0.95, 0.50, 0.05)
categories = st.sidebar.multiselect(
    "Merchant Category",
    options=sorted(df["merchant_category"].dropna().unique()),
    default=sorted(df["merchant_category"].dropna().unique()),
)

filtered = df[df["merchant_category"].isin(categories)].copy()
filtered["predicted"] = (filtered["fraud_prob"] >= threshold).astype(int)

c1, c2, c3, c4 = st.columns(4)
recall = recall_score(filtered["is_fraud"], filtered["predicted"], zero_division=0)
precision = precision_score(filtered["is_fraud"], filtered["predicted"], zero_division=0)
roc_auc = roc_auc_score(filtered["is_fraud"], filtered["fraud_prob"]) if filtered["is_fraud"].nunique() > 1 else 0.0
prevented_amt = filtered[(filtered["is_fraud"] == 1) & (filtered["predicted"] == 1)]["amount"].sum()

c1.metric("Transactions", f"{len(filtered):,}")
c2.metric("Fraud Catch Rate (Recall)", f"{recall:.1%}")
c3.metric("Alert Accuracy (Precision)", f"{precision:.1%}")
c4.metric("Fraud $ Prevented", f"${prevented_amt:,.2f}")
st.caption(f"ROC-AUC: {roc_auc:.4f} | Threshold: {threshold:.2f} | Mode: {source_mode}")

left, right = st.columns(2)
with left:
    cm = confusion_matrix(filtered["is_fraud"], filtered["predicted"], labels=[0, 1])
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Pred: Normal", "Pred: Fraud"],
            y=["Actual: Normal", "Actual: Fraud"],
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 16},
            showscale=True,
        )
    )
    fig_cm.update_layout(
        title=f"Confusion Matrix (Threshold = {threshold:.2f})",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_cm, use_container_width=True)

with right:
    fig_scatter = px.scatter(
        filtered,
        x="velocity_last_24h",
        y="amount",
        color=filtered["is_fraud"].map({0: "Normal", 1: "Fraud"}),
        hover_data=["device_trust_score", "transaction_hour", "fraud_prob"],
        title="Amount vs. 24h Velocity (Fraud Hotspots)",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

st.subheader("Top High-Risk Transactions")
st.dataframe(filtered.sort_values("fraud_prob", ascending=False).head(20), use_container_width=True)
