import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, recall_score, precision_score, roc_auc_score, f1_score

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
            return df, "precomputed", None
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
    feat_imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    return out, "auto_scored_from_10k", feat_imp

df, source_mode, feat_imp = load_scored_data()

st.sidebar.header("Control Panel")
threshold = st.sidebar.slider("Fraud Decision Threshold", 0.05, 0.95, 0.50, 0.05)
categories = st.sidebar.multiselect(
    "Merchant Category",
    options=sorted(df["merchant_category"].dropna().unique()),
    default=sorted(df["merchant_category"].dropna().unique()),
)

filtered = df[df["merchant_category"].isin(categories)].copy()
filtered["predicted"] = (filtered["fraud_prob"] >= threshold).astype(int)

recall = recall_score(filtered["is_fraud"], filtered["predicted"], zero_division=0)
precision = precision_score(filtered["is_fraud"], filtered["predicted"], zero_division=0)
f1 = f1_score(filtered["is_fraud"], filtered["predicted"], zero_division=0)
roc_auc = roc_auc_score(filtered["is_fraud"], filtered["fraud_prob"]) if filtered["is_fraud"].nunique() > 1 else 0.0
prevented_amt = filtered[(filtered["is_fraud"] == 1) & (filtered["predicted"] == 1)]["amount"].sum()

cm = confusion_matrix(filtered["is_fraud"], filtered["predicted"], labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

tab_dash, tab_report = st.tabs(["Interactive Dashboard", "Executive Summary Report"])

with tab_dash:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions", f"{len(filtered):,}")
    c2.metric("Fraud Catch Rate (Recall)", f"{recall:.1%}")
    c3.metric("Alert Accuracy (Precision)", f"{precision:.1%}")
    c4.metric("Fraud $ Prevented", f"${prevented_amt:,.2f}")
    st.caption(f"ROC-AUC: {roc_auc:.4f} | F1: {f1:.4f} | Threshold: {threshold:.2f} | Mode: {source_mode}")

    left, right = st.columns(2)
    with left:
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

with tab_report:
    st.header("Executive Summary Report — Credit Card Fraud Detection System")
    st.markdown(
        f"""
        **Project:** Credit Card Fraud Detection System  
        **Source Data:** `credit_card_fraud_10k.csv` (10,000 transactions; active slice: **{len(filtered):,}** rows)  
        **Purpose:** Provide stakeholders with model performance, risk trade-offs, key fraud drivers, and next steps.

        ---

        ### 1. Executive Overview
        Digital payment fraud directly impacts revenue and customer trust. Using a stratified train/test split and a `RandomForestClassifier` (`class_weight='balanced'`), the active dashboard slice achieves:
        - **ROC-AUC:** `{roc_auc:.4f}`
        - **Fraud Recall (Catch Rate):** `{recall:.1%}` (**{tp}** of **{tp + fn}** actual fraud cases caught at threshold `{threshold:.2f}`)
        - **Alert Precision:** `{precision:.1%}` | **Fraud F1-Score:** `{f1:.4f}`
        - **Estimated Fraud Amount Prevented:** `${prevented_amt:,.2f}`

        ### 2. Data Landscape & Class Imbalance
        - Severe class imbalance means **Accuracy is misleading** (a naive "all Normal" model can look accurate while catching zero fraud).
        - `transaction_id` is excluded to prevent memorization/overfitting; `merchant_category` is one-hot encoded.
        - Evaluation prioritizes **Recall**, **Precision**, **F1-Score**, and **ROC-AUC**.

        ### 3. Methodology & Leakage Controls
        - **Stratified Splitting:** Preserves fraud proportions across train/test splits and keeps test data isolated until evaluation.
        - **Hyperparameter Search:** `RandomizedSearchCV` with `StratifiedKFold` and `scoring='f1'` balances search breadth against runtime.

        ### 4. Confusion Matrix Breakdown (Current Threshold: `{threshold:.2f}`)
        | Outcome | Count | Business Meaning |
        | :--- | :---: | :--- |
        | **True Negative (TN)** | {tn:,} | Normal transactions cleared without friction |
        | **True Positive (TP)** | {tp:,} | Fraudulent transactions caught |
        | **False Positive (FP)** | {fp:,} | Normal transactions flagged (handle via OTP/step-up auth) |
        | **False Negative (FN)** | {fn:,} | Fraudulent transactions missed (direct loss exposure) |

        ### 5. Key Fraud Drivers
        - **Device trust score** (`device_trust_score`): Low-trust devices carry elevated risk.
        - **Transaction hour** (`transaction_hour`): Off-hours activity warrants closer scrutiny.
        - **Foreign transaction** (`foreign_transaction`) & **Location mismatch** (`location_mismatch`): Cross-border or geo anomalies signal risk.
        - **24h velocity & amount** (`velocity_last_24h`, `amount`): High-frequency or unusually large transfers amplify exposure.

        ### 6. Strategic Action Plan
        1. **Threshold Tuning:** Lower the cutoff (e.g., `0.30`) when reducing missed fraud (FN) outweighs review volume (FP).
        2. **SMOTE / Resampling:** Test minority oversampling strictly inside cross-validation training folds.
        3. **Gradient Boosting Benchmarks:** Compare against `XGBoost` or `LightGBM`.
        4. **Cost-Sensitive Learning:** Weight errors using actual chargeback vs. verification costs.
        """
    )

    if feat_imp is not None:
        st.subheader("Model Feature Importance (Auto-Scored Run)")
        fig_fi = px.bar(
            feat_imp.head(10).sort_values(ascending=True),
            orientation="h",
            labels={"value": "Importance", "index": "Feature"},
            title="Top Features Driving Fraud Predictions",
        )
        st.plotly_chart(fig_fi, use_container_width=True)
