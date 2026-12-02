
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Retail Intelligence Dashboard",
    page_icon="📦",
    layout="wide"
)


# ==========================================================
# 2. PROJECT CONFIGURATION
# ==========================================================

PROJECT_NAME = "Real-Time Retail Demand & Stockout Intelligence"

DATA_PATH = Path("data/retail_inventory_5000_unique_products.csv")
MODEL_PATH = Path("models/best_stockout_model.pkl")
REPORT_PATH = Path("reports/model_comparison.csv")

REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)


# ==========================================================
# 3. LOAD DATASET AND MODEL
# ==========================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_model_results():
    return pd.read_csv(REPORT_PATH)


# ==========================================================
# 4. MAIN DASHBOARD
# ==========================================================

st.title("📦 Retail Intelligence Dashboard")

st.subheader(PROJECT_NAME)

st.write(
    "Machine Learning Based Retail Inventory "
    "and Stockout Risk Analysis"
)

st.divider()


try:

    df = load_data()
    model = load_model()
    results = load_model_results()

    st.success("Dataset and trained model loaded successfully!")

    # ======================================================
    # 5. DASHBOARD OVERVIEW
    # ======================================================

    st.header("📊 Dashboard Overview")

    total_products = df["product_id"].nunique()

    high_risk_products = int(
        (df["stockout_risk"] == 1).sum()
    )

    low_risk_products = int(
        (df["stockout_risk"] == 0).sum()
    )

    total_categories = df["category"].nunique()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Products", f"{total_products:,}")
    col2.metric("High Risk Products", f"{high_risk_products:,}")
    col3.metric("Low Risk Products", f"{low_risk_products:,}")
    col4.metric("Categories", total_categories)

    st.divider()

    # ======================================================
    # 6. DATASET EXPLORATION
    # ======================================================

    st.header("📁 Dataset Exploration")

    tab1, tab2, tab3 = st.tabs([
        "Dataset",
        "Statistics",
        "Category Analysis"
    ])

    with tab1:

        st.subheader("Retail Inventory Dataset")

        st.dataframe(
            df.head(50),
            use_container_width=True
        )

        st.write("Dataset Shape:", df.shape)

        st.write(
            "Unique Product IDs:",
            df["product_id"].nunique()
        )

    with tab2:

        st.subheader("Statistical Summary")

        st.dataframe(
            df.describe(),
            use_container_width=True
        )

    with tab3:

        st.subheader("Product Category Distribution")

        category_counts = df["category"].value_counts()

        st.bar_chart(category_counts)

        st.dataframe(
            category_counts.rename("Product Count")
        )

    st.divider()

    # ======================================================
    # 7. STOCKOUT RISK DISTRIBUTION
    # ======================================================

    st.header("⚠️ Stockout Risk Analysis")

    risk_counts = df["stockout_risk"].value_counts().sort_index()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Stockout Risk Distribution")

        risk_display = pd.DataFrame({
            "Risk Level": ["Low Risk", "High Risk"],
            "Products": [
                low_risk_products,
                high_risk_products
            ]
        })

        st.bar_chart(
            risk_display.set_index("Risk Level")
        )

    with col2:

        st.subheader("Risk Percentage")

        risk_percentage = (
            df["stockout_risk"].value_counts(normalize=True)
            .sort_index() * 100
        )

        st.dataframe(
            pd.DataFrame({
                "Risk Level": ["Low Risk", "High Risk"],
                "Percentage": [
                    round(risk_percentage.get(0, 0), 2),
                    round(risk_percentage.get(1, 0), 2)
                ]
            }),
            use_container_width=True
        )

    st.divider()

    # ======================================================
    # 8. MACHINE LEARNING MODEL COMPARISON
    # ======================================================

    st.header("🤖 Machine Learning Model Comparison")

    st.dataframe(
        results,
        use_container_width=True
    )

    st.subheader("Model Accuracy Comparison")

    accuracy_chart = results.set_index("Model")[["Accuracy"]]

    st.bar_chart(accuracy_chart)

    st.subheader("Precision, Recall and F1 Score")

    performance_chart = results.set_index("Model")[
        ["Precision", "Recall", "F1 Score"]
    ]

    st.bar_chart(performance_chart)

    best_result = results.sort_values(
        by="F1 Score",
        ascending=False
    ).iloc[0]

    st.info(
        "Best Model: "
        + str(best_result["Model"])
        + " | F1 Score: "
        + str(round(best_result["F1 Score"], 4))
    )

    st.divider()

    # ======================================================
    # 9. MODEL EVALUATION
    # ======================================================

    st.header("🎯 Model Evaluation")

    features = [
        "category",
        "unit_price",
        "avg_daily_demand",
        "current_stock",
        "lead_time_days",
        "supplier_reliability",
        "promotion"
    ]

    X = df[features]
    y = df["stockout_risk"].astype(int)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    c2.metric("Precision", f"{precision * 100:.2f}%")
    c3.metric("Recall", f"{recall * 100:.2f}%")
    c4.metric("F1 Score", f"{f1 * 100:.2f}%")
    c5.metric("ROC-AUC", f"{roc_auc:.4f}")

    # Confusion Matrix

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, predictions)

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low Risk", "High Risk"],
        yticklabels=["Low Risk", "High Risk"],
        ax=ax
    )

    ax.set_xlabel("Predicted Risk")
    ax.set_ylabel("Actual Risk")
    ax.set_title("Stockout Risk Confusion Matrix")

    st.pyplot(fig)
    plt.close(fig)

    # Classification Report

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df,
        use_container_width=True
    )

    st.download_button(
        "Download Evaluation Report",
        report_df.to_csv().encode("utf-8"),
        "model_evaluation_report.csv",
        "text/csv"
    )

    st.divider()

    # ======================================================
    # 10. INTERACTIVE STOCKOUT RISK PREDICTION
    # ======================================================

    st.header("🔮 Interactive Stockout Risk Prediction")

    st.write(
        "Enter product information to predict "
        "the stockout risk using the trained ML model."
    )

    with st.form("stockout_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            category = st.selectbox(
                "Product Category",
                sorted(df["category"].unique())
            )

            unit_price = st.number_input(
                "Unit Price",
                min_value=0.01,
                value=100.0
            )

            avg_daily_demand = st.number_input(
                "Average Daily Demand",
                min_value=0.01,
                value=30.0
            )

            current_stock = st.number_input(
                "Current Stock",
                min_value=0.0,
                value=100.0
            )

        with col2:

            lead_time_days = st.number_input(
                "Supplier Lead Time (Days)",
                min_value=1,
                value=5
            )

            supplier_reliability = st.slider(
                "Supplier Reliability",
                min_value=0.0,
                max_value=1.0,
                value=0.90
            )

            promotion = st.selectbox(
                "Promotion",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        submitted = st.form_submit_button(
            "Predict Stockout Risk"
        )

    if submitted:

        input_data = pd.DataFrame([{
            "category": category,
            "unit_price": unit_price,
            "avg_daily_demand": avg_daily_demand,
            "current_stock": current_stock,
            "lead_time_days": lead_time_days,
            "supplier_reliability": supplier_reliability,
            "promotion": promotion
        }])

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        st.metric(
            "High Stockout Risk Probability",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))

        if prediction == 1:

            st.error("⚠️ HIGH STOCKOUT RISK")

            st.write(
                "The model predicts that this product "
                "has a high stockout risk."
            )

        else:

            st.success("✅ LOW STOCKOUT RISK")

            st.write(
                "The model predicts that this product "
                "has a low stockout risk."
            )

        st.write(
            "Predicted Class:",
            "High Risk" if prediction == 1 else "Low Risk"
        )

        st.dataframe(
            input_data,
            use_container_width=True
        )

    st.divider()

    # ======================================================
    # 11. INVENTORY REORDER RECOMMENDATIONS
    # ======================================================

    st.header("📦 Inventory Reorder Recommendations")

    inventory = df.copy()

    safe_demand = inventory["avg_daily_demand"].replace(
        0, np.nan
    )

    inventory["days_of_stock"] = (
        inventory["current_stock"] / safe_demand
    ).fillna(0)

    inventory["demand_during_lead_time"] = (
        inventory["avg_daily_demand"]
        * inventory["lead_time_days"]
    )

    inventory["safety_stock"] = (
        inventory["avg_daily_demand"] * 2
    )

    inventory["reorder_point"] = (
        inventory["demand_during_lead_time"]
        + inventory["safety_stock"]
    )

    inventory["recommended_order_quantity"] = (
        inventory["reorder_point"]
        - inventory["current_stock"]
    ).clip(lower=0)

    inventory["reorder_recommendation"] = np.where(
        inventory["recommended_order_quantity"] > 0,
        "Reorder Needed",
        "No Reorder Needed"
    )

    reorder_needed = inventory[
        inventory["reorder_recommendation"] == "Reorder Needed"
    ]

    col1, col2 = st.columns(2)

    col1.metric(
        "Products Requiring Reorder",
        len(reorder_needed)
    )

    col2.metric(
        "Products Not Requiring Reorder",
        len(inventory) - len(reorder_needed)
    )

    st.subheader("Products Requiring Reorder")

    st.dataframe(
        reorder_needed[[
            "product_id",
            "category",
            "current_stock",
            "avg_daily_demand",
            "lead_time_days",
            "reorder_point",
            "recommended_order_quantity"
        ]].head(100),
        use_container_width=True
    )

    st.download_button(
        "Download Inventory Recommendations",
        inventory.to_csv(index=False).encode("utf-8"),
        "inventory_recommendations.csv",
        "text/csv"
    )

    st.divider()

    # ======================================================
    # 12. INVENTORY ANALYSIS GRAPHS
    # ======================================================

    st.header("📈 Inventory Analysis")

    graph1, graph2 = st.columns(2)

    with graph1:

        st.subheader("Daily Demand Distribution")

        fig1, ax1 = plt.subplots(figsize=(7, 4))

        sns.histplot(
            data=df,
            x="avg_daily_demand",
            bins=30,
            kde=True,
            ax=ax1
        )

        ax1.set_title("Average Daily Demand")

        st.pyplot(fig1)
        plt.close(fig1)

    with graph2:

        st.subheader("Current Stock Distribution")

        fig2, ax2 = plt.subplots(figsize=(7, 4))

        sns.histplot(
            data=df,
            x="current_stock",
            bins=30,
            kde=True,
            ax=ax2
        )

        ax2.set_title("Current Inventory Stock")

        st.pyplot(fig2)
        plt.close(fig2)

    # ======================================================
    # 13. DOWNLOAD DATASET
    # ======================================================

    st.divider()

    st.header("📥 Download Project Data")

    st.download_button(
        "Download Complete Inventory Dataset",
        df.to_csv(index=False).encode("utf-8"),
        "retail_inventory_dataset.csv",
        "text/csv"
    )

    # ======================================================
    # 14. FOOTER
    # ======================================================

    st.divider()

    st.caption(
        "Real-Time Retail Demand & Stockout Intelligence | "
        "Machine Learning Project"
    )

except FileNotFoundError as error:

    st.error(f"Required file not found: {error}")

except Exception as error:

    st.error(f"An error occurred: {error}")
