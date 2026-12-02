
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier
)
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# 1. PROJECT CONFIGURATION


PROJECT_NAME = "Real-Time Retail Demand & Stockout Intelligence"

DATA_PATH = Path(
    "data/retail_inventory_5000_unique_products.csv"
)

MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)



# 2. LOAD DATASET


def load_dataset():

    print("\n===== DATASET LOADING ====")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully!")
    print("Dataset Shape:", df.shape)
    print("Total Products:", df["product_id"].nunique())

    return df

# 3. DATA VALIDATION

def validate_dataset(df):

    print("\n========== DATA QUALITY VALIDATION ==========")

    required_columns = [
        "product_id",
        "category",
        "unit_price",
        "avg_daily_demand",
        "current_stock",
        "lead_time_days",
        "supplier_reliability",
        "promotion",
        "stockout_risk"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    print("\nMissing Values:")
    print(df[required_columns].isnull().sum())

    print(
        "\nTotal Missing Values:",
        df[required_columns].isnull().sum().sum()
    )

    print("\nDuplicate Rows:", df.duplicated().sum())

    print(
        "Duplicate Product IDs:",
        df["product_id"].duplicated().sum()
    )

    if df[required_columns].isnull().any().any():
        raise ValueError("Missing values found.")

    if df["product_id"].duplicated().any():
        raise ValueError("Duplicate product IDs found.")

    if not set(df["stockout_risk"].unique()).issubset({0, 1}):
        raise ValueError("stockout_risk must contain only 0 and 1.")

    if df["stockout_risk"].nunique() != 2:
        raise ValueError("Both stockout risk classes are required.")

    print("\nData validation completed successfully!")

# 4. EXPLORATORY DATA ANALYSIS

def exploratory_analysis(df):

    print("\n========== EXPLORATORY DATA ANALYSIS ==========")

    print("\nProduct Categories:")
    print(df["category"].value_counts())

    print("\nStatistical Summary:")
    print(df.describe())

    print("\nStockout Risk Distribution:")
    print(df["stockout_risk"].value_counts())

    print("\nStockout Risk Percentage:")
    print(df["stockout_risk"].value_counts(normalize=True) * 100)

    print("\nAverage Daily Demand:")
    print(df["avg_daily_demand"].mean())

    print("\nAverage Current Stock:")
    print(df["current_stock"].mean())

# 5. INVENTORY FEATURE ENGINEERING

def create_inventory_features(df):

    print("\n========== FEATURE ENGINEERING ==========")

    df = df.copy()

    safe_demand = df["avg_daily_demand"].replace(0, np.nan)

    df["days_of_stock"] = (
        df["current_stock"] / safe_demand
    ).fillna(0)

    df["demand_during_lead_time"] = (
        df["avg_daily_demand"] * df["lead_time_days"]
    )

    # Illustrative two-day safety-stock buffer
    df["safety_stock"] = (
        df["avg_daily_demand"] * 2
    )

    df["reorder_point"] = (
        df["demand_during_lead_time"]
        + df["safety_stock"]
    )

    df["recommended_order_quantity"] = (
        df["reorder_point"] - df["current_stock"]
    ).clip(lower=0)

    print("New inventory features created!")

    print(
        df[[
            "product_id",
            "days_of_stock",
            "demand_during_lead_time",
            "safety_stock",
            "reorder_point",
            "recommended_order_quantity"
        ]].head()
    )

    return df


# 6. FEATURE SELECTION

def prepare_features(df):

    print("\n========== FEATURE SELECTION ==========")

    features = [
        "category",
        "unit_price",
        "avg_daily_demand",
        "current_stock",
        "lead_time_days",
        "supplier_reliability",
        "promotion"
    ]

    target = "stockout_risk"

    X = df[features]
    y = df[target].astype(int)

    print("Feature Shape:", X.shape)
    print("Target Shape:", y.shape)

    print("\nSelected Features:")
    print(features)

    return X, y

# 7. TRAIN TEST SPLIT


def split_dataset(X, y):

    print("\n========== TRAIN TEST SPLIT ==========")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Training Features:", X_train.shape)
    print("Testing Features:", X_test.shape)

    print("\nTraining Target Distribution:")
    print(y_train.value_counts())

    print("\nTesting Target Distribution:")
    print(y_test.value_counts())

    return X_train, X_test, y_train, y_test


# ==========================================================
# 8. DATA PREPROCESSING
# ==========================================================

def create_preprocessor():

    categorical_features = ["category"]

    numerical_features = [
        "unit_price",
        "avg_daily_demand",
        "current_stock",
        "lead_time_days",
        "supplier_reliability",
        "promotion"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "category",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "numeric",
                StandardScaler(),
                numerical_features
            )
        ]
    )

    return preprocessor


# ==========================================================
# 9. MACHINE LEARNING MODELS

def get_models():

    models = {

        "Logistic Regression":
            LogisticRegression(max_iter=1000),

        "Decision Tree":
            DecisionTreeClassifier(
                max_depth=8,
                random_state=42
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ),

        "Gradient Boosting":
            GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                random_state=42
            ),

        "Extra Trees":
            ExtraTreesClassifier(
                n_estimators=100,
                random_state=42
            ),

        "KNN":
            KNeighborsClassifier(n_neighbors=7)
    }

    return models


# 10. MODEL TRAINING AND EVALUATION


def train_and_evaluate(
    X_train,
    X_test,
    y_train,
    y_test
):

    print("\n========== MODEL TRAINING ==========")

    models = get_models()

    results = []

    best_model = None
    best_model_name = None
    best_f1 = -1

    for name, algorithm in models.items():

        print("\nTraining:", name)

        pipeline = Pipeline([
            ("preprocessing", create_preprocessor()),
            ("model", algorithm)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        probabilities = pipeline.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test, predictions, zero_division=0
        )

        recall = recall_score(
            y_test, predictions, zero_division=0
        )

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        roc_auc = roc_auc_score(
            y_test, probabilities
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC AUC": roc_auc
        })

        print("Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1 Score:", round(f1, 4))
        print("ROC AUC:", round(roc_auc, 4))

        if f1 > best_f1:

            best_f1 = f1
            best_model = pipeline
            best_model_name = name

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    )

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.to_string(index=False))

    results_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    joblib.dump(
        best_model,
        MODEL_DIR / "best_stockout_model.pkl"
    )

    print("\nBest Model:", best_model_name)
    print("Best F1 Score:", round(best_f1, 4))

    return (
        best_model,
        best_model_name,
        X_test,
        y_test,
        results_df
    )


# ==========================================================
# 11. BEST MODEL EVALUATION
# ==========================================================

def generate_model_report(
    best_model,
    best_model_name,
    X_test,
    y_test
):

    print("\n========== BEST MODEL REPORT ==========")

    predictions = best_model.predict(X_test)

    print("Best Model:", best_model_name)

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

# 12. INVENTORY RECOMMENDATIONS


def generate_recommendations(df):

    print("\n========== INVENTORY RECOMMENDATIONS ==========")

    result = df.copy()

    result["reorder_recommendation"] = np.where(
        result["recommended_order_quantity"] > 0,
        "Reorder Needed",
        "No Reorder Needed"
    )

    print("\nReorder Summary:")
    print(result["reorder_recommendation"].value_counts())

    print("\nProducts Requiring Reorder:")

    print(
        result.loc[
            result["reorder_recommendation"] == "Reorder Needed",
            [
                "product_id",
                "category",
                "current_stock",
                "reorder_point",
                "recommended_order_quantity"
            ]
        ].head(10)
    )

    result.to_csv(
        REPORT_DIR / "inventory_recommendations.csv",
        index=False
    )

    return result


# ==========================================================
# 13. DATA VISUALIZATION
# ==========================================================

def generate_graphs(
    df,
    results_df,
    best_model,
    X_test,
    y_test
):

    print("\n========== GENERATING GRAPHS ==========")

    # Graph 1: Stockout Risk Distribution

    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="stockout_risk"
    )

    plt.title("Stockout Risk Distribution")
    plt.xlabel("Stockout Risk (0 = Low, 1 = High)")
    plt.ylabel("Number of Products")
    plt.tight_layout()

    plt.savefig(REPORT_DIR / "stockout_distribution.png")

    plt.close()


    # Graph 2: Product Category Distribution

    plt.figure(figsize=(9, 5))

    sns.countplot(
        data=df,
        y="category",
        order=df["category"].value_counts().index
    )

    plt.title("Product Category Distribution")
    plt.xlabel("Number of Products")
    plt.ylabel("Product Category")
    plt.tight_layout()

    plt.savefig(REPORT_DIR / "category_distribution.png")
    
    plt.close()


    # Graph 3: Demand Distribution

    plt.figure(figsize=(8, 5))

    sns.histplot(
        data=df,
        x="avg_daily_demand",
        bins=30,
        kde=True
    )

    plt.title("Average Daily Demand Distribution")
    plt.xlabel("Average Daily Demand")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig(REPORT_DIR / "demand_distribution.png")
    
    plt.close()


    # Graph 4: Current Stock Distribution

    plt.figure(figsize=(8, 5))

    sns.histplot(
        data=df,
        x="current_stock",
        bins=30,
        kde=True
    )

    plt.title("Current Inventory Stock Distribution")
    plt.xlabel("Current Stock")
    plt.ylabel("Number of Products")
    plt.tight_layout()

    plt.savefig(REPORT_DIR / "stock_distribution.png")
    
    plt.close()


    # Graph 5: Model Accuracy Comparison

    plt.figure(figsize=(10, 5))

    sns.barplot(
        data=results_df,
        x="Model",
        y="Accuracy"
    )

    plt.title("Machine Learning Model Accuracy")
    plt.xlabel("Models")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(REPORT_DIR / "model_accuracy.png")
    
    plt.close()


    # Graph 6: Precision, Recall and F1 Score

    metric_data = results_df.melt(
        id_vars="Model",
        value_vars=["Precision", "Recall", "F1 Score"],
        var_name="Metric",
        value_name="Score"
    )

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=metric_data,
        x="Model",
        y="Score",
        hue="Metric"
    )

    plt.title("Model Performance Comparison")
    plt.xlabel("Models")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(REPORT_DIR / "model_performance.png")
    
    plt.close()


    # Graph 7: Confusion Matrix

    predictions = best_model.predict(X_test)

    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low Risk", "High Risk"],
        yticklabels=["Low Risk", "High Risk"]
    )

    plt.title("Best Model Confusion Matrix")
    plt.xlabel("Predicted Risk")
    plt.ylabel("Actual Risk")
    plt.tight_layout()

    plt.savefig(REPORT_DIR / "confusion_matrix.png")
    
    plt.close()


    # Graph 8: Feature Importance

    model = best_model.named_steps["model"]

    if hasattr(model, "feature_importances_"):

        preprocessor = best_model.named_steps["preprocessing"]

        feature_names = preprocessor.get_feature_names_out()

        importance = model.feature_importances_

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        ).head(10)

        plt.figure(figsize=(9, 6))

        sns.barplot(
            data=importance_df,
            x="Importance",
            y="Feature"
        )

        plt.title("Top 10 Important Features")
        plt.xlabel("Importance")
        plt.ylabel("Features")
        plt.tight_layout()

        plt.savefig(REPORT_DIR / "feature_importance.png")
       
        plt.close()

        importance_df.to_csv(
            REPORT_DIR / "feature_importance.csv",
            index=False
        )

    else:
        print("Feature importance is not available for this model.")

    print("\nAll available graphs generated successfully!")


# ==========================================================
# 14. MAIN FUNCTION
# ==========================================================

def main():

    print("\n" + "=" * 65)
    print(PROJECT_NAME)
    print("=" * 65)

    # Load dataset
    df = load_dataset()

    # Validate dataset
    validate_dataset(df)

    # Exploratory analysis
    exploratory_analysis(df)

    # Feature engineering
    df = create_inventory_features(df)

    # Feature selection
    X, y = prepare_features(df)

    # Train-test split
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    # Train machine learning models
    (
        best_model,
        best_name,
        X_test,
        y_test,
        results_df
    ) = train_and_evaluate(
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Model evaluation
    generate_model_report(
        best_model,
        best_name,
        X_test,
        y_test
    )

    # Inventory recommendations
    recommendation_df = generate_recommendations(df)

    # Save engineered inventory data
    recommendation_df.to_csv(
        REPORT_DIR / "complete_inventory_analysis.csv",
        index=False
    )

    # Generate graphs
    generate_graphs(
        df,
        results_df,
        best_model,
        X_test,
        y_test
    )

    print("\n" + "=" * 65)
    print("PROJECT EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 65)


# ==========================================================
# 15. PROGRAM EXECUTION
# ==========================================================

if __name__ == "__main__":
    main()
