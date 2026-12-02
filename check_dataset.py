import pandas as pd
df = pd.read_csv("data/retail_inventory_5000_unique_products.csv")
print("Dataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())
print("\nUnique Product IDs:")
print(df["product_id"].nunique())
print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nDataset Information:")
print(df.info())



print("\nStatistical Summary:")
print(df.describe())

print("\nProduct Category Counts:")
print(df["category"].value_counts())

#Product Category Bar Chart

import matplotlib.pyplot as plt
df["category"].value_counts().plot(kind="bar")

plt.title("Product Category Distribution")
plt.xlabel("Category")
plt.ylabel("Number of Products")

#stock level  distribution histrogram
plt.figure()
plt.hist(df["current_stock"], bins=20)

plt.title("Current Stock Distribution")
plt.xlabel("Current Stock")
plt.ylabel("Number of Products")

# Outlier Detection
print("\nOutlier Detection:")

columns = ["unit_price", "avg_daily_demand", "current_stock"]

for col in columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]

    print(f"{col}: {len(outliers)} outliers")


    
# Correlation Analysis
correlation = df.select_dtypes(include="number").corr()

print("\nCorrelation Matrix:")
print(correlation.round(2))

plt.figure(figsize=(10, 6))
plt.imshow(correlation, cmap="coolwarm")
plt.colorbar()

plt.xticks(range(len(correlation.columns)), correlation.columns, rotation=90)
plt.yticks(range(len(correlation.columns)), correlation.columns)

plt.title("Retail Dataset Correlation")
plt.tight_layout()

plt.show(block=False)
plt.pause(2)
plt.close("all")
# Categorical Data Analysis

print("\nCategorical Columns:")
print(df.select_dtypes(include="object").columns.tolist())
print("\nCategory Values:")
print(df["category"].unique())



# Separate Numerical and Categorical Columns

numerical_columns = df.select_dtypes(include=["int64", "float64"]).columns
categorical_columns = df.select_dtypes(include=["object"]).columns

print("\nNumerical Columns:")
print(numerical_columns.tolist())

print("\nCategorical Columns:")
print(categorical_columns.tolist())


numerical_columns = df.select_dtypes(include=["int64", "float64"]).columns
categorical_columns = df.select_dtypes(include=["object"]).columns

print("\nNumerical Columns:")
print(numerical_columns.tolist())

print("\nCategorical Columns:")
print(categorical_columns.tolist())

# One-Hot Encoding

df_encoded = pd.get_dummies(df, columns=["category"])

print("\nEncoded Dataset:")
print(df_encoded.head())

print("\nEncoded Dataset Shape:")
print(df_encoded.shape)


# Feature Scaling

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

numeric_cols = [
    "unit_price",
    "avg_daily_demand",
    "current_stock",
    "lead_time_days",
    "supplier_reliability",
    "promotion",
    "reorder_level",
    "reorder_quantity"
]

df_encoded[numeric_cols] = scaler.fit_transform(df_encoded[numeric_cols])

print("\nScaled Dataset:")
print(df_encoded.head())



# FEATURE ENGINEERING

# 1. Calculate Days of Stock

df["days_of_stock"] = (
    df["current_stock"] / df["avg_daily_demand"]
)

print("\nDays of Stock:")
print(df[[
    "product_id",
    "current_stock",
    "avg_daily_demand",
    "days_of_stock"
]].head())

print("\nDays of Stock Statistics:")
print(df["days_of_stock"].describe())


# 2. Create Stock Status

def stock_status(days):
    if days < 3:
        return "Low Stock"
    elif days <= 7:
        return "Medium Stock"
    else:
        return "Healthy Stock"


df["stock_status"] = df["days_of_stock"].apply(stock_status)

print("\nStock Status:")
print(df[["product_id", "days_of_stock", "stock_status"]].head())

print("\nStock Status Counts:")
print(df["stock_status"].value_counts())



# 3. Calculate Stock Coverage Risk

def coverage_risk(row):
    if row["days_of_stock"] < row["lead_time_days"]:
        return "High Risk"
    else:
        return "Low Risk"


df["stock_coverage_risk"] = df.apply(coverage_risk, axis=1)

print("\nStock Coverage Risk:")
print(df[[
    "product_id",
    "days_of_stock",
    "lead_time_days",
    "stock_coverage_risk"
]].head())

print("\nStock Coverage Risk Counts:")
print(df["stock_coverage_risk"].value_counts())



# 4. Calculate Demand During Lead Time

df["demand_during_lead_time"] = (
    df["avg_daily_demand"] * df["lead_time_days"]
)

print("\nDemand During Lead Time:")

print(df[[
    "product_id",
    "avg_daily_demand",
    "lead_time_days",
    "demand_during_lead_time"
]].head())

print("\nDemand During Lead Time Statistics:")
print(df["demand_during_lead_time"].describe())



# 5. Calculate Safety Stock

df["safety_stock"] = df["avg_daily_demand"] * 2

print("\nSafety Stock:")

print(df[[
    "product_id",
    "avg_daily_demand",
    "safety_stock"
]].head())

print("\nSafety Stock Statistics:")
print(df["safety_stock"].describe())


# 6. Calculate Reorder Point

df["reorder_point"] = (
    df["demand_during_lead_time"] + df["safety_stock"]
)

print("\nReorder Point:")
print(df[[
    "product_id",
    "demand_during_lead_time",
    "safety_stock",
    "reorder_point"
]].head())

print("\nReorder Point Statistics:")
print(df["reorder_point"].describe())


# 7. Reorder Recommendation

def reorder_recommendation(row):
    if row["current_stock"] <= row["reorder_point"]:
        return "Reorder Needed"
    else:
        return "No Reorder Needed"


df["reorder_recommendation"] = df.apply(
    reorder_recommendation,
    axis=1
)

print("\nReorder Recommendation:")
print(df[[
    "product_id",
    "current_stock",
    "reorder_point",
    "reorder_recommendation"
]].head())

print("\nReorder Recommendation Counts:")
print(df["reorder_recommendation"].value_counts())
# 8. Recommended Order Quantity

df["recommended_order_quantity"] = (
    df["reorder_point"] - df["current_stock"]
).clip(lower=0)

print("\nRecommended Order Quantity:")

print(df[[
    "product_id",
    "current_stock",
    "reorder_point",
    "recommended_order_quantity"
]].head())

print("\nOrder Quantity Statistics:")
print(df["recommended_order_quantity"].describe())

# 9. Inventory Priority

def inventory_priority(row):
    if (
        row["stock_coverage_risk"] == "High Risk"
        and row["reorder_recommendation"] == "Reorder Needed"
    ):
        return "Critical"

    elif row["reorder_recommendation"] == "Reorder Needed":
        return "High"

    else:
        return "Normal"


df["inventory_priority"] = df.apply(
    inventory_priority,
    axis=1
)

print("\nInventory Priority:")
print(df[[
    "product_id",
    "stock_coverage_risk",
    "reorder_recommendation",
    "inventory_priority"
]].head())

print("\nInventory Priority Counts:")
print(df["inventory_priority"].value_counts())


# 9. Inventory Priority

def inventory_priority(row):
    if (
        row["stock_coverage_risk"] == "High Risk"
        and row["reorder_recommendation"] == "Reorder Needed"
    ):
        return "Critical"

    elif row["reorder_recommendation"] == "Reorder Needed":
        return "High"

    else:
        return "Normal"


df["inventory_priority"] = df.apply(
    inventory_priority,
    axis=1
)

print("\nInventory Priority:")
print(df[[
    "product_id",
    "stock_coverage_risk",
    "reorder_recommendation",
    "inventory_priority"
]].head())

print("\nInventory Priority Counts:")
print(df["inventory_priority"].value_counts())


# 10. Final Dataset Check

print("\n========== FINAL DATASET ==========")

print("\nDataset Shape:")
print(df.shape)

print("\nAll Columns:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

# 11. Target Variable Analysis

print("\n========== STOCKOUT RISK ANALYSIS ==========")

print("\nStockout Risk Counts:")
print(df["stockout_risk"].value_counts())

print("\nStockout Risk Percentages:")
print(
    df["stockout_risk"]
    .value_counts(normalize=True) * 100
)

print("\nAverage Values by Stockout Risk:")
print(
    df.groupby("stockout_risk")[
        [
            "current_stock",
            "avg_daily_demand",
            "lead_time_days",
            "reorder_level",
            "reorder_quantity"
        ]
    ].mean()
)

# 12. Compare Input Features with Target

print("\n========== TARGET COMPARISON ==========")

for col in [
    "current_stock",
    "avg_daily_demand",
    "lead_time_days",
    "supplier_reliability",
    "promotion",
    "reorder_level",
    "reorder_quantity"
]:
    print(f"\n{col}:")
    print(df.groupby("stockout_risk")[col].mean())


    # 13. Select Machine Learning Features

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
y = df[target]

print("\nFeature Dataset Shape:", X.shape)
print("Target Dataset Shape:", y.shape)

print("\nSelected Features:")
print(X.head())

print("\nTarget Values:")
print(y.head())


# 14. Encode Categorical Features

X_encoded = pd.get_dummies(
    X,
    columns=["category"],
    dtype=int
)

print("\nEncoded Features:")
print(X_encoded.head())

print("\nEncoded Dataset Shape:")
print(X_encoded.shape)

print("\nEncoded Column Names:")
print(X_encoded.columns.tolist())


# 15. Train-Test Split

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)

print("Training Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== TRAIN-TEST SPLIT ==========")

print("Training Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)

print("Training Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())