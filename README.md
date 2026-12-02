# Real-Time Retail Demand & Stockout Intelligence

## Project Overview

Real-Time Retail Demand & Stockout Intelligence is a Machine Learning project designed to analyze retail inventory data, forecast product demand, predict potential stockouts, and support inventory management through data-driven insights.

The project uses Machine Learning techniques to identify stockout risks and generate inventory recommendations for better stock management.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Key Features

- Retail inventory data analysis
- Product demand analysis
- Stockout prediction
- Inventory recommendations
- Data visualization
- Machine Learning model evaluation
- Interactive Streamlit application

## Dataset

- Retail inventory dataset containing 5,000 unique products.
- Dataset used for inventory analysis and stockout prediction.

## Project Structure

```text
Real-Time-Retail-Demand-Stockout-Intelligence/
│
├── data/
│   └── retail_inventory_5000_unique_products.csv
│
├── models/
│   └── best_stockout_model.pkl
│
├── reports/
│   ├── category_distribution.png
│   ├── confusion_matrix.png
│   ├── demand_distribution.png
│   ├── feature_importance.csv
│   ├── feature_importance.png
│   ├── inventory_recommendations.csv
│   ├── model_accuracy.png
│   ├── model_comparison.csv
│   └── model_performance.png
│
├── app.py
├── main.py
├── check_dataset.py
├── requirements.txt
└── README.md
```

## Project Workflow

1. Data collection and loading
2. Data preprocessing and cleaning
3. Exploratory Data Analysis (EDA)
4. Feature engineering
5. Machine Learning model training
6. Model evaluation
7. Stockout prediction
8. Inventory recommendation and visualization

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/ksriha8111-source/Real-Time-Retail-Demand-Stockout-Intelligence.git
```

### 2. Navigate to the Project Folder

```bash
cd Real-Time-Retail-Demand-Stockout-Intelligence
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

## Project Files

- `app.py` – Streamlit application
- `main.py` – Main project execution
- `check_dataset.py` – Dataset checking script
- `data/` – Retail inventory dataset
- `models/` – Trained Machine Learning model
- `reports/` – Analysis results and visualizations

## Project Objective

To improve retail inventory management by using Machine Learning to analyze product demand, identify potential stockout risks, and support data-driven inventory decisions.
