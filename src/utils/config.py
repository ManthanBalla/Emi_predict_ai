"""
Configuration file for EMIPredict AI Platform
Contains all project-level constants and configurations
"""

import os
from pathlib import Path

# Project Root Directory
ROOT_DIR = Path(__file__).parent.parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEATURES_DATA_DIR = DATA_DIR / "features"
MODELS_DIR = ROOT_DIR / "models"
MLFLOW_DIR = ROOT_DIR / "mlruns"

# Create directories if they don't exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, FEATURES_DATA_DIR, 
                  MODELS_DIR / "classification", MODELS_DIR / "regression"]:
    directory.mkdir(parents=True, exist_ok=True)

# Dataset Configuration
DATASET_NAME = "EMI_dataset.csv"
DATASET_PATH = RAW_DATA_DIR / DATASET_NAME
TOTAL_RECORDS = 400000

# Feature Columns
PERSONAL_DEMOGRAPHICS = [
    'age', 'gender', 'marital_status', 'education'
]

EMPLOYMENT_INCOME = [
    'monthly_salary', 'employment_type', 'years_of_employment', 'company_type'
]

HOUSING_FAMILY = [
    'house_type', 'monthly_rent', 'family_size', 'dependents'
]

MONTHLY_FINANCIAL_OBLIGATIONS = [
    'school_fees', 'college_fees', 'travel_expenses', 
    'groceries_utilities', 'other_monthly_expenses'
]

FINANCIAL_STATUS_CREDIT = [
    'existing_loans', 'current_emi_amount', 'credit_score', 
    'bank_balance', 'emergency_fund'
]

LOAN_APPLICATION = [
    'emi_scenario', 'requested_amount', 'requested_tenure'
]

# All Input Features
INPUT_FEATURES = (PERSONAL_DEMOGRAPHICS + EMPLOYMENT_INCOME + 
                  HOUSING_FAMILY + MONTHLY_FINANCIAL_OBLIGATIONS +
                  FINANCIAL_STATUS_CREDIT + LOAN_APPLICATION)

# Target Variables
CLASSIFICATION_TARGET = 'emi_eligibility'
REGRESSION_TARGET = 'max_monthly_emi'

# Categorical Features
CATEGORICAL_FEATURES = [
    'gender', 'marital_status', 'education', 'employment_type',
    'company_type', 'house_type', 'existing_loans', 'emi_scenario'
]

# Numerical Features
NUMERICAL_FEATURES = [
    'age', 'monthly_salary', 'years_of_employment', 'monthly_rent',
    'family_size', 'dependents', 'school_fees', 'college_fees',
    'travel_expenses', 'groceries_utilities', 'other_monthly_expenses',
    'current_emi_amount', 'credit_score', 'bank_balance', 'emergency_fund',
    'requested_amount', 'requested_tenure'
]

# EMI Scenarios
EMI_SCENARIOS = {
    'E-commerce Shopping EMI': {
        'amount_range': (10000, 200000),
        'tenure_range': (3, 24),
        'records': 80000
    },
    'Home Appliances EMI': {
        'amount_range': (20000, 300000),
        'tenure_range': (6, 36),
        'records': 80000
    },
    'Vehicle EMI': {
        'amount_range': (80000, 1500000),
        'tenure_range': (12, 84),
        'records': 80000
    },
    'Personal Loan EMI': {
        'amount_range': (50000, 1000000),
        'tenure_range': (12, 60),
        'records': 80000
    },
    'Education EMI': {
        'amount_range': (50000, 500000),
        'tenure_range': (6, 48),
        'records': 80000
    }
}

# Classification Classes
CLASSIFICATION_CLASSES = ['Eligible', 'High_Risk', 'Not_Eligible']

# Data Split Configuration
TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15
RANDOM_STATE = 42

# Model Configuration
CLASSIFICATION_MODELS = [
    'Logistic Regression',
    'Random Forest Classifier',
    'XGBoost Classifier',
    'Gradient Boosting Classifier',
    'Support Vector Classifier',
    'Decision Tree Classifier'
]

REGRESSION_MODELS = [
    'Linear Regression',
    'Random Forest Regressor',
    'XGBoost Regressor',
    'Gradient Boosting Regressor',
    'Support Vector Regressor',
    'Decision Tree Regressor'
]

# MLflow Configuration
MLFLOW_TRACKING_URI = f"file:///{MLFLOW_DIR}"
MLFLOW_EXPERIMENT_CLASSIFICATION = "EMI_Eligibility_Classification"
MLFLOW_EXPERIMENT_REGRESSION = "EMI_Amount_Regression"

# Model Performance Thresholds
MIN_CLASSIFICATION_ACCURACY = 0.90
MAX_REGRESSION_RMSE = 2000

# Feature Engineering Parameters
DEBT_TO_INCOME_THRESHOLD = 0.4
EXPENSE_TO_INCOME_THRESHOLD = 0.5
MIN_CREDIT_SCORE = 300
MAX_CREDIT_SCORE = 850

# Streamlit Configuration
APP_TITLE = "EMIPredict AI - Intelligent Financial Risk Assessment"
APP_ICON = "💰"
PAGE_CONFIG = {
    "page_title": APP_TITLE,
    "page_icon": APP_ICON,
    "layout": "wide",
    "initial_sidebar_state": "expanded"
}

# Color Scheme
COLORS = {
    'primary': '#1f77b4',
    'success': '#2ecc71',
    'warning': '#f39c12',
    'danger': '#e74c3c',
    'info': '#3498db'
}

# Logging Configuration
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_LEVEL = 'INFO'

# File Paths for Saved Artifacts
TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train_data.csv"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test_data.csv"
VALIDATION_DATA_PATH = PROCESSED_DATA_DIR / "validation_data.csv"
ENGINEERED_FEATURES_PATH = FEATURES_DATA_DIR / "engineered_features.csv"

# Best Model Paths
BEST_CLASSIFICATION_MODEL_PATH = MODELS_DIR / "classification" / "best_model.pkl"
BEST_REGRESSION_MODEL_PATH = MODELS_DIR / "regression" / "best_model.pkl"

print(f"✅ Configuration loaded successfully!")
print(f"📁 Project Root: {ROOT_DIR}")
print(f"📊 Dataset Path: {DATASET_PATH}")
print(f"🎯 MLflow Tracking URI: {MLFLOW_TRACKING_URI}")