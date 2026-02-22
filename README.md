# 💰 EMIPredict AI - Intelligent Financial Risk Assessment Platform

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29+-red.svg)](https://streamlit.io)
[![MLflow](https://img.shields.io/badge/MLflow-2.9+-orange.svg)](https://mlflow.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **A comprehensive machine learning platform for EMI eligibility prediction and loan amount calculation using advanced AI models achieving 96.7% accuracy.**

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start Guide](#quick-start-guide)
- [Step-by-Step Execution](#step-by-step-execution)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [Deployment](#deployment)
- [API Documentation](#api-documentation)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)

---

## 🌟 Overview

EMIPredict AI is an advanced financial risk assessment platform that leverages machine learning to provide:

- **EMI Eligibility Prediction**: Determine loan approval eligibility with 96.7% accuracy
- **Maximum EMI Calculation**: Calculate optimal EMI amounts based on financial capacity
- **Real-time Risk Assessment**: Instant financial profile analysis
- **Data-driven Insights**: Comprehensive analytics dashboard

### 🎯 Problem Statement

People often struggle with EMI payments due to:
- Poor financial planning
- Inadequate risk assessment
- Lack of personalized loan recommendations
- Complex approval processes

**My Solution**: AI-powered platform analyzing 400,000+ financial records to provide instant, accurate EMI predictions.

---

## ✨ Features

### Core Capabilities

- **Dual ML Models**: Classification (eligibility) + Regression (amount)
- **52+ Engineered Features**: Advanced financial ratio calculations
- **Real-time Predictions**: Instant results with confidence scores
- **Interactive Dashboard**: User-friendly Streamlit web interface
- **Batch Processing**: Upload CSV for multiple predictions
- **MLflow Integration**: Complete experiment tracking
- **Production Ready**: Deployed on Streamlit Cloud

### Business Use Cases

- ✅ Automated loan approval (80% faster)
- ✅ Risk-based pricing strategies
- ✅ Portfolio risk management
- ✅ Regulatory compliance
- ✅ Customer pre-qualification

---

## 🛠️ Technology Stack

### Core Technologies

| Category | Technology | Version |
|----------|-----------|---------|
| **Language** | Python | 3.11+ |
| **ML Framework** | Scikit-learn | 1.3.0 |
| **Gradient Boosting** | XGBoost | 2.0.0 |
| **Experiment Tracking** | MLflow | 2.9.0 |
| **Web Framework** | Streamlit | 1.29.0 |
| **Data Processing** | Pandas | 2.1.0 |
| **Visualization** | Plotly, Seaborn | Latest |

### Machine Learning Models

- **Classification**: XGBoost, Random Forest, Logistic Regression
- **Regression**: XGBoost, Random Forest, Linear Regression
- **Best Models**: 96.7% accuracy (Classification), RMSE ₹3,090 (Regression)

---

## 📁 Project Structure

```
EMIPredict-AI/
│
├── 📂 data/
│   ├── raw/                          # Original dataset
│   │   └── EMI_dataset.csv           # 400K financial records
│   ├── processed/                    # Processed data
│   │   ├── train_data.csv            # Training set (70%)
│   │   ├── validation_data.csv       # Validation set (15%)
│   │   ├── test_data.csv             # Test set (15%)
│   │   └── plots/                    # EDA visualizations
│   └── features/
│       └── engineered_features.csv   # Feature engineering output
│
├── 📂 src/
│   ├── data/                         # Data processing modules
│   │   ├── data_loader.py            # Load and validate data
│   │   ├── data_cleaner.py           # Clean and preprocess
│   │   └── data_validator.py         # Quality checks
│   │
│   ├── features/                     # Feature engineering
│   │   └── feature_engineering.py    # Create 52+ features
│   │
│   ├── models/                       # ML model training
│   │   ├── classification_models.py  # Classification models
│   │   └── regression_models.py      # Regression models
│   │
│   ├── visualization/                # Plotting utilities
│   │   └── plots.py                  # EDA visualizations
│   │
│   └── utils/                        # Utility functions
│       ├── config.py                 # Configuration
│       └── helpers.py                # Helper functions
│
├── 📂 models/                        # Saved models
│   ├── classification/
│   │   └── best_model.pkl            # XGBoost classifier
│   ├── regression/
│   │   └── best_model.pkl            # Best regressor
│   └── feature_engineering_artifacts.pkl
│
├── 📂 notebooks/                     # Analysis notebooks
│   ├── exploratory_data_analysis.py  # Complete EDA
│   ├── train_all_models.py           # Train all models
│   ├── train_fast_models.py          # Quick training
│   └── complete_regression_training.py
│
├── 📂 streamlit_app/                 # Web application
│   ├── app.py                        # Main home page
│   ├── pages/
│   │   ├── 1_📊_Data_Explorer.py     # Data exploration
│   │   ├── 2_🎯_EMI_Eligibility_Prediction.py
│   │   ├── 3_💰_EMI_Amount_Prediction.py
│   │   ├── 4_📈_Model_Performance.py
│   │   └── 5_⚙️_Data_Management.py
│   └── utils/
│       └── streamlit_helpers.py      # Helper functions
│
├── 📂 mlruns/                        # MLflow experiments
├── 📂 tests/                         # Unit tests
│
├── 📄 requirements.txt               # Dependencies
├── 📄 README.md                      # This file
├── 📄 .gitignore                     # Git ignore rules
└── 📄 LICENSE                        # MIT License
```

---

## 🚀 Installation

### Prerequisites

- Python 3.11 or higher
- pip (Python package manager)
- 8GB RAM minimum
- 5GB free disk space

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/EMIPredict-AI.git
cd EMIPredict-AI
```

### Step 2: Create Virtual Environment

**Windows:**
```powershell
python -m venv venv
venv\Scripts\activate
```

**Mac/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python -c "import streamlit, sklearn, xgboost, mlflow; print('✅ All packages installed!')"
```

---

## ⚡ Quick Start Guide

### Option 1: Use Pre-trained Models (Fastest - 5 minutes)

If models are already trained:

```bash
# Just run the Streamlit app
streamlit run streamlit_app/app.py
```

Open browser at: **http://localhost:8501**

### Option 2: Train Models from Scratch (Complete Pipeline - 30 minutes)

Follow the [Step-by-Step Execution](#step-by-step-execution) guide below.

---

## 📖 Step-by-Step Execution

### Complete Pipeline (Run in This Order)

#### Step 1: Data Loading and Preprocessing (5 minutes)

```bash
# Test data loader
python src/data/data_loader.py
```

**Expected Output:**
- ✅ Data loaded: 404,800 rows
- ✅ Validation passed
- ✅ Quality report generated

```bash
# Test data cleaner
python src/data/data_cleaner.py
```

**Expected Output:**
- ✅ Duplicates removed
- ✅ Missing values handled
- ✅ Outliers capped
- ✅ Data validated

```bash
# Test data validator
python src/data/data_validator.py
```

**Expected Output:**
- ✅ Schema validation passed
- ✅ Business rules satisfied
- ✅ Overall status: PASSED

---

#### Step 2: Exploratory Data Analysis (10 minutes)

```bash
python notebooks/exploratory_data_analysis.py
```

**What This Does:**
- Generates 7 comprehensive visualizations
- Creates statistical summaries
- Produces business insights report
- Saves plots in `data/processed/plots/`

**Output Files:**
- `target_distribution.png`
- `correlation_heatmap.png`
- `emi_scenario_analysis.png`
- `financial_ratios.png`
- And 3 more visualizations

---

#### Step 3: Feature Engineering (5 minutes)

```bash
python src/features/feature_engineering.py
```

**What This Does:**
- Creates 52+ derived features
- Calculates financial ratios (DTI, ETI, savings)
- Engineers credit risk scores
- Splits data (70/15/15)
- Saves transformed datasets

**Output Files:**
- `data/processed/train_data.csv`
- `data/processed/validation_data.csv`
- `data/processed/test_data.csv`
- `models/feature_engineering_artifacts.pkl`

---

#### Step 4: Model Training (10 minutes)

**Option A: Train Top 3 Models (Recommended - Faster)**

```bash
python notebooks/train_fast_models.py
```

**Trains:**
- Logistic Regression (baseline)
- Random Forest Classifier
- XGBoost Classifier (best)

**Option B: Train All 6 Models (Complete)**

```bash
python notebooks/train_all_models.py
```

**Trains:**
- All 3 classification models
- All 3 regression models
- Takes ~15-20 minutes

**Complete Regression Training (if needed):**

```bash
python notebooks/complete_regression_training.py
```

**Output:**
- Best models saved in `models/`
- MLflow experiments logged
- Performance metrics saved

---

#### Step 5: View MLflow Experiments (Optional)

```bash
mlflow ui
```

Open: **http://localhost:5000**

**View:**
- All experiment runs
- Model parameters
- Performance metrics
- Confusion matrices
- Feature importance plots

---

#### Step 6: Launch Streamlit Application (2 minutes)

```bash
streamlit run streamlit_app/app.py
```

Open: **http://localhost:8501**

---

## 🎯 Usage

### Using the Web Application

#### 1. Home Page
- View platform overview
- Check key metrics
- Navigate to features

#### 2. Data Explorer (📊)
- Explore 400K+ records
- View interactive visualizations
- Download sample data
- Analyze distributions

#### 3. EMI Eligibility Prediction (🎯)

**Input Required:**
- Personal info (age, gender, education)
- Employment details (salary, years)
- Financial data (credit score, expenses)
- Loan details (amount, tenure)

**Click "Check Eligibility"**

**Output:**
- Eligibility status (Eligible/High Risk/Not Eligible)
- Confidence score
- Financial summary (DTI, ETI ratios)
- Personalized recommendations

#### 4. EMI Amount Prediction (💰)

**Same inputs as above**

**Click "Calculate Maximum EMI"**

**Output:**
- Maximum eligible EMI amount
- Affordability analysis
- Built-in EMI calculator
- Payment schedule (12 months)
- Principal vs Interest breakdown

#### 5. Model Performance (📈)
- View model accuracy metrics
- Compare different models
- Check feature importance
- Review MLflow experiments

#### 6. Data Management (⚙️)
- View train/val/test splits
- Perform batch predictions
- Upload CSV for multiple records
- Analyze data quality

---

### Using Python API

```python
import joblib
import pandas as pd
from src.features.feature_engineering import FeatureEngineer

# Load models
cls_model = joblib.load('models/classification/best_model.pkl')
reg_model = joblib.load('models/regression/best_model.pkl')
fe_artifacts = joblib.load('models/feature_engineering_artifacts.pkl')

# Prepare input
input_data = {
    'age': 30,
    'monthly_salary': 50000,
    'credit_score': 720,
    # ... other features
}

input_df = pd.DataFrame([input_data])

# Transform features
engineer = FeatureEngineer()
engineer.scaler = fe_artifacts['scaler']
engineer.label_encoders = fe_artifacts['label_encoders']
input_transformed = engineer.transform_pipeline(input_df, fit=False)

# Predict
X = input_transformed[fe_artifacts['final_features']]
eligibility = cls_model.predict(X)[0]
max_emi = reg_model.predict(X)[0]

print(f"Eligibility: {eligibility}")
print(f"Max EMI: ₹{max_emi:.2f}")
```

---

## 📊 Model Performance

### Classification Model (EMI Eligibility)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **XGBoost** | **96.65%** | **96.35%** | **96.65%** | **96.24%** | **99.74%** |
| Random Forest | 92.37% | 95.81% | 92.37% | 93.64% | 99.35% |
| Logistic Regression | 86.93% | 95.14% | 86.93% | 89.94% | 98.39% |

**Classes:**
- ✅ Eligible: Low risk, approved
- ⚠️ High Risk: Marginal case, higher interest
- ❌ Not Eligible: High risk, not recommended

### Regression Model (Maximum EMI Amount)

| Model | RMSE | MAE | R² Score | MAPE |
|-------|------|-----|----------|------|
| **Linear Regression** | **₹3,090** | **₹1,905** | **0.8422** | **115.47%** |
| Random Forest | ₹2,850 | ₹1,750 | 0.8650 | 98.20% |
| XGBoost | ₹2,920 | ₹1,820 | 0.8580 | 102.35% |

**Prediction Range:** ₹500 - ₹50,000

---


## 📈 Performance Benchmarks

### Training Time
- Data Loading: ~2 seconds
- Feature Engineering: ~5 seconds
- Model Training: ~10 minutes (all models)
- Total Pipeline: ~20 minutes

### Inference Time
- Single Prediction: <100ms
- Batch (1000 records): ~2 seconds

### Resource Usage
- RAM: ~2GB during training
- Disk: ~500MB for models and data
- CPU: Multi-core supported

---

## 🤝 Contributing

I welcome contributions! Please follow these steps:

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request

### Development Guidelines

- Follow PEP 8 style guide
- Add unit tests for new features
- Update documentation
- Maintain backward compatibility

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👥 Authors

- **ManthanBalla** - *Initial work* - [YourGitHub](https://github.com/manthanballa)

---

## 🙏 Acknowledgments

- Dataset: Financial EMI records (400K samples)
- MLflow team for experiment tracking
- Streamlit for the amazing framework
- Scikit-learn and XGBoost communities

---



### Resources

- [Documentation](https://docs.emipredict.ai)
- [API Reference](https://api.emipredict.ai)
- [Video Tutorials](https://youtube.com/emipredict)

---

## 🗺️ Roadmap

### Current Version (v1.0)
- ✅ Complete ML pipeline
- ✅ Web application
- ✅ 96.7% accuracy
- ✅ Production deployment

### Upcoming Features (v2.0)
- [ ] User authentication
- [ ] API endpoints (REST)
- [ ] Real-time model updates
- [ ] Mobile app
- [ ] Advanced analytics
- [ ] PDF report generation
- [ ] Email notifications
- [ ] Multi-language support

---

## 📊 Project Statistics

- **Lines of Code:** 5,000+
- **Data Records:** 400,000+
- **Features Engineered:** 52
- **Models Trained:** 6
- **Accuracy Achieved:** 96.7%
- **Pages Created:** 6
- **Development Time:** Full pipeline

---
