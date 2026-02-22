"""
Helper functions for Streamlit application
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from typing import Dict, Any, Tuple
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.utils.config import (
    BEST_CLASSIFICATION_MODEL_PATH,
    BEST_REGRESSION_MODEL_PATH,
    EMI_SCENARIOS
)


@st.cache_resource
def load_models() -> Tuple[Any, Any, Dict, Dict]:
    """
    Load trained models and metadata
    
    Returns:
        Tuple of (classification_model, regression_model, cls_metadata, reg_metadata)
    """
    try:
        # Load classification model
        cls_model = joblib.load(BEST_CLASSIFICATION_MODEL_PATH)
        cls_metadata_path = BEST_CLASSIFICATION_MODEL_PATH.parent / "best_classification_metadata.pkl"
        cls_metadata = joblib.load(cls_metadata_path)
        
        # Load regression model
        reg_model = joblib.load(BEST_REGRESSION_MODEL_PATH)
        reg_metadata_path = BEST_REGRESSION_MODEL_PATH.parent / "best_regression_metadata.pkl"
        reg_metadata = joblib.load(reg_metadata_path)
        
        return cls_model, reg_model, cls_metadata, reg_metadata
    
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None, None, None


@st.cache_resource
def load_feature_engineering_artifacts():
    """
    Load feature engineering artifacts (scalers, encoders)
    
    Returns:
        Feature engineering artifacts dictionary
    """
    try:
        artifacts_path = project_root / "models" / "feature_engineering_artifacts.pkl"
        artifacts = joblib.load(artifacts_path)
        return artifacts
    except Exception as e:
        st.error(f"Error loading feature engineering artifacts: {str(e)}")
        return None


@st.cache_data
def load_data(file_path: str) -> pd.DataFrame:
    """
    Load data from CSV file
    
    Args:
        file_path: Path to CSV file
    
    Returns:
        DataFrame
    """
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None


def format_currency(amount: float) -> str:
    """
    Format amount as Indian currency
    
    Args:
        amount: Amount to format
    
    Returns:
        Formatted string
    """
    if amount >= 10000000:  # 1 Crore
        return f"₹{amount/10000000:.2f} Cr"
    elif amount >= 100000:  # 1 Lakh
        return f"₹{amount/100000:.2f} L"
    elif amount >= 1000:  # 1 Thousand
        return f"₹{amount/1000:.2f} K"
    else:
        return f"₹{amount:.2f}"


def get_eligibility_color(eligibility: str) -> str:
    """
    Get color for eligibility status
    
    Args:
        eligibility: Eligibility status
    
    Returns:
        Color code
    """
    colors = {
        'Eligible': '#2ecc71',
        'High_Risk': '#f39c12',
        'Not_Eligible': '#e74c3c'
    }
    return colors.get(eligibility, '#95a5a6')


def get_eligibility_icon(eligibility: str) -> str:
    """
    Get icon for eligibility status
    
    Args:
        eligibility: Eligibility status
    
    Returns:
        Icon emoji
    """
    icons = {
        'Eligible': '✅',
        'High_Risk': '⚠️',
        'Not_Eligible': '❌'
    }
    return icons.get(eligibility, '❓')


def display_metric_card(title: str, value: str, subtitle: str = "", color: str = "#1f77b4"):
    """
    Display a metric card
    
    Args:
        title: Card title
        value: Main value to display
        subtitle: Subtitle text
        color: Background color
    """
    st.markdown(f"""
    <div style="
        background: linear-gradient(135deg, {color} 0%, {color}dd 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    ">
        <h4 style="margin: 0; font-size: 0.9rem; opacity: 0.9;">{title}</h4>
        <h2 style="margin: 0.5rem 0; font-size: 2rem; font-weight: bold;">{value}</h2>
        <p style="margin: 0; font-size: 0.8rem; opacity: 0.8;">{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def display_eligibility_result(eligibility: str, confidence: float = None):
    """
    Display eligibility result with styling
    
    Args:
        eligibility: Eligibility status
        confidence: Confidence score (optional)
    """
    color = get_eligibility_color(eligibility)
    icon = get_eligibility_icon(eligibility)
    
    confidence_text = f"Confidence: {confidence*100:.1f}%" if confidence else ""
    
    st.markdown(f"""
    <div style="
        background-color: {color}22;
        border-left: 5px solid {color};
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    ">
        <h2 style="color: {color}; margin: 0;">
            {icon} {eligibility.replace('_', ' ')}
        </h2>
        <p style="color: {color}; font-size: 1.1rem; margin: 0.5rem 0;">
            {confidence_text}
        </p>
    </div>
    """, unsafe_allow_html=True)


def display_emi_result(amount: float, scenario: str = ""):
    """
    Display EMI amount result
    
    Args:
        amount: EMI amount
        scenario: EMI scenario
    """
    formatted_amount = format_currency(amount)
    
    st.markdown(f"""
    <div style="
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: black;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 6px 12px rgba(0,0,0,0.2);
    ">
        <h3 style="margin: 0; opacity: 0.9;">Maximum Eligible EMI</h3>
        <h1 style="margin: 1rem 0; font-size: 3rem; font-weight: bold;">
            {formatted_amount}
        </h1>
        <p style="margin: 0; font-size: 1.1rem; opacity: 0.9;">
            {scenario}
        </p>
    </div>
    """, unsafe_allow_html=True)


def create_input_form(scenario: str = None) -> Dict:
    """
    Create input form for predictions
    
    Args:
        scenario: Pre-selected EMI scenario
    
    Returns:
        Dictionary with input values
    """
    inputs = {}
    
    st.markdown("### 👤 Personal Information")
    col1, col2 = st.columns(2)
    
    with col1:
        inputs['age'] = st.number_input("Age", min_value=25, max_value=60, value=30)
        inputs['gender'] = st.selectbox("Gender", ["Male", "Female"])
        inputs['marital_status'] = st.selectbox("Marital Status", ["Single", "Married"])
        inputs['education'] = st.selectbox("Education", 
                                          ["High School", "Graduate", "Post Graduate", "Professional"])
    
    with col2:
        inputs['family_size'] = st.number_input("Family Size", min_value=1, max_value=10, value=3)
        inputs['dependents'] = st.number_input("Dependents", min_value=0, max_value=8, value=1)
        inputs['house_type'] = st.selectbox("House Type", ["Own", "Rented", "Family"])
        if inputs['house_type'] == "Rented":
            inputs['monthly_rent'] = st.number_input("Monthly Rent (₹)", min_value=0, value=10000)
        else:
            inputs['monthly_rent'] = 0
    
    st.markdown("---")
    st.markdown("### 💼 Employment & Income")
    col1, col2 = st.columns(2)
    
    with col1:
        inputs['monthly_salary'] = st.number_input("Monthly Salary (₹)", 
                                                   min_value=15000, max_value=200000, value=50000)
        inputs['employment_type'] = st.selectbox("Employment Type", 
                                                 ["Private", "Government", "Self-employed"])
        inputs['years_of_employment'] = st.number_input("Years of Employment", 
                                                        min_value=0, max_value=40, value=5)
    
    with col2:
        inputs['company_type'] = st.selectbox("Company Type", 
                                             ["MNC", "Startup", "Public Sector", "Small Business"])
        inputs['bank_balance'] = st.number_input("Bank Balance (₹)", 
                                                min_value=0, value=100000)
        inputs['emergency_fund'] = st.number_input("Emergency Fund (₹)", 
                                                   min_value=0, value=50000)
    
    st.markdown("---")
    st.markdown("### 💰 Monthly Expenses")
    col1, col2 = st.columns(2)
    
    with col1:
        inputs['school_fees'] = st.number_input("School Fees (₹/month)", min_value=0, value=0)
        inputs['college_fees'] = st.number_input("College Fees (₹/month)", min_value=0, value=0)
        inputs['travel_expenses'] = st.number_input("Travel Expenses (₹/month)", 
                                                    min_value=0, value=3000)
    
    with col2:
        inputs['groceries_utilities'] = st.number_input("Groceries & Utilities (₹/month)", 
                                                       min_value=0, value=8000)
        inputs['other_monthly_expenses'] = st.number_input("Other Expenses (₹/month)", 
                                                          min_value=0, value=5000)
    
    st.markdown("---")
    st.markdown("### 📊 Credit Information")
    col1, col2 = st.columns(2)
    
    with col1:
        inputs['credit_score'] = st.slider("Credit Score", min_value=300, max_value=850, value=700)
        inputs['existing_loans'] = st.selectbox("Existing Loans", ["Yes", "No"])
        if inputs['existing_loans'] == "Yes":
            inputs['current_emi_amount'] = st.number_input("Current EMI Amount (₹/month)", 
                                                          min_value=0, value=5000)
        else:
            inputs['current_emi_amount'] = 0
    
    with col2:
        if scenario:
            inputs['emi_scenario'] = scenario
            st.info(f"📋 EMI Scenario: **{scenario}**")
        else:
            inputs['emi_scenario'] = st.selectbox("EMI Scenario", list(EMI_SCENARIOS.keys()))
        
        scenario_info = EMI_SCENARIOS[inputs['emi_scenario']]
        min_amt, max_amt = scenario_info['amount_range']
        
        inputs['requested_amount'] = st.number_input(
            f"Requested Amount (₹{min_amt:,} - ₹{max_amt:,})", 
            min_value=min_amt, 
            max_value=max_amt, 
            value=min_amt
        )
        
        min_tenure, max_tenure = scenario_info['tenure_range']
        inputs['requested_tenure'] = st.slider(
            f"Requested Tenure (months)", 
            min_value=min_tenure, 
            max_value=max_tenure, 
            value=min_tenure
        )
    
    return inputs


def calculate_financial_summary(inputs: Dict) -> Dict:
    """
    Calculate financial summary metrics
    
    Args:
        inputs: Input dictionary
    
    Returns:
        Summary metrics dictionary
    """
    total_expenses = (
        inputs['monthly_rent'] + 
        inputs['school_fees'] + 
        inputs['college_fees'] + 
        inputs['travel_expenses'] + 
        inputs['groceries_utilities'] + 
        inputs['other_monthly_expenses']
    )
    
    disposable_income = inputs['monthly_salary'] - total_expenses - inputs['current_emi_amount']
    
    dti_ratio = (inputs['current_emi_amount'] / inputs['monthly_salary']) * 100
    eti_ratio = (total_expenses / inputs['monthly_salary']) * 100
    
    summary = {
        'total_expenses': total_expenses,
        'disposable_income': disposable_income,
        'dti_ratio': dti_ratio,
        'eti_ratio': eti_ratio
    }
    
    return summary


def display_financial_summary(summary: Dict):
    """
    Display financial summary
    
    Args:
        summary: Summary dictionary
    """
    st.markdown("### 📊 Financial Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        display_metric_card(
            "Total Expenses",
            format_currency(summary['total_expenses']),
            "per month"
        )
    
    with col2:
        display_metric_card(
            "Disposable Income",
            format_currency(summary['disposable_income']),
            "available"
        )
    
    with col3:
        color = "#2ecc71" if summary['dti_ratio'] < 40 else "#e74c3c"
        display_metric_card(
            "DTI Ratio",
            f"{summary['dti_ratio']:.1f}%",
            "debt-to-income",
            color
        )
    
    with col4:
        color = "#2ecc71" if summary['eti_ratio'] < 50 else "#e74c3c"
        display_metric_card(
            "ETI Ratio",
            f"{summary['eti_ratio']:.1f}%",
            "expense-to-income",
            color
        )