"""
EMIPredict AI - Main Streamlit Application
Intelligent Financial Risk Assessment Platform
"""

import streamlit as st
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.utils.config import APP_TITLE, APP_ICON, PAGE_CONFIG

# Page configuration
st.set_page_config(**PAGE_CONFIG)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .feature-box {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 5px solid #1f77b4;
        color: black;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem;
    }
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        font-size: 1rem;
        border-radius: 5px;
        font-weight: bold;
    }
    .stButton>button:hover {
        opacity: 0.9;
        transform: translateY(-2px);
        transition: all 0.3s;
    }
    </style>
""", unsafe_allow_html=True)

# Main page
def main():
    # Header
    st.markdown('<h1 class="main-header">💰 EMIPredict AI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Intelligent Financial Risk Assessment Platform</p>', unsafe_allow_html=True)
    
    # Welcome section
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h2>📊</h2>
            <h3>Data-Driven</h3>
            <p>400K+ financial records analyzed</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h2>🎯</h2>
            <h3>96.7% Accurate</h3>
            <p>ML-powered predictions</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h2>⚡</h2>
            <h3>Real-Time</h3>
            <p>Instant EMI assessment</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # About section
    st.markdown("## 🌟 About EMIPredict AI")
    
    st.markdown("""
    <div class="feature-box">
        <h3>🎯 What We Do</h3>
        <p>
        EMIPredict AI is an advanced machine learning platform that helps financial institutions 
        and individuals make informed EMI (Equated Monthly Installment) decisions. Our platform 
        analyzes comprehensive financial profiles to predict:
        </p>
        <ul>
            <li><strong>EMI Eligibility:</strong> Determine if an applicant qualifies for loan approval</li>
            <li><strong>Maximum EMI Amount:</strong> Calculate the optimal EMI amount based on financial capacity</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Key Features
    st.markdown("## 🚀 Key Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="feature-box">
            <h4>📈 Advanced Analytics</h4>
            <ul>
                <li>52+ engineered financial features</li>
                <li>Credit score analysis</li>
                <li>Debt-to-income ratio calculation</li>
                <li>Risk scoring algorithms</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-box">
            <h4>🎯 Multiple EMI Scenarios</h4>
            <ul>
                <li>E-commerce Shopping EMI</li>
                <li>Home Appliances EMI</li>
                <li>Vehicle EMI</li>
                <li>Personal Loan EMI</li>
                <li>Education EMI</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-box">
            <h4>🤖 Machine Learning Models</h4>
            <ul>
                <li>XGBoost Classifier (96.7% accuracy)</li>
                <li>Random Forest models</li>
                <li>MLflow experiment tracking</li>
                <li>Real-time predictions</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-box">
            <h4>💼 Business Benefits</h4>
            <ul>
                <li>80% reduction in processing time</li>
                <li>Data-driven loan decisions</li>
                <li>Risk-based pricing strategies</li>
                <li>Regulatory compliance</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # How to Use
    st.markdown("## 📖 How to Use")
    
    st.markdown("""
    <div class="feature-box">
        <h4>Getting Started</h4>
        <ol>
            <li><strong>📊 Data Explorer:</strong> Explore the dataset and visualize financial patterns</li>
            <li><strong>🎯 EMI Eligibility Prediction:</strong> Check if you qualify for an EMI loan</li>
            <li><strong>💰 EMI Amount Prediction:</strong> Find out your maximum eligible EMI amount</li>
            <li><strong>📈 Model Performance:</strong> Review model accuracy and performance metrics</li>
            <li><strong>⚙️ Data Management:</strong> Manage and analyze financial data</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)
    
    # Navigation
    st.markdown("## 🧭 Navigation")
    st.info("👈 Use the sidebar to navigate between different sections of the application")
    
    

if __name__ == "__main__":
    main()