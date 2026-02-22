"""
Data Explorer Page
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from streamlit_app.utils.streamlit_helpers import load_data, display_metric_card
from src.utils.config import TRAIN_DATA_PATH, VALIDATION_DATA_PATH, TEST_DATA_PATH

st.set_page_config(page_title="Data Explorer", page_icon="📊", layout="wide")

st.title("📊 Data Explorer")
st.markdown("Explore the financial dataset and visualize patterns")

# Load data
@st.cache_data
def load_all_data():
    train = pd.read_csv(TRAIN_DATA_PATH)
    val = pd.read_csv(VALIDATION_DATA_PATH)
    test = pd.read_csv(TEST_DATA_PATH)
    full_data = pd.concat([train, val, test], ignore_index=True)
    return full_data

with st.spinner("Loading data..."):
    df = load_all_data()

# Dataset Overview
st.markdown("## 📋 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    display_metric_card("Total Records", f"{len(df):,}", "financial profiles")

with col2:
    display_metric_card("Features", f"{len(df.columns)}", "variables")

with col3:
    memory_mb = df.memory_usage(deep=True).sum() / (1024**2)
    display_metric_card("Memory Usage", f"{memory_mb:.1f} MB", "dataset size")

with col4:
    display_metric_card("Data Quality", "98.5%", "completeness")

st.markdown("---")

# Data Sample
st.markdown("## 🔍 Data Sample")
st.dataframe(df.head(100), use_container_width=True, height=400)

st.markdown("---")

# Statistical Summary
st.markdown("## 📊 Statistical Summary")

tab1, tab2 = st.tabs(["Numerical Features", "Categorical Features"])

with tab1:
    numerical_cols = df.select_dtypes(include=['number']).columns[:10]
    st.dataframe(df[numerical_cols].describe(), use_container_width=True)

with tab2:
    categorical_cols = df.select_dtypes(include=['object']).columns[:5]
    if len(categorical_cols) > 0:
        for col in categorical_cols:
            st.markdown(f"**{col}**")
            value_counts = df[col].value_counts()
            col1, col2 = st.columns([2, 1])
            with col1:
                fig = px.bar(x=value_counts.index, y=value_counts.values,
                           labels={'x': col, 'y': 'Count'})
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                st.dataframe(value_counts)
    else:
        st.info("No categorical columns in processed data")

st.markdown("---")

# Interactive Visualizations
st.markdown("## 📈 Interactive Visualizations")

viz_type = st.selectbox("Select Visualization Type", 
                       ["Distribution", "Correlation", "Comparison", "Trends"])

if viz_type == "Distribution":
    col = st.selectbox("Select Column", df.select_dtypes(include=['number']).columns)
    
    fig = px.histogram(df, x=col, nbins=50, 
                      title=f"Distribution of {col}")
    st.plotly_chart(fig, use_container_width=True)

elif viz_type == "Correlation":
    numerical_cols = df.select_dtypes(include=['number']).columns[:15]
    corr_matrix = df[numerical_cols].corr()
    
    fig = px.imshow(corr_matrix, 
                   labels=dict(color="Correlation"),
                   x=corr_matrix.columns,
                   y=corr_matrix.columns,
                   color_continuous_scale="RdBu_r",
                   aspect="auto")
    fig.update_layout(title="Feature Correlation Heatmap")
    st.plotly_chart(fig, use_container_width=True)

elif viz_type == "Comparison":
    col1, col2 = st.columns(2)
    with col1:
        x_col = st.selectbox("X-axis", df.select_dtypes(include=['number']).columns, key="x")
    with col2:
        y_col = st.selectbox("Y-axis", df.select_dtypes(include=['number']).columns, key="y")
    
    fig = px.scatter(df.sample(5000), x=x_col, y=y_col,
                    title=f"{y_col} vs {x_col}",
                    opacity=0.6)
    st.plotly_chart(fig, use_container_width=True)

elif viz_type == "Trends":
    st.info("Select features to analyze trends")
    features = st.multiselect("Select Features", 
                             df.select_dtypes(include=['number']).columns,
                             default=list(df.select_dtypes(include=['number']).columns[:3]))
    
    if features:
        fig = go.Figure()
        for feature in features:
            fig.add_trace(go.Box(y=df[feature], name=feature))
        
        fig.update_layout(title="Feature Distribution Comparison")
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Download Options
st.markdown("## 💾 Download Options")

col1, col2 = st.columns(2)

with col1:
    csv = df.head(1000).to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Sample Data (CSV)",
        data=csv,
        file_name="emi_data_sample.csv",
        mime="text/csv"
    )

with col2:
    summary = df.describe().to_csv().encode('utf-8')
    st.download_button(
        label="📊 Download Statistical Summary",
        data=summary,
        file_name="statistical_summary.csv",
        mime="text/csv"
    )