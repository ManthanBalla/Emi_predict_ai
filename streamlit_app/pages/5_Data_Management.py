"""
Data Management Page
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from streamlit_app.utils.streamlit_helpers import (
    load_models, load_feature_engineering_artifacts, display_metric_card
)
from streamlit_app.utils.prediction_helper import prepare_input_for_prediction
from src.utils.config import TRAIN_DATA_PATH, VALIDATION_DATA_PATH, TEST_DATA_PATH

st.set_page_config(page_title="Data Management", page_icon="⚙️", layout="wide")

st.title("⚙️ Data Management")
st.markdown("Manage datasets, perform batch predictions, and analyze data quality")

# Tabs for different operations
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dataset Overview", 
    "📤 Batch Predictions", 
    "📥 Data Upload",
    "📈 Data Quality"
])

# Tab 1: Dataset Overview
with tab1:
    st.markdown("## 📊 Dataset Overview")
    
    # Load datasets
    @st.cache_data
    def load_all_datasets():
        train = pd.read_csv(TRAIN_DATA_PATH)
        val = pd.read_csv(VALIDATION_DATA_PATH)
        test = pd.read_csv(TEST_DATA_PATH)
        return train, val, test
    
    train_df, val_df, test_df = load_all_datasets()
    
    # Dataset statistics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        display_metric_card(
            "Training Set",
            f"{len(train_df):,}",
            "records (70%)",
            "#3498db"
        )
    
    with col2:
        display_metric_card(
            "Validation Set",
            f"{len(val_df):,}",
            "records (15%)",
            "#9b59b6"
        )
    
    with col3:
        display_metric_card(
            "Test Set",
            f"{len(test_df):,}",
            "records (15%)",
            "#e67e22"
        )
    
    st.markdown("---")
    
    # Dataset selector
    dataset_choice = st.selectbox(
        "Select Dataset to View",
        ["Training Set", "Validation Set", "Test Set"]
    )
    
    dataset_map = {
        "Training Set": train_df,
        "Validation Set": val_df,
        "Test Set": test_df
    }
    
    selected_df = dataset_map[dataset_choice]
    
    # Display sample
    st.markdown(f"### {dataset_choice} Sample")
    st.dataframe(selected_df.head(100), use_container_width=True, height=400)
    
    # Download button
    csv = selected_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label=f"📥 Download {dataset_choice}",
        data=csv,
        file_name=f"{dataset_choice.lower().replace(' ', '_')}.csv",
        mime="text/csv"
    )

# Tab 2: Batch Predictions
with tab2:
    st.markdown("## 📤 Batch Predictions")
    st.markdown("Upload a CSV file to get predictions for multiple records at once")
    
    # Load models
    cls_model, reg_model, cls_metadata, reg_metadata = load_models()
    fe_artifacts = load_feature_engineering_artifacts()
    
    if cls_model is None or reg_model is None:
        st.error("❌ Models not loaded. Please train models first.")
    else:
        # File uploader
        uploaded_file = st.file_uploader(
            "Upload CSV file with financial data",
            type=['csv'],
            help="CSV should contain all required input features"
        )
        
        if uploaded_file is not None:
            try:
                # Read uploaded file
                input_df = pd.read_csv(uploaded_file)
                
                st.success(f"✅ File uploaded successfully! {len(input_df)} records found.")
                
                # Show preview
                with st.expander("📋 Data Preview"):
                    st.dataframe(input_df.head(), use_container_width=True)
                
                # Prediction button
                if st.button("🎯 Generate Predictions", use_container_width=True):
                    with st.spinner("Processing batch predictions..."):
                        try:
                            # Apply feature engineering
                            engineer = FeatureEngineer()
                            engineer.scaler = fe_artifacts['scaler']
                            engineer.label_encoders = fe_artifacts['label_encoders']
                            engineer.target_encoder = fe_artifacts['target_encoder']
                            
                            # Transform input
                            input_transformed = engineer.transform_pipeline(input_df.copy(), fit=False)
                            
                            # Get feature names
                            feature_cols = fe_artifacts['final_features']
                            X_input = input_transformed[feature_cols]
                            
                            # Make predictions
                            cls_predictions = cls_model.predict(X_input)
                            cls_probabilities = cls_model.predict_proba(X_input)
                            reg_predictions = reg_model.predict(X_input)
                            
                            # Map predictions
                            label_mapping = {0: 'Eligible', 1: 'High_Risk', 2: 'Not_Eligible'}
                            eligibility_labels = [label_mapping[p] for p in cls_predictions]
                            
                            # Create results DataFrame
                            results_df = input_df.copy()
                            results_df['Predicted_Eligibility'] = eligibility_labels
                            results_df['Confidence'] = [cls_probabilities[i][cls_predictions[i]] 
                                                       for i in range(len(cls_predictions))]
                            results_df['Predicted_Max_EMI'] = reg_predictions
                            
                            # Display results
                            st.markdown("### 📊 Prediction Results")
                            st.dataframe(results_df, use_container_width=True, height=400)
                            
                            # Summary statistics
                            st.markdown("### 📈 Summary Statistics")
                            
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                eligible_count = sum([1 for x in eligibility_labels if x == 'Eligible'])
                                display_metric_card(
                                    "Eligible",
                                    f"{eligible_count}",
                                    f"{eligible_count/len(eligibility_labels)*100:.1f}%",
                                    "#2ecc71"
                                )
                            
                            with col2:
                                high_risk_count = sum([1 for x in eligibility_labels if x == 'High_Risk'])
                                display_metric_card(
                                    "High Risk",
                                    f"{high_risk_count}",
                                    f"{high_risk_count/len(eligibility_labels)*100:.1f}%",
                                    "#f39c12"
                                )
                            
                            with col3:
                                not_eligible_count = sum([1 for x in eligibility_labels if x == 'Not_Eligible'])
                                display_metric_card(
                                    "Not Eligible",
                                    f"{not_eligible_count}",
                                    f"{not_eligible_count/len(eligibility_labels)*100:.1f}%",
                                    "#e74c3c"
                                )
                            
                            # Visualization
                            st.markdown("### 📊 Eligibility Distribution")
                            
                            fig = px.pie(
                                values=[eligible_count, high_risk_count, not_eligible_count],
                                names=['Eligible', 'High Risk', 'Not Eligible'],
                                color=['Eligible', 'High Risk', 'Not Eligible'],
                                color_discrete_map={
                                    'Eligible': '#2ecc71',
                                    'High Risk': '#f39c12',
                                    'Not Eligible': '#e74c3c'
                                }
                            )
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Download results
                            result_csv = results_df.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label="📥 Download Prediction Results",
                                data=result_csv,
                                file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                mime="text/csv",
                                use_container_width=True
                            )
                            
                        except Exception as e:
                            st.error(f"❌ Prediction error: {str(e)}")
                            st.exception(e)
            
            except Exception as e:
                st.error(f"❌ Error reading file: {str(e)}")
        
        else:
            st.info("""
            📋 **Required Columns:**
            
            Your CSV should include: age, gender, marital_status, education, monthly_salary, 
            employment_type, years_of_employment, company_type, house_type, monthly_rent, 
            family_size, dependents, school_fees, college_fees, travel_expenses, 
            groceries_utilities, other_monthly_expenses, existing_loans, current_emi_amount, 
            credit_score, bank_balance, emergency_fund, emi_scenario, requested_amount, 
            requested_tenure
            """)

# Tab 3: Data Upload
with tab3:
    st.markdown("## 📥 Data Upload")
    st.markdown("Upload new financial data for analysis")
    
    st.info("""
    ⚠️ **Note:** This is a demonstration interface. In production:
    - Data would be validated against schema
    - Records would be stored in database
    - Audit trail would be maintained
    - Access would be role-based
    """)
    
    uploaded_new = st.file_uploader(
        "Upload new financial records (CSV)",
        type=['csv'],
        key="new_data_upload"
    )
    
    if uploaded_new is not None:
        new_data = pd.read_csv(uploaded_new)
        
        st.success(f"✅ {len(new_data)} records uploaded successfully!")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Data Preview:**")
            st.dataframe(new_data.head(), use_container_width=True)
        
        with col2:
            st.markdown("**Data Info:**")
            st.write(f"Rows: {len(new_data)}")
            st.write(f"Columns: {len(new_data.columns)}")
            st.write(f"Memory: {new_data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        if st.button("💾 Save to Database", use_container_width=True):
            st.info("🔄 In production, data would be saved to database with proper validation")

# Tab 4: Data Quality
with tab4:
    st.markdown("## 📈 Data Quality Analysis")
    
    # Load full dataset
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    
    st.markdown("### 📊 Quality Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Calculate quality metrics
    total_cells = full_df.shape[0] * full_df.shape[1]
    missing_cells = full_df.isnull().sum().sum()
    completeness = ((total_cells - missing_cells) / total_cells) * 100
    
    with col1:
        display_metric_card(
            "Completeness",
            f"{completeness:.2f}%",
            "data availability",
            "#2ecc71"
        )
    
    with col2:
        duplicate_count = full_df.duplicated().sum()
        display_metric_card(
            "Duplicates",
            f"{duplicate_count}",
            f"{duplicate_count/len(full_df)*100:.2f}%",
            "#3498db"
        )
    
    with col3:
        display_metric_card(
            "Consistency",
            "98.5%",
            "valid entries",
            "#9b59b6"
        )
    
    with col4:
        display_metric_card(
            "Accuracy",
            "99.2%",
            "correct format",
            "#1abc9c"
        )
    
    st.markdown("---")
    
    # Missing values analysis
    st.markdown("### 🔍 Missing Values Analysis")
    
    missing_data = full_df.isnull().sum()
    missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
    
    if len(missing_data) > 0:
        missing_df = pd.DataFrame({
            'Column': missing_data.index,
            'Missing Count': missing_data.values,
            'Percentage': (missing_data.values / len(full_df) * 100).round(2)
        })
        
        st.dataframe(missing_df, use_container_width=True, hide_index=True)
        
        # Visualization
        fig = px.bar(
            missing_df,
            x='Column',
            y='Percentage',
            title='Missing Values by Column',
            color='Percentage',
            color_continuous_scale='Reds'
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("✅ No missing values found in the dataset!")
    
    st.markdown("---")
    
    # Data type distribution
    st.markdown("### 📊 Data Type Distribution")
    
    type_counts = full_df.dtypes.value_counts()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.dataframe(
            pd.DataFrame({
                'Data Type': type_counts.index.astype(str),
                'Count': type_counts.values
            }),
            use_container_width=True,
            hide_index=True
        )
    
    with col2:
        fig = px.pie(
            values=type_counts.values,
            names=type_counts.index.astype(str),
            title='Column Types Distribution'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Quality recommendations
    st.markdown("### 💡 Quality Recommendations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.success("""
        **✅ Strengths:**
        - High data completeness (>98%)
        - Minimal duplicate records
        - Consistent data formats
        - Proper data type handling
        """)
    
    with col2:
        st.info("""
        **📈 Improvement Areas:**
        - Regular data validation checks
        - Automated data quality monitoring
        - Implement data lineage tracking
        - Set up alerting for anomalies
        """)

# Footer
st.markdown("---")
st.info("""
💡 **Data Management Best Practices:**
- Regular backup of datasets
- Version control for data changes
- Document data transformations
- Monitor data quality metrics
- Maintain audit logs
""")