"""
EMI Eligibility Prediction Page
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from streamlit_app.utils.streamlit_helpers import (
    load_models, load_feature_engineering_artifacts,
    create_input_form, calculate_financial_summary,
    display_financial_summary, display_eligibility_result,
    display_metric_card
)
from streamlit_app.utils.prediction_helper import prepare_input_for_prediction

st.set_page_config(page_title="EMI Eligibility", page_icon="🎯", layout="wide")

st.title("🎯 EMI Eligibility Prediction")
st.markdown("Determine if you qualify for EMI loan approval")

# Load models
cls_model, reg_model, cls_metadata, reg_metadata = load_models()
fe_artifacts = load_feature_engineering_artifacts()

if cls_model is None:
    st.error("❌ Models not loaded. Please train models first.")
    st.stop()

# Display model info
with st.expander("ℹ️ Model Information"):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Model:** {cls_metadata['model_name']}")
        st.markdown(f"**Accuracy:** {cls_metadata['accuracy']*100:.2f}%")
    with col2:
        st.markdown(f"**Precision:** {cls_metadata['metrics']['precision_weighted']*100:.2f}%")
        st.markdown(f"**F1-Score:** {cls_metadata['metrics']['f1_weighted']*100:.2f}%")

st.markdown("---")

# Input form
with st.form("eligibility_form"):
    inputs = create_input_form()
    
    st.markdown("---")
    submitted = st.form_submit_button("🎯 Check Eligibility", use_container_width=True)

if submitted:
    with st.spinner("Analyzing financial profile..."):
        # Calculate financial summary
        summary = calculate_financial_summary(inputs)
        
        # Display summary
        display_financial_summary(summary)
        
        st.markdown("---")
        
        try:
            # Prepare input for prediction
            X_input = prepare_input_for_prediction(inputs, fe_artifacts)
            
            # Make prediction
            prediction = cls_model.predict(X_input)[0]
            probabilities = cls_model.predict_proba(X_input)[0]
            
            # Map prediction to label
            label_mapping = {0: 'Eligible', 1: 'High_Risk', 2: 'Not_Eligible'}
            eligibility = label_mapping[prediction]
            confidence = probabilities[prediction]
            
            # Display result
            st.markdown("## 📋 Assessment Result")
            display_eligibility_result(eligibility, confidence)
            
            # Display probability breakdown
            st.markdown("### 📊 Probability Breakdown")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                display_metric_card(
                    "✅ Eligible",
                    f"{probabilities[0]*100:.1f}%",
                    "probability",
                    "#2ecc71"
                )
            
            with col2:
                display_metric_card(
                    "⚠️ High Risk",
                    f"{probabilities[1]*100:.1f}%",
                    "probability",
                    "#f39c12"
                )
            
            with col3:
                display_metric_card(
                    "❌ Not Eligible",
                    f"{probabilities[2]*100:.1f}%",
                    "probability",
                    "#e74c3c"
                )
            
            # Recommendations
            st.markdown("---")
            st.markdown("### 💡 Recommendations")
            
            if eligibility == "Eligible":
                st.success("""
                **✅ Congratulations!** You are eligible for the EMI loan.
                
                **Next Steps:**
                - Proceed to EMI Amount Prediction to find your maximum eligible amount
                - Review the loan terms and conditions
                - Submit your formal application
                """)
            
            elif eligibility == "High_Risk":
                st.warning("""
                **⚠️ High Risk Profile** - Your application may require additional review.
                
                **Suggestions to improve:**
                - Reduce existing EMI obligations if possible
                - Increase your credit score (current: {})
                - Consider reducing the requested loan amount
                - Build emergency fund for better financial stability
                """.format(inputs['credit_score']))
            
            else:
                st.error("""
                **❌ Not Eligible** - Based on current financial profile, we cannot approve the loan.
                
                **Areas to improve:**
                - **Credit Score:** Target above 650 (current: {})
                - **Debt-to-Income:** Keep below 40% (current: {:.1f}%)
                - **Income:** Increase monthly income if possible
                - **Existing EMIs:** Pay off current loans to improve eligibility
                """.format(inputs['credit_score'], summary['dti_ratio']))
            
        except Exception as e:
            st.error(f"❌ Prediction error: {str(e)}")
            st.exception(e)

# Footer
st.markdown("---")
st.info("💡 **Tip:** Maintain a credit score above 700 and keep your DTI ratio below 40% for better eligibility.")