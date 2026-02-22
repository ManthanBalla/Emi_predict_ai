"""
EMI Amount Prediction Page
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from streamlit_app.utils.streamlit_helpers import (
    load_models, load_feature_engineering_artifacts,
    create_input_form, calculate_financial_summary,
    display_financial_summary, display_emi_result,
    display_metric_card, format_currency
)
from streamlit_app.utils.prediction_helper import prepare_input_for_prediction

st.set_page_config(page_title="EMI Amount Prediction", page_icon="💰", layout="wide")

st.title("💰 EMI Amount Prediction")
st.markdown("Calculate your maximum eligible EMI amount")

# Load models
cls_model, reg_model, cls_metadata, reg_metadata = load_models()
fe_artifacts = load_feature_engineering_artifacts()

if reg_model is None:
    st.error("❌ Models not loaded. Please train models first.")
    st.stop()

# Display model info
with st.expander("ℹ️ Model Information"):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Model:** {reg_metadata['model_name']}")
        st.markdown(f"**RMSE:** ₹{reg_metadata['rmse']:.2f}")
    with col2:
        st.markdown(f"**MAE:** ₹{reg_metadata['metrics']['mae']:.2f}")
        st.markdown(f"**R² Score:** {reg_metadata['metrics']['r2_score']:.4f}")

st.markdown("---")

# Input form
with st.form("amount_form"):
    inputs = create_input_form()
    
    st.markdown("---")
    submitted = st.form_submit_button("💰 Calculate Maximum EMI", use_container_width=True)

if submitted:
    with st.spinner("Calculating maximum eligible EMI..."):
        # Calculate financial summary
        summary = calculate_financial_summary(inputs)
        
        # Display summary
        display_financial_summary(summary)
        
        st.markdown("---")
        
        try:
            # Prepare input for prediction
            X_input = prepare_input_for_prediction(inputs, fe_artifacts)
            
            # Make prediction
            predicted_emi = reg_model.predict(X_input)[0]
            
            # Ensure positive prediction
            predicted_emi = max(predicted_emi, 0)
            
            # Display result
            st.markdown("## 💰 Prediction Result")
            display_emi_result(predicted_emi, inputs['emi_scenario'])
            
            # EMI Breakdown
            st.markdown("---")
            st.markdown("### 📊 EMI Analysis")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                monthly_commitment = predicted_emi + inputs['current_emi_amount']
                display_metric_card(
                    "Total Monthly EMI",
                    format_currency(monthly_commitment),
                    "including existing",
                    "#3498db"
                )
            
            with col2:
                new_dti = (monthly_commitment / inputs['monthly_salary']) * 100
                color = "#2ecc71" if new_dti < 40 else "#e74c3c"
                display_metric_card(
                    "New DTI Ratio",
                    f"{new_dti:.1f}%",
                    "after new EMI",
                    color
                )
            
            with col3:
                remaining_income = inputs['monthly_salary'] - summary['total_expenses'] - monthly_commitment
                display_metric_card(
                    "Remaining Income",
                    format_currency(remaining_income),
                    "after all EMIs",
                    "#9b59b6"
                )
            
            with col4:
                affordability = (predicted_emi / inputs['monthly_salary']) * 100
                display_metric_card(
                    "Affordability",
                    f"{affordability:.1f}%",
                    "of monthly salary",
                    "#e67e22"
                )
            
            # EMI Calculator
            st.markdown("---")
            st.markdown("### 🧮 EMI Calculator")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Loan Details")
                loan_amount = st.number_input(
                    "Loan Amount (₹)", 
                    min_value=10000, 
                    max_value=5000000, 
                    value=int(inputs['requested_amount']),
                    step=10000
                )
                
                interest_rate = st.slider(
                    "Annual Interest Rate (%)", 
                    min_value=6.0, 
                    max_value=18.0, 
                    value=10.0, 
                    step=0.5
                )
                
                tenure_months = st.slider(
                    "Tenure (months)", 
                    min_value=6, 
                    max_value=84, 
                    value=int(inputs['requested_tenure'])
                )
            
            with col2:
                st.markdown("#### Calculated EMI")
                
                # EMI Calculation
                monthly_rate = interest_rate / (12 * 100)
                if monthly_rate > 0:
                    emi = (loan_amount * monthly_rate * (1 + monthly_rate) ** tenure_months) / \
                          ((1 + monthly_rate) ** tenure_months - 1)
                else:
                    emi = loan_amount / tenure_months
                
                total_payment = emi * tenure_months
                total_interest = total_payment - loan_amount
                
                st.markdown(f"**Monthly EMI:** {format_currency(emi)}")
                st.markdown(f"**Total Payment:** {format_currency(total_payment)}")
                st.markdown(f"**Total Interest:** {format_currency(total_interest)}")
                st.markdown(f"**Principal Amount:** {format_currency(loan_amount)}")
                
                # Comparison with predicted
                if emi <= predicted_emi:
                    st.success(f"✅ This EMI ({format_currency(emi)}) is within your eligible limit!")
                else:
                    st.warning(f"⚠️ This EMI ({format_currency(emi)}) exceeds your eligible limit ({format_currency(predicted_emi)})")
            
            # Payment Schedule Preview
            st.markdown("---")
            st.markdown("### 📅 Payment Schedule Preview (First 12 Months)")
            
            schedule_data = []
            remaining_principal = loan_amount
            
            for month in range(1, min(13, tenure_months + 1)):
                interest_payment = remaining_principal * monthly_rate
                principal_payment = emi - interest_payment
                remaining_principal -= principal_payment
                
                schedule_data.append({
                    'Month': month,
                    'EMI': emi,
                    'Principal': principal_payment,
                    'Interest': interest_payment,
                    'Balance': remaining_principal
                })
            
            schedule_df = pd.DataFrame(schedule_data)
            
            # Format currency columns
            for col in ['EMI', 'Principal', 'Interest', 'Balance']:
                schedule_df[col] = schedule_df[col].apply(lambda x: f"₹{x:,.2f}")
            
            st.dataframe(schedule_df, use_container_width=True, hide_index=True)
            
            # Visualization
            st.markdown("---")
            st.markdown("### 📊 Principal vs Interest Breakdown")
            
            # Create full schedule for visualization
            full_schedule = []
            remaining = loan_amount
            for month in range(1, tenure_months + 1):
                interest = remaining * monthly_rate
                principal = emi - interest
                remaining -= principal
                full_schedule.append({
                    'Month': month,
                    'Principal': principal,
                    'Interest': interest
                })
            
            schedule_viz_df = pd.DataFrame(full_schedule)
            
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                x=schedule_viz_df['Month'],
                y=schedule_viz_df['Principal'],
                name='Principal',
                marker_color='#2ecc71'
            ))
            
            fig.add_trace(go.Bar(
                x=schedule_viz_df['Month'],
                y=schedule_viz_df['Interest'],
                name='Interest',
                marker_color='#e74c3c'
            ))
            
            fig.update_layout(
                title='Monthly Payment Breakdown',
                xaxis_title='Month',
                yaxis_title='Amount (₹)',
                barmode='stack',
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Recommendations
            st.markdown("---")
            st.markdown("### 💡 Recommendations")
            
            if predicted_emi >= emi:
                st.success(f"""
                **✅ Great News!** Your requested EMI ({format_currency(emi)}) is well within your eligible limit.
                
                **Benefits:**
                - Comfortable monthly payments
                - Maintains healthy DTI ratio
                - Sufficient buffer for emergencies
                
                **You can also consider:**
                - Shorter tenure to save on interest
                - Higher EMI to clear loan faster
                - Additional prepayments when possible
                """)
            else:
                st.warning(f"""
                **⚠️ EMI Exceeds Limit** - Consider adjusting your loan parameters.
                
                **Suggestions:**
                - Reduce loan amount to {format_currency(loan_amount * (predicted_emi / emi))}
                - Increase tenure to {int(tenure_months * (emi / predicted_emi))} months
                - Improve credit score for better terms
                - Make a larger down payment
                """)
            
        except Exception as e:
            st.error(f"❌ Prediction error: {str(e)}")
            st.exception(e)

# Tips Section
st.markdown("---")
st.markdown("### 💡 EMI Planning Tips")

col1, col2, col3 = st.columns(3)

with col1:
    st.info("""
    **📊 Optimal DTI Ratio**
    
    Keep your total EMI below 40% of monthly income for financial stability.
    """)

with col2:
    st.info("""
    **💰 Emergency Fund**
    
    Maintain 6 months of expenses as emergency fund before taking new loans.
    """)

with col3:
    st.info("""
    **🎯 Prepayment Strategy**
    
    Consider prepaying during the early years to save maximum interest.
    """)

# Footer
st.markdown("---")
st.success("💡 **Pro Tip:** Choose the shortest tenure you can comfortably afford to minimize interest payments!")