"""
Helper module for making predictions in Streamlit
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Any
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))


def prepare_input_for_prediction(inputs: Dict, fe_artifacts: Dict) -> pd.DataFrame:
    """
    Prepare input data for prediction by applying feature engineering
    
    Args:
        inputs: Dictionary with raw input values
        fe_artifacts: Feature engineering artifacts (scaler, encoders, feature names)
    
    Returns:
        DataFrame ready for prediction
    """
    # Create DataFrame
    input_df = pd.DataFrame([inputs])
    
    # Get components
    scaler = fe_artifacts['scaler']
    label_encoders = fe_artifacts['label_encoders']
    final_features = fe_artifacts['final_features']
    
    # Step 1: Create derived features (same as training)
    df_featured = create_derived_features(input_df)
    
    # Step 2: Encode categorical features
    df_encoded = encode_categorical_features(df_featured, label_encoders)
    
    # Step 3: Select and order features to match training
    # Get only numerical features that were scaled during training
    feature_cols = [col for col in final_features if col in df_encoded.columns]
    
    # Create final dataframe with correct features
    # Ensure the order of columns matches what the model/scaler expects
    # 'final_features' should have the correct order from training
    X_final = pd.DataFrame(columns=final_features, index=df_encoded.index)
    
    # Fill in the values from the encoded dataframe
    for col in feature_cols:
        if col in df_encoded:
            X_final[col] = df_encoded[col]

    # Handle any potential NaNs created by re-indexing (e.g., if a feature is missing)
    X_final.fillna(0, inplace=True) # Or use a more sophisticated imputation if needed

    # Step 4: Scale numerical features
    # Identify which columns need scaling (were scaled during training)
    numerical_cols = X_final.select_dtypes(include=[np.number]).columns.tolist()
    
    # Scale using the fitted scaler
    if len(numerical_cols) > 0:
        # Make sure the columns are in the scaler's expected order
        # Get the feature names the scaler was fitted on
        scaler_features = scaler.feature_names_in_
        
        # Select and reorder the numerical columns to match the scaler
        num_cols_to_scale = [col for col in scaler_features if col in X_final.columns]
        
        if len(num_cols_to_scale) > 0:
             X_final[num_cols_to_scale] = scaler.transform(X_final[num_cols_to_scale])
    
    # Return only the final features the model expects
    return X_final[final_features]


def create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features (same logic as feature_engineering.py)
    """
    df_featured = df.copy()
    
    # Financial Ratios
    if 'current_emi_amount' in df.columns and 'monthly_salary' in df.columns:
        df_featured['dti_ratio'] = (df_featured['current_emi_amount'] / 
                                    df_featured['monthly_salary']).clip(0, 1)
    
    # Total Expenses
    expense_cols = ['monthly_rent', 'school_fees', 'college_fees', 
                    'travel_expenses', 'groceries_utilities', 'other_monthly_expenses']
    if all(col in df.columns for col in expense_cols):
        df_featured['total_monthly_expenses'] = df_featured[expense_cols].sum(axis=1)
        
        if 'monthly_salary' in df.columns:
            df_featured['eti_ratio'] = (df_featured['total_monthly_expenses'] / 
                                        df_featured['monthly_salary']).clip(0, 2)
        
        # Individual expense ratios
        for col in expense_cols:
            if col in df.columns and 'monthly_salary' in df.columns:
                df_featured[f'{col}_ratio'] = (df_featured[col] / 
                                                df_featured['monthly_salary']).clip(0, 1)
    
    # Disposable Income
    if 'monthly_salary' in df.columns and 'total_monthly_expenses' in df_featured.columns:
        df_featured['disposable_income'] = (df_featured['monthly_salary'] - 
                                            df_featured['total_monthly_expenses'] - 
                                            df_featured.get('current_emi_amount', 0))
        df_featured['disposable_income'] = df_featured['disposable_income'].clip(lower=0)
        
        df_featured['disposable_income_ratio'] = (df_featured['disposable_income'] / 
                                                    df_featured['monthly_salary']).clip(0, 1)
    
    # Savings Ratio
    if 'bank_balance' in df.columns and 'monthly_salary' in df.columns:
        df_featured['savings_ratio'] = (df_featured['bank_balance'] / 
                                        (df_featured['monthly_salary'] * 6)).clip(0, 2)
    
    # Emergency Fund Coverage
    if 'emergency_fund' in df.columns and 'total_monthly_expenses' in df_featured.columns:
        df_featured['emergency_months_coverage'] = (df_featured['emergency_fund'] / 
                                                    (df_featured['total_monthly_expenses'] + 1))
        df_featured['emergency_months_coverage'] = df_featured['emergency_months_coverage'].clip(0, 24)
    
    # Total Liquid Assets
    if 'bank_balance' in df.columns and 'emergency_fund' in df.columns:
        df_featured['total_liquid_assets'] = (df_featured['bank_balance'] + 
                                              df_featured['emergency_fund'])
    
    # Credit Score Features
    if 'credit_score' in df.columns:
        df_featured['credit_score_normalized'] = (df_featured['credit_score'] - 300) / (850 - 300)
        
        # -------------------------------------------------------------------
        # !! START: FIX - ADDED MISSING FEATURE !!
        # NOTE: Replace these bins and labels with the EXACT ones from your training
        # -------------------------------------------------------------------
        credit_bins = [0, 579, 669, 739, 799, 850]
        credit_labels = ['Poor', 'Fair', 'Good', 'Very Good', 'Excellent']
        df_featured['credit_category'] = pd.cut(df_featured['credit_score'], 
                                                bins=credit_bins, 
                                                labels=credit_labels, 
                                                right=True)
        # Convert to string to match training data type before encoding
        df_featured['credit_category'] = df_featured['credit_category'].astype(str)

    # Risk Score
    if all(col in df_featured.columns for col in ['dti_ratio', 'eti_ratio', 'credit_score_normalized']):
        df_featured['risk_score'] = (
            (1 - df_featured['dti_ratio']) * 0.3 +
            (1 - df_featured['eti_ratio']) * 0.3 +
            df_featured['credit_score_normalized'] * 0.4
        )
    
    # Loan Request Features
    if all(col in df.columns for col in ['requested_amount', 'requested_tenure']):
        monthly_rate = 0.10 / 12
        df_featured['estimated_monthly_emi'] = (
            df_featured['requested_amount'] * monthly_rate * (1 + monthly_rate) ** df_featured['requested_tenure']
        ) / ((1 + monthly_rate) ** df_featured['requested_tenure'] - 1)
        
        df_featured['estimated_monthly_emi'] = df_featured['estimated_monthly_emi'].replace([np.inf, -np.inf], 0)
        df_featured['estimated_monthly_emi'] = df_featured['estimated_monthly_emi'].fillna(0)
        
        if 'monthly_salary' in df.columns:
            df_featured['loan_to_annual_income'] = (df_featured['requested_amount'] / 
                                                    (df_featured['monthly_salary'] * 12)).clip(0, 10)
        
        if 'current_emi_amount' in df.columns and 'monthly_salary' in df.columns:
            df_featured['estimated_new_dti'] = (
                (df_featured['current_emi_amount'] + df_featured['estimated_monthly_emi']) / 
                df_featured['monthly_salary']
            ).clip(0, 1.5)
    
    # Age Features
    if 'age' in df.columns:
        df_featured['age_normalized'] = (df_featured['age'] - 25) / (60 - 25)

        # -------------------------------------------------------------------
        # !! START: FIX - ADDED MISSING FEATURE !!
        # NOTE: Replace these bins and labels with the EXACT ones from your training
        # -------------------------------------------------------------------
        age_bins = [0, 30, 40, 50, 60, 100]
        age_labels = ['18-30', '31-40', '41-50', '51-60', '60+']
        df_featured['age_group'] = pd.cut(df_featured['age'], 
                                          bins=age_bins, 
                                          labels=age_labels, 
                                          right=True)
        # Convert to string to match training data type before encoding
        df_featured['age_group'] = df_featured['age_group'].astype(str)
        
    # Employment Stability
    if 'years_of_employment' in df.columns:
        df_featured['employment_stability'] = df_featured['years_of_employment'].clip(0, 20) / 20
    
    # Dependents Ratio
    if 'dependents' in df.columns and 'family_size' in df.columns:
        df_featured['dependents_ratio'] = (df_featured['dependents'] / 
                                           (df_featured['family_size'] + 1)).clip(0, 1)
    
    # Interaction Features
    if 'monthly_salary' in df.columns and 'credit_score_normalized' in df_featured.columns:
        salary_normalized = (df_featured['monthly_salary'] - 15000) / (200000 - 15000)
        df_featured['salary_credit_interaction'] = salary_normalized * df_featured['credit_score_normalized']
    
    if 'eti_ratio' in df_featured.columns and 'savings_ratio' in df_featured.columns:
        df_featured['frugality_score'] = (
            (1 - df_featured['eti_ratio']) * df_featured['savings_ratio']
        ).clip(0, 2)
    
    if 'age' in df.columns and 'years_of_employment' in df.columns:
        df_featured['experience_ratio'] = (df_featured['years_of_employment'] / 
                                           df_featured['age']).clip(0, 1)
    
    return df_featured


def encode_categorical_features(df: pd.DataFrame, label_encoders: Dict) -> pd.DataFrame:
    """
    Encode categorical features using fitted encoders
    """
    df_encoded = df.copy()
    
    for col, encoder in label_encoders.items():
        if col in df_encoded.columns:
            try:
                # First, ensure the column is of string type, as encoders expect strings
                df_encoded[col] = df_encoded[col].astype(str)
                
                # Handle unseen categories
                # Replace unseen values with the first known class (or another placeholder)
                known_classes = set(encoder.classes_)
                df_encoded[col] = df_encoded[col].apply(
                    lambda x: x if x in known_classes else encoder.classes_[0]
                )
                
                # Now transform
                df_encoded[col] = encoder.transform(df_encoded[col])
            except Exception as e:
                print(f"Warning: Could not encode {col}: {str(e)}")
                # Set to a default value (e.g., 0 or np.nan) if encoding fails
                df_encoded[col] = 0 
    
    return df_encoded