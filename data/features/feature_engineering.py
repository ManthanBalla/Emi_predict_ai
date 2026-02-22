"""
Feature Engineering Module for EMIPredict AI Platform
Creates derived features, performs encoding and scaling
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
import joblib
from typing import Tuple, Dict, List
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.utils.config import (
    CATEGORICAL_FEATURES, NUMERICAL_FEATURES,
    CLASSIFICATION_TARGET, REGRESSION_TARGET,
    TRAIN_SIZE, VALIDATION_SIZE, TEST_SIZE, RANDOM_STATE,
    TRAIN_DATA_PATH, TEST_DATA_PATH, VALIDATION_DATA_PATH,
    ENGINEERED_FEATURES_PATH
)
from src.utils.helpers import setup_logger, timer


class FeatureEngineer:
    """
    Feature Engineering Pipeline
    """
    
    def __init__(self):
        """Initialize Feature Engineer"""
        self.logger = setup_logger('FeatureEngineer')
        
        # Scalers and encoders
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.target_encoder = None
        
        # Feature names
        self.original_features = []
        self.engineered_features = []
        self.final_features = []
        
        self.logger.info("✅ FeatureEngineer initialized")
    
    @timer
    def create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create derived financial features
        
        Args:
            df: Input DataFrame
        
        Returns:
            DataFrame with derived features
        """
        self.logger.info("\n🔧 Creating Derived Features...")
        
        df_featured = df.copy()
        feature_count = 0
        
        # 1. Financial Ratios
        self.logger.info("   💰 Creating Financial Ratios...")
        
        # Debt-to-Income Ratio (DTI)
        if 'current_emi_amount' in df.columns and 'monthly_salary' in df.columns:
            df_featured['dti_ratio'] = (df_featured['current_emi_amount'] / 
                                        df_featured['monthly_salary']).clip(0, 1)
            feature_count += 1
        
        # Total Expenses
        expense_cols = ['monthly_rent', 'school_fees', 'college_fees', 
                       'travel_expenses', 'groceries_utilities', 'other_monthly_expenses']
        if all(col in df.columns for col in expense_cols):
            df_featured['total_monthly_expenses'] = df_featured[expense_cols].sum(axis=1)
            feature_count += 1
            
            # Expense-to-Income Ratio (ETI)
            if 'monthly_salary' in df.columns:
                df_featured['eti_ratio'] = (df_featured['total_monthly_expenses'] / 
                                           df_featured['monthly_salary']).clip(0, 2)
                feature_count += 1
            
            # Individual expense ratios
            for col in expense_cols:
                if col in df.columns and 'monthly_salary' in df.columns:
                    df_featured[f'{col}_ratio'] = (df_featured[col] / 
                                                  df_featured['monthly_salary']).clip(0, 1)
                    feature_count += 1
        
        # Disposable Income
        if 'monthly_salary' in df.columns and 'total_monthly_expenses' in df_featured.columns:
            df_featured['disposable_income'] = (df_featured['monthly_salary'] - 
                                               df_featured['total_monthly_expenses'] - 
                                               df_featured.get('current_emi_amount', 0))
            df_featured['disposable_income'] = df_featured['disposable_income'].clip(lower=0)
            feature_count += 1
            
            # Disposable Income Ratio
            df_featured['disposable_income_ratio'] = (df_featured['disposable_income'] / 
                                                     df_featured['monthly_salary']).clip(0, 1)
            feature_count += 1
        
        # 2. Savings and Emergency Fund Features
        self.logger.info("   💵 Creating Savings Features...")
        
        # Savings Ratio (6 months coverage)
        if 'bank_balance' in df.columns and 'monthly_salary' in df.columns:
            df_featured['savings_ratio'] = (df_featured['bank_balance'] / 
                                           (df_featured['monthly_salary'] * 6)).clip(0, 2)
            feature_count += 1
        
        # Emergency Fund Coverage (months)
        if 'emergency_fund' in df.columns and 'total_monthly_expenses' in df_featured.columns:
            df_featured['emergency_months_coverage'] = (df_featured['emergency_fund'] / 
                                                       (df_featured['total_monthly_expenses'] + 1))
            df_featured['emergency_months_coverage'] = df_featured['emergency_months_coverage'].clip(0, 24)
            feature_count += 1
        
        # Total Liquid Assets
        if 'bank_balance' in df.columns and 'emergency_fund' in df.columns:
            df_featured['total_liquid_assets'] = (df_featured['bank_balance'] + 
                                                 df_featured['emergency_fund'])
            feature_count += 1
        
        # 3. Credit and Risk Features
        self.logger.info("   📊 Creating Credit Risk Features...")
        
        # Credit Score Category
        if 'credit_score' in df.columns:
            df_featured['credit_category'] = pd.cut(
                df_featured['credit_score'],
                bins=[0, 580, 670, 740, 800, 850],
                labels=['Poor', 'Fair', 'Good', 'Very Good', 'Excellent']
            )
            
            # Credit score normalized (0-1)
            df_featured['credit_score_normalized'] = (df_featured['credit_score'] - 300) / (850 - 300)
            feature_count += 2
        
        # Combined Risk Score
        if all(col in df_featured.columns for col in ['dti_ratio', 'eti_ratio', 
                                                       'credit_score_normalized']):
            df_featured['risk_score'] = (
                (1 - df_featured['dti_ratio']) * 0.3 +
                (1 - df_featured['eti_ratio']) * 0.3 +
                df_featured['credit_score_normalized'] * 0.4
            )
            feature_count += 1
        
        # 4. Loan Request Features
        self.logger.info("   🎯 Creating Loan Request Features...")
        
        # EMI Affordability based on requested amount and tenure
        if all(col in df.columns for col in ['requested_amount', 'requested_tenure']):
            # Simple EMI calculation (assuming 10% annual interest)
            monthly_rate = 0.10 / 12
            df_featured['estimated_monthly_emi'] = (
                df_featured['requested_amount'] * monthly_rate * 
                (1 + monthly_rate) ** df_featured['requested_tenure']
            ) / ((1 + monthly_rate) ** df_featured['requested_tenure'] - 1)
            
            # Replace inf and nan with 0
            df_featured['estimated_monthly_emi'] = df_featured['estimated_monthly_emi'].replace([np.inf, -np.inf], 0)
            df_featured['estimated_monthly_emi'] = df_featured['estimated_monthly_emi'].fillna(0)
            feature_count += 1
            
            # Loan-to-Income Ratio
            if 'monthly_salary' in df.columns:
                df_featured['loan_to_annual_income'] = (df_featured['requested_amount'] / 
                                                       (df_featured['monthly_salary'] * 12)).clip(0, 10)
                feature_count += 1
            
            # Estimated New DTI (after loan)
            if 'current_emi_amount' in df.columns and 'monthly_salary' in df.columns:
                df_featured['estimated_new_dti'] = (
                    (df_featured['current_emi_amount'] + df_featured['estimated_monthly_emi']) / 
                    df_featured['monthly_salary']
                ).clip(0, 1.5)
                feature_count += 1
        
        # 5. Demographic Features
        self.logger.info("   👥 Creating Demographic Features...")
        
        # Age Groups
        if 'age' in df.columns:
            df_featured['age_group'] = pd.cut(
                df_featured['age'],
                bins=[0, 30, 40, 50, 100],
                labels=['Young', 'Middle', 'Senior', 'Veteran']
            )
            
            # Age normalized
            df_featured['age_normalized'] = (df_featured['age'] - 25) / (60 - 25)
            feature_count += 2
        
        # Employment Stability Score
        if 'years_of_employment' in df.columns:
            df_featured['employment_stability'] = df_featured['years_of_employment'].clip(0, 20) / 20
            feature_count += 1
        
        # Dependents Ratio
        if 'dependents' in df.columns and 'family_size' in df.columns:
            df_featured['dependents_ratio'] = (df_featured['dependents'] / 
                                              (df_featured['family_size'] + 1)).clip(0, 1)
            feature_count += 1
        
        # 6. Interaction Features
        self.logger.info("   🔗 Creating Interaction Features...")
        
        # High Salary + Good Credit
        if 'monthly_salary' in df.columns and 'credit_score' in df.columns:
            salary_normalized = (df_featured['monthly_salary'] - 15000) / (200000 - 15000)
            credit_normalized = df_featured['credit_score_normalized']
            df_featured['salary_credit_interaction'] = salary_normalized * credit_normalized
            feature_count += 1
        
        # Low Expenses + High Savings
        if 'eti_ratio' in df_featured.columns and 'savings_ratio' in df_featured.columns:
            df_featured['frugality_score'] = (
                (1 - df_featured['eti_ratio']) * df_featured['savings_ratio']
            ).clip(0, 2)
            feature_count += 1
        
        # Age + Experience Interaction
        if 'age' in df.columns and 'years_of_employment' in df.columns:
            df_featured['experience_ratio'] = (df_featured['years_of_employment'] / 
                                              df_featured['age']).clip(0, 1)
            feature_count += 1
        
        self.logger.info(f"   ✅ Created {feature_count} derived features")
        
        return df_featured
    
    @timer
    def encode_categorical_features(self, df: pd.DataFrame, 
                                    fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical features using Label Encoding
        
        Args:
            df: Input DataFrame
            fit: Whether to fit the encoders (True for training data)
        
        Returns:
            DataFrame with encoded features
        """
        self.logger.info("\n🔤 Encoding Categorical Features...")
        
        df_encoded = df.copy()
        
        # Get all categorical columns (including derived ones)
        categorical_cols = df_encoded.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Remove target variables from encoding
        categorical_cols = [col for col in categorical_cols 
                          if col not in [CLASSIFICATION_TARGET, REGRESSION_TARGET]]
        
        encoded_count = 0
        
        for col in categorical_cols:
            if col in df_encoded.columns:
                try:
                    if fit:
                        # Fit and transform
                        self.label_encoders[col] = LabelEncoder()
                        df_encoded[col] = self.label_encoders[col].fit_transform(
                            df_encoded[col].astype(str)
                        )
                    else:
                        # Only transform using fitted encoder
                        if col in self.label_encoders:
                            # Handle unseen categories
                            df_encoded[col] = df_encoded[col].apply(
                                lambda x: x if x in self.label_encoders[col].classes_ 
                                else self.label_encoders[col].classes_[0]
                            )
                            df_encoded[col] = self.label_encoders[col].transform(
                                df_encoded[col].astype(str)
                            )
                    
                    encoded_count += 1
                
                except Exception as e:
                    self.logger.warning(f"   ⚠️  Could not encode {col}: {str(e)}")
        
        self.logger.info(f"   ✅ Encoded {encoded_count} categorical features")
        
        return df_encoded
    
    @timer
    def encode_target_variables(self, df: pd.DataFrame, 
                               fit: bool = True) -> Tuple[pd.DataFrame, Dict]:
        """
        Encode target variables
        
        Args:
            df: Input DataFrame
            fit: Whether to fit the encoder
        
        Returns:
            Tuple of (encoded DataFrame, target mapping)
        """
        self.logger.info("\n🎯 Encoding Target Variables...")
        
        df_encoded = df.copy()
        target_mapping = {}
        
        # Encode classification target
        if CLASSIFICATION_TARGET in df.columns:
            if fit:
                self.target_encoder = LabelEncoder()
                df_encoded[f'{CLASSIFICATION_TARGET}_encoded'] = self.target_encoder.fit_transform(
                    df_encoded[CLASSIFICATION_TARGET]
                )
                target_mapping[CLASSIFICATION_TARGET] = dict(
                    zip(self.target_encoder.classes_, 
                        self.target_encoder.transform(self.target_encoder.classes_))
                )
            else:
                df_encoded[f'{CLASSIFICATION_TARGET}_encoded'] = self.target_encoder.transform(
                    df_encoded[CLASSIFICATION_TARGET]
                )
            
            self.logger.info(f"   ✅ Classification target encoded: {target_mapping.get(CLASSIFICATION_TARGET, {})}")
        
        # Regression target doesn't need encoding (already numerical)
        if REGRESSION_TARGET in df.columns:
            self.logger.info(f"   ✅ Regression target is numerical (no encoding needed)")
        
        return df_encoded, target_mapping
    
    @timer
    def scale_numerical_features(self, df: pd.DataFrame, 
                                 fit: bool = True) -> pd.DataFrame:
        """
        Scale numerical features using StandardScaler
        
        Args:
            df: Input DataFrame
            fit: Whether to fit the scaler
        
        Returns:
            DataFrame with scaled features
        """
        self.logger.info("\n📏 Scaling Numerical Features...")
        
        df_scaled = df.copy()
        
        # Get numerical columns (excluding targets)
        numerical_cols = df_scaled.select_dtypes(include=[np.number]).columns.tolist()
        numerical_cols = [col for col in numerical_cols 
                         if col not in [CLASSIFICATION_TARGET, REGRESSION_TARGET,
                                       f'{CLASSIFICATION_TARGET}_encoded']]
        
        if fit:
            # Fit and transform
            df_scaled[numerical_cols] = self.scaler.fit_transform(df_scaled[numerical_cols])
            self.logger.info(f"   ✅ Fitted and scaled {len(numerical_cols)} numerical features")
        else:
            # Only transform
            df_scaled[numerical_cols] = self.scaler.transform(df_scaled[numerical_cols])
            self.logger.info(f"   ✅ Scaled {len(numerical_cols)} numerical features")
        
        return df_scaled
    
    @timer
    def prepare_features_for_modeling(self, df: pd.DataFrame, 
                                     scale: bool = True) -> Tuple[pd.DataFrame, List[str]]:
        """
        Prepare final feature set for modeling
        
        Args:
            df: Input DataFrame
            scale: Whether to apply scaling
        
        Returns:
            Tuple of (prepared DataFrame, feature names)
        """
        self.logger.info("\n🎯 Preparing Features for Modeling...")
        
        df_prepared = df.copy()
        
        # Remove original categorical columns that have been encoded
        cols_to_drop = []
        for col in df_prepared.columns:
            if df_prepared[col].dtype == 'object' and col not in [CLASSIFICATION_TARGET]:
                cols_to_drop.append(col)
        
        if cols_to_drop:
            df_prepared = df_prepared.drop(columns=cols_to_drop)
            self.logger.info(f"   ✅ Removed {len(cols_to_drop)} original categorical columns")
        
        # Get feature columns (exclude targets)
        feature_cols = [col for col in df_prepared.columns 
                       if col not in [CLASSIFICATION_TARGET, REGRESSION_TARGET,
                                     f'{CLASSIFICATION_TARGET}_encoded']]
        
        self.final_features = feature_cols
        
        self.logger.info(f"   ✅ Final feature set: {len(feature_cols)} features")
        
        return df_prepared, feature_cols
    
    @timer
    def split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets
        
        Args:
            df: Input DataFrame
        
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        self.logger.info("\n✂️  Splitting Data...")
        
        # First split: train+val vs test
        train_val_df, test_df = train_test_split(
            df, 
            test_size=TEST_SIZE, 
            random_state=RANDOM_STATE,
            stratify=df[CLASSIFICATION_TARGET] if CLASSIFICATION_TARGET in df.columns else None
        )
        
        # Second split: train vs val
        val_size_adjusted = VALIDATION_SIZE / (TRAIN_SIZE + VALIDATION_SIZE)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_size_adjusted,
            random_state=RANDOM_STATE,
            stratify=train_val_df[CLASSIFICATION_TARGET] if CLASSIFICATION_TARGET in train_val_df.columns else None
        )
        
        self.logger.info(f"   ✅ Train set: {len(train_df):,} samples ({len(train_df)/len(df)*100:.1f}%)")
        self.logger.info(f"   ✅ Validation set: {len(val_df):,} samples ({len(val_df)/len(df)*100:.1f}%)")
        self.logger.info(f"   ✅ Test set: {len(test_df):,} samples ({len(test_df)/len(df)*100:.1f}%)")
        
        return train_df, val_df, test_df
    
    @timer
    def transform_pipeline(self, df: pd.DataFrame, 
                          fit: bool = True) -> pd.DataFrame:
        """
        Complete feature engineering pipeline
        
        Args:
            df: Input DataFrame
            fit: Whether to fit transformers (True for training data)
        
        Returns:
            Transformed DataFrame
        """
        self.logger.info("\n" + "="*80)
        self.logger.info("🔧 FEATURE ENGINEERING PIPELINE")
        self.logger.info("="*80)
        
        # Step 1: Create derived features
        df_transformed = self.create_derived_features(df)
        
        # Step 2: Encode categorical features
        df_transformed = self.encode_categorical_features(df_transformed, fit=fit)
        
        # Step 3: Encode target variables
        df_transformed, target_mapping = self.encode_target_variables(df_transformed, fit=fit)
        
        # Step 4: Scale numerical features
        df_transformed = self.scale_numerical_features(df_transformed, fit=fit)
        
        # Step 5: Prepare final features
        df_transformed, feature_names = self.prepare_features_for_modeling(df_transformed)
        
        self.logger.info("\n" + "="*80)
        self.logger.info("✅ FEATURE ENGINEERING COMPLETED")
        self.logger.info("="*80)
        
        return df_transformed
    
    def save_artifacts(self, filepath: str) -> bool:
        """
        Save feature engineering artifacts
        
        Args:
            filepath: Path to save artifacts
        
        Returns:
            Success status
        """
        try:
            artifacts = {
                'scaler': self.scaler,
                'label_encoders': self.label_encoders,
                'target_encoder': self.target_encoder,
                'final_features': self.final_features
            }
            
            joblib.dump(artifacts, filepath)
            self.logger.info(f"✅ Feature engineering artifacts saved: {filepath}")
            return True
        
        except Exception as e:
            self.logger.error(f"❌ Error saving artifacts: {str(e)}")
            return False
    
    def load_artifacts(self, filepath: str) -> bool:
        """
        Load feature engineering artifacts
        
        Args:
            filepath: Path to load artifacts from
        
        Returns:
            Success status
        """
        try:
            artifacts = joblib.load(filepath)
            
            self.scaler = artifacts['scaler']
            self.label_encoders = artifacts['label_encoders']
            self.target_encoder = artifacts['target_encoder']
            self.final_features = artifacts['final_features']
            
            self.logger.info(f"✅ Feature engineering artifacts loaded: {filepath}")
            return True
        
        except Exception as e:
            self.logger.error(f"❌ Error loading artifacts: {str(e)}")
            return False


# Example usage and testing
if __name__ == "__main__":
    from src.data.data_loader import DataLoader
    from src.data.data_cleaner import DataCleaner
    
    print("="*80)
    print("EMIPredict AI - Feature Engineering Module")
    print("="*80)
    
    # Load and clean data
    loader = DataLoader()
    df = loader.load_data()
    
    cleaner = DataCleaner()
    df_cleaned = cleaner.clean_data(df)
    
    # Initialize feature engineer
    engineer = FeatureEngineer()
    
    # Split data first
    print("\n✂️  Splitting data into train/val/test...")
    train_df, val_df, test_df = engineer.split_data(df_cleaned)
    
    # Transform training data (fit=True)
    print("\n🔧 Transforming training data...")
    train_transformed = engineer.transform_pipeline(train_df, fit=True)
    
    # Transform validation data (fit=False)
    print("\n🔧 Transforming validation data...")
    val_transformed = engineer.transform_pipeline(val_df, fit=False)
    
    # Transform test data (fit=False)
    print("\n🔧 Transforming test data...")
    test_transformed = engineer.transform_pipeline(test_df, fit=False)
    
    # Save transformed datasets
    print("\n💾 Saving transformed datasets...")
    train_transformed.to_csv(TRAIN_DATA_PATH, index=False)
    val_transformed.to_csv(VALIDATION_DATA_PATH, index=False)
    test_transformed.to_csv(TEST_DATA_PATH, index=False)
    
    print(f"   ✅ Training data saved: {TRAIN_DATA_PATH}")
    print(f"   ✅ Validation data saved: {VALIDATION_DATA_PATH}")
    print(f"   ✅ Test data saved: {TEST_DATA_PATH}")
    
    # Save feature engineering artifacts
    artifacts_path = project_root / "models" / "feature_engineering_artifacts.pkl"
    engineer.save_artifacts(str(artifacts_path))
    
    print("\n" + "="*80)
    print("✅ FEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\n📊 Final Feature Count: {len(engineer.final_features)}")
    print(f"📁 Transformed data saved in: {TRAIN_DATA_PATH.parent}")
    print("\n🎯 Ready to proceed with Model Training!")