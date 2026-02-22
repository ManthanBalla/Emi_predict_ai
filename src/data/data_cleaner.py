"""
Data Cleaning Module for EMIPredict AI Platform
Handles missing values, duplicates, outliers, and data quality issues
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.utils.config import (
    CATEGORICAL_FEATURES, NUMERICAL_FEATURES,
    CLASSIFICATION_TARGET, REGRESSION_TARGET,
    MIN_CREDIT_SCORE, MAX_CREDIT_SCORE
)
from src.utils.helpers import (
    setup_logger, timer, print_dataframe_info, 
    detect_outliers_iqr
)


class DataCleaner:
    """
    Class to handle data cleaning operations
    """
    
    def __init__(self):
        """Initialize DataCleaner with logger"""
        self.logger = setup_logger('DataCleaner')
        self.cleaning_report = {
            'original_shape': None,
            'final_shape': None,
            'duplicates_removed': 0,
            'missing_values_handled': {},
            'outliers_detected': {},
            'outliers_handled': {},
            'inconsistencies_fixed': {}
        }
    
    @timer
    def fix_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fix data types for all columns
        
        Args:
            df: Input DataFrame
        
        Returns:
            DataFrame with corrected data types
        """
        self.logger.info("\n🔄 Step 0: Fixing Data Types...")
        
        df_cleaned = df.copy()
        conversions = 0
        
        # Convert numerical columns
        for col in NUMERICAL_FEATURES:
            if col in df_cleaned.columns:
                original_dtype = df_cleaned[col].dtype
                
                if original_dtype == 'object' or original_dtype == 'string':
                    try:
                        df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')
                        conversions += 1
                        self.logger.info(f"   ✅ {col}: Converted from {original_dtype} to numeric")
                    except Exception as e:
                        self.logger.warning(f"   ⚠️  {col}: Could not convert to numeric - {str(e)}")
        
        # Ensure categorical columns are strings
        for col in CATEGORICAL_FEATURES:
            if col in df_cleaned.columns:
                if df_cleaned[col].dtype != 'object':
                    df_cleaned[col] = df_cleaned[col].astype(str)
                    conversions += 1
        
        if conversions > 0:
            self.logger.info(f"   ✅ Converted {conversions} columns to correct data types")
        else:
            self.logger.info("   ✅ All columns have correct data types")
        
        return df_cleaned
    
    @timer
    def clean_data(self, df: pd.DataFrame, 
                   handle_duplicates: bool = True,
                   handle_missing: bool = True,
                   handle_outliers: bool = True,
                   handle_inconsistencies: bool = True) -> pd.DataFrame:
        """
        Main cleaning pipeline
        
        Args:
            df: Input DataFrame
            handle_duplicates: Whether to remove duplicates
            handle_missing: Whether to handle missing values
            handle_outliers: Whether to handle outliers
            handle_inconsistencies: Whether to fix inconsistencies
        
        Returns:
            Cleaned DataFrame
        """
        self.logger.info("\n" + "="*80)
        self.logger.info("🧹 Starting Data Cleaning Process")
        self.logger.info("="*80)
        
        # Store original shape
        self.cleaning_report['original_shape'] = df.shape
        self.logger.info(f"📊 Original Data Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
        
        # Create a copy to avoid modifying original
        df_cleaned = df.copy()
        
        # Step 0: Fix data types first
        df_cleaned = self.fix_data_types(df_cleaned)
        
        # Step 1: Handle duplicates
        if handle_duplicates:
            df_cleaned = self.remove_duplicates(df_cleaned)
        
        # Step 2: Handle missing values
        if handle_missing:
            df_cleaned = self.handle_missing_values(df_cleaned)
        
        # Step 3: Handle inconsistencies
        if handle_inconsistencies:
            df_cleaned = self.fix_data_inconsistencies(df_cleaned)
        
        # Step 4: Handle outliers
        if handle_outliers:
            df_cleaned = self.handle_outliers(df_cleaned)
        
        # Final validation
        df_cleaned = self.validate_data_ranges(df_cleaned)
        
        # Store final shape
        self.cleaning_report['final_shape'] = df_cleaned.shape
        
        # Print summary
        self._print_cleaning_summary()
        
        return df_cleaned
    
    @timer
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove duplicate rows
        
        Args:
            df: Input DataFrame
        
        Returns:
            DataFrame with duplicates removed
        """
        self.logger.info("\n🔍 Step 1: Removing Duplicates...")
        
        initial_count = len(df)
        duplicate_count = df.duplicated().sum()
        
        if duplicate_count > 0:
            self.logger.info(f"   Found {duplicate_count:,} duplicate rows ({(duplicate_count/initial_count)*100:.2f}%)")
            df_cleaned = df.drop_duplicates()
            self.cleaning_report['duplicates_removed'] = duplicate_count
            self.logger.info(f"   ✅ Removed {duplicate_count:,} duplicates")
        else:
            self.logger.info("   ✅ No duplicates found")
            df_cleaned = df
        
        return df_cleaned
    
    @timer
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values using appropriate strategies
        
        Args:
            df: Input DataFrame
        
        Returns:
            DataFrame with missing values handled
        """
        self.logger.info("\n🔧 Step 2: Handling Missing Values...")
        
        df_cleaned = df.copy()
        
        # First, convert numerical columns to proper numeric type
        self.logger.info("   🔄 Converting data types...")
        for col in NUMERICAL_FEATURES:
            if col in df_cleaned.columns:
                try:
                    df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')
                except Exception as e:
                    self.logger.warning(f"   ⚠️  Could not convert {col} to numeric: {str(e)}")
        
        missing_summary = df_cleaned.isnull().sum()
        total_missing = missing_summary.sum()
        
        if total_missing == 0:
            self.logger.info("   ✅ No missing values found")
            return df_cleaned
        
        self.logger.info(f"   Found {total_missing:,} missing values across {(missing_summary > 0).sum()} columns")
        
        # Handle numerical features
        for col in NUMERICAL_FEATURES:
            if col in df_cleaned.columns and df_cleaned[col].isnull().sum() > 0:
                missing_count = df_cleaned[col].isnull().sum()
                
                # Use median for numerical features (robust to outliers)
                median_value = df_cleaned[col].median()
                df_cleaned[col] = df_cleaned[col].fillna(median_value)
                
                self.cleaning_report['missing_values_handled'][col] = {
                    'count': missing_count,
                    'strategy': 'median',
                    'value': median_value
                }
                self.logger.info(f"   ✅ {col}: Filled {missing_count} missing values with median ({median_value:.2f})")
        
        # Handle categorical features
        for col in CATEGORICAL_FEATURES:
            if col in df_cleaned.columns and df_cleaned[col].isnull().sum() > 0:
                missing_count = df_cleaned[col].isnull().sum()
                
                # Use mode for categorical features
                mode_value = df_cleaned[col].mode()[0]
                df_cleaned[col] = df_cleaned[col].fillna(mode_value)
                
                self.cleaning_report['missing_values_handled'][col] = {
                    'count': missing_count,
                    'strategy': 'mode',
                    'value': mode_value
                }
                self.logger.info(f"   ✅ {col}: Filled {missing_count} missing values with mode ({mode_value})")
        
        # Handle target variables if they have missing values
        for target in [CLASSIFICATION_TARGET, REGRESSION_TARGET]:
            if target in df_cleaned.columns and df_cleaned[target].isnull().sum() > 0:
                missing_count = df_cleaned[target].isnull().sum()
                self.logger.warning(f"   ⚠️  {target}: Found {missing_count} missing values - Dropping these rows")
                df_cleaned = df_cleaned.dropna(subset=[target])
                self.cleaning_report['missing_values_handled'][target] = {
                    'count': missing_count,
                    'strategy': 'drop_rows'
                }
        
        return df_cleaned
    
    @timer
    def fix_data_inconsistencies(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fix data inconsistencies and invalid values
        
        Args:
            df: Input DataFrame
        
        Returns:
            DataFrame with inconsistencies fixed
        """
        self.logger.info("\n🔨 Step 3: Fixing Data Inconsistencies...")
        
        df_cleaned = df.copy()
        inconsistencies_fixed = 0
        
        # Fix credit score range
        if 'credit_score' in df_cleaned.columns:
            invalid_scores = ((df_cleaned['credit_score'] < MIN_CREDIT_SCORE) | 
                            (df_cleaned['credit_score'] > MAX_CREDIT_SCORE))
            
            if invalid_scores.sum() > 0:
                self.logger.info(f"   Found {invalid_scores.sum()} invalid credit scores")
                df_cleaned.loc[df_cleaned['credit_score'] < MIN_CREDIT_SCORE, 'credit_score'] = MIN_CREDIT_SCORE
                df_cleaned.loc[df_cleaned['credit_score'] > MAX_CREDIT_SCORE, 'credit_score'] = MAX_CREDIT_SCORE
                self.cleaning_report['inconsistencies_fixed']['credit_score'] = invalid_scores.sum()
                self.logger.info(f"   ✅ Fixed {invalid_scores.sum()} credit scores to valid range")
                inconsistencies_fixed += invalid_scores.sum()
        
        # Fix negative values in financial columns
        financial_cols = ['monthly_salary', 'bank_balance', 'emergency_fund', 
                         'requested_amount', 'current_emi_amount']
        
        for col in financial_cols:
            if col in df_cleaned.columns:
                negative_values = df_cleaned[col] < 0
                
                if negative_values.sum() > 0:
                    self.logger.info(f"   Found {negative_values.sum()} negative values in {col}")
                    df_cleaned.loc[negative_values, col] = df_cleaned.loc[negative_values, col].abs()
                    self.cleaning_report['inconsistencies_fixed'][col] = negative_values.sum()
                    self.logger.info(f"   ✅ Fixed {negative_values.sum()} negative values in {col}")
                    inconsistencies_fixed += negative_values.sum()
        
        # Fix age range (25-60 years as per document)
        if 'age' in df_cleaned.columns:
            invalid_age = (df_cleaned['age'] < 25) | (df_cleaned['age'] > 60)
            
            if invalid_age.sum() > 0:
                self.logger.info(f"   Found {invalid_age.sum()} ages outside valid range (25-60)")
                df_cleaned.loc[df_cleaned['age'] < 25, 'age'] = 25
                df_cleaned.loc[df_cleaned['age'] > 60, 'age'] = 60
                self.cleaning_report['inconsistencies_fixed']['age'] = invalid_age.sum()
                self.logger.info(f"   ✅ Fixed {invalid_age.sum()} ages to valid range")
                inconsistencies_fixed += invalid_age.sum()
        
        # Fix dependents (cannot exceed family size)
        if 'dependents' in df_cleaned.columns and 'family_size' in df_cleaned.columns:
            invalid_dependents = df_cleaned['dependents'] > df_cleaned['family_size']
            
            if invalid_dependents.sum() > 0:
                self.logger.info(f"   Found {invalid_dependents.sum()} cases where dependents > family_size")
                df_cleaned.loc[invalid_dependents, 'dependents'] = df_cleaned.loc[invalid_dependents, 'family_size']
                self.cleaning_report['inconsistencies_fixed']['dependents'] = invalid_dependents.sum()
                self.logger.info(f"   ✅ Fixed {invalid_dependents.sum()} dependent values")
                inconsistencies_fixed += invalid_dependents.sum()
        
        # Fix monthly rent for house owners
        if 'house_type' in df_cleaned.columns and 'monthly_rent' in df_cleaned.columns:
            own_house_with_rent = (df_cleaned['house_type'] == 'Own') & (df_cleaned['monthly_rent'] > 0)
            
            if own_house_with_rent.sum() > 0:
                self.logger.info(f"   Found {own_house_with_rent.sum()} house owners with rent > 0")
                df_cleaned.loc[own_house_with_rent, 'monthly_rent'] = 0
                self.cleaning_report['inconsistencies_fixed']['monthly_rent'] = own_house_with_rent.sum()
                self.logger.info(f"   ✅ Fixed {own_house_with_rent.sum()} rent values for house owners")
                inconsistencies_fixed += own_house_with_rent.sum()
        
        # Standardize categorical values (remove extra spaces, standardize case)
        for col in CATEGORICAL_FEATURES:
            if col in df_cleaned.columns and df_cleaned[col].dtype == 'object':
                df_cleaned[col] = df_cleaned[col].str.strip()
        
        if inconsistencies_fixed == 0:
            self.logger.info("   ✅ No data inconsistencies found")
        else:
            self.logger.info(f"   ✅ Total inconsistencies fixed: {inconsistencies_fixed}")
        
        return df_cleaned
    
    @timer
    def handle_outliers(self, df: pd.DataFrame, 
                       method: str = 'iqr',
                       action: str = 'cap') -> pd.DataFrame:
        """
        Detect and handle outliers
        
        Args:
            df: Input DataFrame
            method: Method to detect outliers ('iqr' or 'zscore')
            action: Action to take ('cap', 'remove', or 'keep')
        
        Returns:
            DataFrame with outliers handled
        """
        self.logger.info(f"\n📊 Step 4: Handling Outliers (Method: {method}, Action: {action})...")
        
        df_cleaned = df.copy()
        
        # Columns to check for outliers
        outlier_check_cols = [
            'monthly_salary', 'bank_balance', 'emergency_fund',
            'current_emi_amount', 'requested_amount'
        ]
        
        total_outliers = 0
        
        for col in outlier_check_cols:
            if col not in df_cleaned.columns:
                continue
            
            if method == 'iqr':
                outliers, stats = detect_outliers_iqr(df_cleaned, col, multiplier=1.5)
                
                if outliers.sum() > 0:
                    total_outliers += outliers.sum()
                    self.cleaning_report['outliers_detected'][col] = {
                        'count': outliers.sum(),
                        'percentage': stats['outlier_percentage'],
                        'lower_bound': stats['lower_bound'],
                        'upper_bound': stats['upper_bound']
                    }
                    
                    self.logger.info(f"   {col}: Found {outliers.sum()} outliers ({stats['outlier_percentage']:.2f}%)")
                    
                    if action == 'cap':
                        # Cap outliers at bounds
                        df_cleaned.loc[df_cleaned[col] < stats['lower_bound'], col] = stats['lower_bound']
                        df_cleaned.loc[df_cleaned[col] > stats['upper_bound'], col] = stats['upper_bound']
                        self.cleaning_report['outliers_handled'][col] = 'capped'
                        self.logger.info(f"      ✅ Capped to range [{stats['lower_bound']:.2f}, {stats['upper_bound']:.2f}]")
                    
                    elif action == 'remove':
                        df_cleaned = df_cleaned[~outliers]
                        self.cleaning_report['outliers_handled'][col] = 'removed'
                        self.logger.info(f"      ✅ Removed {outliers.sum()} outlier rows")
        
        if total_outliers == 0:
            self.logger.info("   ✅ No outliers detected")
        else:
            self.logger.info(f"   📊 Total outliers detected: {total_outliers}")
        
        return df_cleaned
    
    def validate_data_ranges(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Final validation of data ranges
        
        Args:
            df: Input DataFrame
        
        Returns:
            Validated DataFrame
        """
        self.logger.info("\n✔️  Step 5: Final Data Validation...")
        
        df_validated = df.copy()
        validation_issues = 0
        
        # Validate numerical ranges
        validations = {
            'age': (25, 60),
            'credit_score': (MIN_CREDIT_SCORE, MAX_CREDIT_SCORE),
            'monthly_salary': (15000, 200000),
            'years_of_employment': (0, 40),
            'family_size': (1, 10),
            'dependents': (0, 8)
        }
        
        for col, (min_val, max_val) in validations.items():
            if col in df_validated.columns:
                out_of_range = ((df_validated[col] < min_val) | (df_validated[col] > max_val))
                
                if out_of_range.sum() > 0:
                    self.logger.warning(f"   ⚠️  {col}: {out_of_range.sum()} values out of expected range [{min_val}, {max_val}]")
                    validation_issues += out_of_range.sum()
        
        if validation_issues == 0:
            self.logger.info("   ✅ All data ranges validated successfully!")
        else:
            self.logger.warning(f"   ⚠️  Found {validation_issues} validation issues")
        
        return df_validated
    
    def _print_cleaning_summary(self):
        """Print summary of cleaning operations"""
        self.logger.info("\n" + "="*80)
        self.logger.info("📋 DATA CLEANING SUMMARY")
        self.logger.info("="*80)
        
        original_rows, original_cols = self.cleaning_report['original_shape']
        final_rows, final_cols = self.cleaning_report['final_shape']
        
        self.logger.info(f"Original Shape: {original_rows:,} rows × {original_cols} columns")
        self.logger.info(f"Final Shape: {final_rows:,} rows × {final_cols} columns")
        self.logger.info(f"Rows Removed: {original_rows - final_rows:,} ({((original_rows - final_rows)/original_rows)*100:.2f}%)")
        
        self.logger.info(f"\n📊 Cleaning Operations:")
        self.logger.info(f"   Duplicates Removed: {self.cleaning_report['duplicates_removed']:,}")
        self.logger.info(f"   Missing Values Handled: {len(self.cleaning_report['missing_values_handled'])} columns")
        self.logger.info(f"   Inconsistencies Fixed: {sum(self.cleaning_report['inconsistencies_fixed'].values())}")
        self.logger.info(f"   Outliers Detected: {len(self.cleaning_report['outliers_detected'])} columns")
        
        self.logger.info("\n✅ Data cleaning completed successfully!")
        self.logger.info("="*80 + "\n")
    
    def get_cleaning_report(self) -> Dict:
        """
        Get detailed cleaning report
        
        Returns:
            Dictionary containing cleaning report
        """
        return self.cleaning_report


# Example usage and testing
if __name__ == "__main__":
    from data_loader import DataLoader
    
    print("="*80)
    print("EMIPredict AI - Data Cleaner Module")
    print("="*80)
    
    # Load data first
    loader = DataLoader()
    df = loader.load_data()
    
    print("\n" + "="*80)
    print("Original Data Info:")
    print("="*80)
    print_dataframe_info(df, "Original Dataset")
    
    # Initialize cleaner
    cleaner = DataCleaner()
    
    # Clean data
    df_cleaned = cleaner.clean_data(
        df,
        handle_duplicates=True,
        handle_missing=True,
        handle_outliers=True,
        handle_inconsistencies=True
    )
    
    print("\n" + "="*80)
    print("Cleaned Data Info:")
    print("="*80)
    print_dataframe_info(df_cleaned, "Cleaned Dataset")
    
    # Get cleaning report
    report = cleaner.get_cleaning_report()
    
    print("\n✅ Data cleaning test completed!")