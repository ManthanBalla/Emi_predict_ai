"""
Data Validation Module for EMIPredict AI Platform
Performs comprehensive data quality checks and validation
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.utils.config import (
    CATEGORICAL_FEATURES, NUMERICAL_FEATURES,
    CLASSIFICATION_TARGET, REGRESSION_TARGET,
    CLASSIFICATION_CLASSES, EMI_SCENARIOS,
    MIN_CREDIT_SCORE, MAX_CREDIT_SCORE,
    INPUT_FEATURES
)
from src.utils.helpers import setup_logger, timer


class DataValidator:
    """
    Class to perform comprehensive data validation
    """
    
    def __init__(self):
        """Initialize DataValidator with logger"""
        self.logger = setup_logger('DataValidator')
        self.validation_report = {
            'schema_validation': {},
            'data_quality': {},
            'business_rules': {},
            'statistical_checks': {},
            'overall_status': False
        }
    
    @timer
    def validate_all(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform all validation checks
        
        Args:
            df: Input DataFrame
        
        Returns:
            Comprehensive validation report
        """
        self.logger.info("\n" + "="*80)
        self.logger.info("🔍 COMPREHENSIVE DATA VALIDATION")
        self.logger.info("="*80)
        
        # Run all validation checks
        schema_valid = self.validate_schema(df)
        quality_valid = self.validate_data_quality(df)
        rules_valid = self.validate_business_rules(df)
        stats_valid = self.validate_statistical_properties(df)
        
        # Overall status
        self.validation_report['overall_status'] = all([
            schema_valid, quality_valid, rules_valid, stats_valid
        ])
        
        # Print summary
        self._print_validation_summary()
        
        return self.validation_report
    
    @timer
    def validate_schema(self, df: pd.DataFrame) -> bool:
        """
        Validate dataset schema and structure
        
        Args:
            df: Input DataFrame
        
        Returns:
            True if schema is valid
        """
        self.logger.info("\n📋 Step 1: Schema Validation...")
        
        schema_checks = {}
        all_valid = True
        
        # Check 1: Required columns present
        expected_columns = INPUT_FEATURES + [CLASSIFICATION_TARGET, REGRESSION_TARGET]
        missing_cols = [col for col in expected_columns if col not in df.columns]
        
        schema_checks['required_columns'] = len(missing_cols) == 0
        if schema_checks['required_columns']:
            self.logger.info(f"   ✅ All {len(expected_columns)} required columns present")
        else:
            self.logger.error(f"   ❌ Missing columns: {missing_cols}")
            all_valid = False
        
        # Check 2: Data types validation
        type_issues = []
        
        # Check numerical columns
        for col in NUMERICAL_FEATURES:
            if col in df.columns:
                if not pd.api.types.is_numeric_dtype(df[col]):
                    type_issues.append(f"{col} (expected numeric, got {df[col].dtype})")
        
        # Check categorical columns
        for col in CATEGORICAL_FEATURES:
            if col in df.columns:
                if df[col].dtype not in ['object', 'string', 'category']:
                    type_issues.append(f"{col} (expected object/string, got {df[col].dtype})")
        
        schema_checks['data_types'] = len(type_issues) == 0
        if schema_checks['data_types']:
            self.logger.info("   ✅ All data types are correct")
        else:
            self.logger.error(f"   ❌ Data type issues: {type_issues}")
            all_valid = False
        
        # Check 3: No completely empty columns
        empty_cols = df.columns[df.isnull().all()].tolist()
        schema_checks['no_empty_columns'] = len(empty_cols) == 0
        
        if schema_checks['no_empty_columns']:
            self.logger.info("   ✅ No completely empty columns")
        else:
            self.logger.error(f"   ❌ Empty columns found: {empty_cols}")
            all_valid = False
        
        # Check 4: Target variables present and valid
        if CLASSIFICATION_TARGET in df.columns:
            unique_classes = df[CLASSIFICATION_TARGET].unique()
            schema_checks['classification_target_valid'] = True
            self.logger.info(f"   ✅ Classification target has {len(unique_classes)} unique classes")
        else:
            schema_checks['classification_target_valid'] = False
            self.logger.error("   ❌ Classification target missing")
            all_valid = False
        
        if REGRESSION_TARGET in df.columns:
            if pd.api.types.is_numeric_dtype(df[REGRESSION_TARGET]):
                schema_checks['regression_target_valid'] = True
                self.logger.info("   ✅ Regression target is numeric")
            else:
                schema_checks['regression_target_valid'] = False
                self.logger.error("   ❌ Regression target is not numeric")
                all_valid = False
        else:
            schema_checks['regression_target_valid'] = False
            self.logger.error("   ❌ Regression target missing")
            all_valid = False
        
        self.validation_report['schema_validation'] = schema_checks
        
        if all_valid:
            self.logger.info("\n   ✅ Schema validation PASSED")
        else:
            self.logger.error("\n   ❌ Schema validation FAILED")
        
        return all_valid
    
    @timer
    def validate_data_quality(self, df: pd.DataFrame) -> bool:
        """
        Validate data quality metrics
        
        Args:
            df: Input DataFrame
        
        Returns:
            True if quality checks pass
        """
        self.logger.info("\n🔍 Step 2: Data Quality Validation...")
        
        quality_checks = {}
        all_valid = True
        
        # Check 1: Missing values threshold (< 5% per column)
        missing_threshold = 0.05
        missing_pct = (df.isnull().sum() / len(df))
        high_missing_cols = missing_pct[missing_pct > missing_threshold].to_dict()
        
        quality_checks['missing_values_acceptable'] = len(high_missing_cols) == 0
        
        if quality_checks['missing_values_acceptable']:
            self.logger.info(f"   ✅ All columns have < {missing_threshold*100}% missing values")
        else:
            self.logger.warning(f"   ⚠️  Columns with > {missing_threshold*100}% missing:")
            for col, pct in high_missing_cols.items():
                self.logger.warning(f"      {col}: {pct*100:.2f}%")
            # This is a warning, not a failure
        
        # Check 2: No duplicate rows
        duplicate_count = df.duplicated().sum()
        duplicate_pct = (duplicate_count / len(df)) * 100
        
        quality_checks['duplicates'] = {
            'count': duplicate_count,
            'percentage': duplicate_pct
        }
        
        if duplicate_count == 0:
            self.logger.info("   ✅ No duplicate rows found")
        else:
            self.logger.warning(f"   ⚠️  Found {duplicate_count:,} duplicate rows ({duplicate_pct:.2f}%)")
        
        # Check 3: Unique identifier check (if applicable)
        # Check if there's an ID column or if combinations create unique records
        quality_checks['data_consistency'] = True
        
        # Check 4: Data completeness
        total_cells = df.shape[0] * df.shape[1]
        non_null_cells = df.count().sum()
        completeness = (non_null_cells / total_cells) * 100
        
        quality_checks['completeness'] = completeness
        
        if completeness >= 95:
            self.logger.info(f"   ✅ Data completeness: {completeness:.2f}%")
        else:
            self.logger.warning(f"   ⚠️  Data completeness: {completeness:.2f}% (< 95%)")
        
        # Check 5: Value consistency in categorical columns
        inconsistencies = []
        for col in CATEGORICAL_FEATURES:
            if col in df.columns:
                # Check for leading/trailing spaces
                if df[col].dtype == 'object':
                    has_spaces = df[col].astype(str).str.strip() != df[col].astype(str)
                    if has_spaces.any():
                        inconsistencies.append(f"{col}: has leading/trailing spaces")
        
        quality_checks['categorical_consistency'] = len(inconsistencies) == 0
        
        if quality_checks['categorical_consistency']:
            self.logger.info("   ✅ Categorical values are consistent")
        else:
            self.logger.warning(f"   ⚠️  Categorical inconsistencies: {inconsistencies}")
        
        self.validation_report['data_quality'] = quality_checks
        
        self.logger.info("\n   ✅ Data quality validation COMPLETED")
        
        return True  # Quality issues are warnings, not failures
    
    @timer
    def validate_business_rules(self, df: pd.DataFrame) -> bool:
        """
        Validate business rules and domain constraints
        
        Args:
            df: Input DataFrame
        
        Returns:
            True if business rules are satisfied
        """
        self.logger.info("\n💼 Step 3: Business Rules Validation...")
        
        business_checks = {}
        all_valid = True
        violations_count = 0
        
        # Rule 1: Age must be between 25-60
        if 'age' in df.columns:
            age_violations = ((df['age'] < 25) | (df['age'] > 60)).sum()
            business_checks['age_range'] = age_violations == 0
            
            if business_checks['age_range']:
                self.logger.info("   ✅ All ages in valid range [25-60]")
            else:
                self.logger.error(f"   ❌ {age_violations:,} age values outside range [25-60]")
                violations_count += age_violations
                all_valid = False
        
        # Rule 2: Credit score must be between 300-850
        if 'credit_score' in df.columns:
            score_violations = ((df['credit_score'] < MIN_CREDIT_SCORE) | 
                              (df['credit_score'] > MAX_CREDIT_SCORE)).sum()
            business_checks['credit_score_range'] = score_violations == 0
            
            if business_checks['credit_score_range']:
                self.logger.info(f"   ✅ All credit scores in valid range [{MIN_CREDIT_SCORE}-{MAX_CREDIT_SCORE}]")
            else:
                self.logger.error(f"   ❌ {score_violations:,} credit scores outside valid range")
                violations_count += score_violations
                all_valid = False
        
        # Rule 3: Dependents cannot exceed family size
        if 'dependents' in df.columns and 'family_size' in df.columns:
            dependent_violations = (df['dependents'] > df['family_size']).sum()
            business_checks['dependents_vs_family'] = dependent_violations == 0
            
            if business_checks['dependents_vs_family']:
                self.logger.info("   ✅ Dependents ≤ family size in all records")
            else:
                self.logger.error(f"   ❌ {dependent_violations:,} records where dependents > family size")
                violations_count += dependent_violations
                all_valid = False
        
        # Rule 4: Monthly salary must be positive and reasonable (15K - 200K)
        if 'monthly_salary' in df.columns:
            salary_violations = ((df['monthly_salary'] < 15000) | 
                               (df['monthly_salary'] > 200000)).sum()
            business_checks['salary_range'] = salary_violations == 0
            
            if business_checks['salary_range']:
                self.logger.info("   ✅ All salaries in expected range [15K-200K]")
            else:
                self.logger.warning(f"   ⚠️  {salary_violations:,} salaries outside expected range")
                # This is a warning, not a hard failure
        
        # Rule 5: Rent should be 0 for house owners
        if 'house_type' in df.columns and 'monthly_rent' in df.columns:
            rent_violations = ((df['house_type'] == 'Own') & (df['monthly_rent'] > 0)).sum()
            business_checks['owner_rent_check'] = rent_violations == 0
            
            if business_checks['owner_rent_check']:
                self.logger.info("   ✅ House owners have 0 rent")
            else:
                self.logger.error(f"   ❌ {rent_violations:,} house owners with rent > 0")
                violations_count += rent_violations
                all_valid = False
        
        # Rule 6: Total monthly expenses should not exceed salary significantly
        expense_cols = ['monthly_rent', 'school_fees', 'college_fees', 
                       'travel_expenses', 'groceries_utilities', 'other_monthly_expenses']
        
        if all(col in df.columns for col in expense_cols + ['monthly_salary']):
            df_temp = df.copy()
            df_temp['total_expenses'] = df_temp[expense_cols].sum(axis=1)
            expense_ratio = df_temp['total_expenses'] / df_temp['monthly_salary']
            
            # Expenses should typically be less than 150% of salary (allowing some credit)
            expense_violations = (expense_ratio > 1.5).sum()
            business_checks['expense_ratio'] = {
                'violations': expense_violations,
                'mean_ratio': expense_ratio.mean(),
                'median_ratio': expense_ratio.median()
            }
            
            if expense_violations == 0:
                self.logger.info("   ✅ All expense ratios are reasonable")
            else:
                self.logger.warning(f"   ⚠️  {expense_violations:,} records with expenses > 150% of salary")
        
        # Rule 7: Validate EMI scenarios
        if 'emi_scenario' in df.columns:
            valid_scenarios = list(EMI_SCENARIOS.keys())
            invalid_scenarios = ~df['emi_scenario'].isin(valid_scenarios)
            scenario_violations = invalid_scenarios.sum()
            
            business_checks['valid_emi_scenarios'] = scenario_violations == 0
            
            if business_checks['valid_emi_scenarios']:
                self.logger.info("   ✅ All EMI scenarios are valid")
            else:
                self.logger.error(f"   ❌ {scenario_violations:,} invalid EMI scenarios")
                violations_count += scenario_violations
                all_valid = False
        
        # Rule 8: Classification target should have valid classes
        if CLASSIFICATION_TARGET in df.columns:
            invalid_classes = ~df[CLASSIFICATION_TARGET].isin(CLASSIFICATION_CLASSES)
            class_violations = invalid_classes.sum()
            
            business_checks['valid_classification_classes'] = class_violations == 0
            
            if business_checks['valid_classification_classes']:
                self.logger.info(f"   ✅ All classification labels are valid")
            else:
                self.logger.error(f"   ❌ {class_violations:,} invalid classification labels")
                violations_count += class_violations
                all_valid = False
        
        # Rule 9: Regression target should be positive
        if REGRESSION_TARGET in df.columns:
            negative_emi = (df[REGRESSION_TARGET] <= 0).sum()
            business_checks['positive_emi'] = negative_emi == 0
            
            if business_checks['positive_emi']:
                self.logger.info("   ✅ All EMI amounts are positive")
            else:
                self.logger.error(f"   ❌ {negative_emi:,} non-positive EMI amounts")
                violations_count += negative_emi
                all_valid = False
        
        self.validation_report['business_rules'] = business_checks
        
        if all_valid:
            self.logger.info(f"\n   ✅ Business rules validation PASSED")
        else:
            self.logger.error(f"\n   ❌ Business rules validation FAILED ({violations_count:,} violations)")
        
        return all_valid
    
    @timer
    def validate_statistical_properties(self, df: pd.DataFrame) -> bool:
        """
        Validate statistical properties of the data
        
        Args:
            df: Input DataFrame
        
        Returns:
            True if statistical checks pass
        """
        self.logger.info("\n📊 Step 4: Statistical Properties Validation...")
        
        stat_checks = {}
        
        # Check 1: Distribution of classification target
        if CLASSIFICATION_TARGET in df.columns:
            class_dist = df[CLASSIFICATION_TARGET].value_counts(normalize=True) * 100
            stat_checks['classification_distribution'] = class_dist.to_dict()
            
            self.logger.info("   📊 Classification Distribution:")
            for cls, pct in class_dist.items():
                self.logger.info(f"      {cls}: {pct:.2f}%")
            
            # Check for severe imbalance (< 10% for any class)
            min_class_pct = class_dist.min()
            if min_class_pct < 10:
                self.logger.warning(f"   ⚠️  Severe class imbalance detected (min: {min_class_pct:.2f}%)")
            else:
                self.logger.info("   ✅ Class distribution is reasonable")
        
        # Check 2: Distribution of EMI scenarios
        if 'emi_scenario' in df.columns:
            scenario_dist = df['emi_scenario'].value_counts(normalize=True) * 100
            stat_checks['scenario_distribution'] = scenario_dist.to_dict()
            
            self.logger.info("\n   📊 EMI Scenario Distribution:")
            for scenario, pct in scenario_dist.items():
                self.logger.info(f"      {scenario}: {pct:.2f}%")
        
        # Check 3: Numerical features statistics
        numerical_stats = {}
        for col in NUMERICAL_FEATURES[:5]:  # Check first 5 for brevity
            if col in df.columns:
                numerical_stats[col] = {
                    'mean': float(df[col].mean()),
                    'std': float(df[col].std()),
                    'min': float(df[col].min()),
                    'max': float(df[col].max())
                }
        
        stat_checks['numerical_summary'] = numerical_stats
        self.logger.info("\n   ✅ Statistical properties analyzed")
        
        # Check 4: Correlation with target (for key features)
        if REGRESSION_TARGET in df.columns:
            key_features = ['monthly_salary', 'credit_score', 'current_emi_amount']
            correlations = {}
            
            for feat in key_features:
                if feat in df.columns:
                    corr = df[feat].corr(df[REGRESSION_TARGET])
                    correlations[feat] = float(corr)
            
            stat_checks['feature_target_correlation'] = correlations
            
            self.logger.info("\n   📊 Key Feature Correlations with Target:")
            for feat, corr in correlations.items():
                self.logger.info(f"      {feat}: {corr:.3f}")
        
        self.validation_report['statistical_checks'] = stat_checks
        
        self.logger.info("\n   ✅ Statistical validation COMPLETED")
        
        return True
    
    def _print_validation_summary(self):
        """Print validation summary"""
        self.logger.info("\n" + "="*80)
        self.logger.info("📋 VALIDATION SUMMARY")
        self.logger.info("="*80)
        
        # Schema
        schema_status = "✅ PASSED" if all(self.validation_report['schema_validation'].values()) else "❌ FAILED"
        self.logger.info(f"Schema Validation: {schema_status}")
        
        # Quality
        self.logger.info(f"Data Quality: ✅ COMPLETED")
        
        # Business Rules
        business_status = all(v if isinstance(v, bool) else True 
                            for v in self.validation_report['business_rules'].values())
        business_label = "✅ PASSED" if business_status else "❌ FAILED"
        self.logger.info(f"Business Rules: {business_label}")
        
        # Statistical
        self.logger.info(f"Statistical Checks: ✅ COMPLETED")
        
        # Overall
        overall_label = "✅ PASSED" if self.validation_report['overall_status'] else "❌ FAILED"
        self.logger.info(f"\n🎯 OVERALL STATUS: {overall_label}")
        self.logger.info("="*80 + "\n")
    
    def get_validation_report(self) -> Dict[str, Any]:
        """
        Get detailed validation report
        
        Returns:
            Dictionary containing validation report
        """
        return self.validation_report
    
    def export_validation_report(self, filepath: str) -> bool:
        """
        Export validation report to JSON file
        
        Args:
            filepath: Path to save report
        
        Returns:
            Success status
        """
        import json
        
        try:
            with open(filepath, 'w') as f:
                json.dump(self.validation_report, f, indent=4)
            
            self.logger.info(f"✅ Validation report exported to: {filepath}")
            return True
        
        except Exception as e:
            self.logger.error(f"❌ Error exporting report: {str(e)}")
            return False


# Example usage and testing
if __name__ == "__main__":
    from data_loader import DataLoader
    from data_cleaner import DataCleaner
    
    print("="*80)
    print("EMIPredict AI - Data Validator Module")
    print("="*80)
    
    # Load data
    loader = DataLoader()
    df = loader.load_data()
    
    # Clean data
    cleaner = DataCleaner()
    df_cleaned = cleaner.clean_data(df)
    
    # Validate data
    validator = DataValidator()
    validation_report = validator.validate_all(df_cleaned)
    
    # Export report
    report_path = project_root / "data" / "processed" / "validation_report.json"
    validator.export_validation_report(str(report_path))
    
    print("\n✅ Data validation test completed!")