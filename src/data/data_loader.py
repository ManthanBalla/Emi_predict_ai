"""
Data Loading Module for EMIPredict AI Platform
Handles loading and initial inspection of the dataset
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.utils.config import (
    DATASET_PATH, INPUT_FEATURES, CLASSIFICATION_TARGET, 
    REGRESSION_TARGET, TOTAL_RECORDS, EMI_SCENARIOS
)
from src.utils.helpers import setup_logger, timer, print_dataframe_info, get_memory_usage


class DataLoader:
    """
    Class to handle data loading and initial validation
    """
    
    def __init__(self):
        """Initialize DataLoader with logger"""
        self.logger = setup_logger('DataLoader')
        self.df = None
        self.original_shape = None
    
    @timer
    def load_data(self, file_path: str = None) -> pd.DataFrame:
        """
        Load dataset from CSV file
        
        Args:
            file_path: Path to CSV file (optional, uses default from config)
        
        Returns:
            Loaded DataFrame
        """
        if file_path is None:
            file_path = DATASET_PATH
        
        self.logger.info(f"📂 Loading data from: {file_path}")
        
        try:
            # Load data
            self.df = pd.read_csv(file_path)
            self.original_shape = self.df.shape
            
            self.logger.info(f"✅ Data loaded successfully!")
            self.logger.info(f"📊 Shape: {self.df.shape[0]:,} rows × {self.df.shape[1]} columns")
            
            # Calculate memory usage
            memory = get_memory_usage(self.df)
            self.logger.info(f"💾 Memory Usage: {memory['mb']:.2f} MB")
            
            return self.df
        
        except FileNotFoundError:
            self.logger.error(f"❌ File not found: {file_path}")
            self.logger.error(f"Please ensure the dataset is placed in: {DATASET_PATH}")
            raise
        
        except Exception as e:
            self.logger.error(f"❌ Error loading data: {str(e)}")
            raise
    
    def validate_dataset_structure(self) -> Dict[str, bool]:
        """
        Validate that dataset has expected structure
        
        Returns:
            Dictionary with validation results
        """
        self.logger.info("\n🔍 Validating dataset structure...")
        
        validation_results = {}
        
        # Check if data is loaded
        if self.df is None:
            self.logger.error("❌ No data loaded. Please load data first.")
            return {"data_loaded": False}
        
        validation_results["data_loaded"] = True
        
        # Check total records
        expected_records = TOTAL_RECORDS
        actual_records = len(self.df)
        validation_results["record_count_match"] = (actual_records == expected_records)
        
        if validation_results["record_count_match"]:
            self.logger.info(f"✅ Record count: {actual_records:,} (Expected: {expected_records:,})")
        else:
            self.logger.warning(f"⚠️  Record count: {actual_records:,} (Expected: {expected_records:,})")
        
        # Check for required columns
        expected_columns = INPUT_FEATURES + [CLASSIFICATION_TARGET, REGRESSION_TARGET]
        missing_columns = [col for col in expected_columns if col not in self.df.columns]
        validation_results["all_columns_present"] = (len(missing_columns) == 0)
        
        if validation_results["all_columns_present"]:
            self.logger.info(f"✅ All {len(expected_columns)} required columns present")
        else:
            self.logger.error(f"❌ Missing columns: {missing_columns}")
        
        # Check for extra columns
        extra_columns = [col for col in self.df.columns if col not in expected_columns]
        if extra_columns:
            self.logger.warning(f"⚠️  Extra columns found: {extra_columns}")
            validation_results["extra_columns"] = extra_columns
        else:
            self.logger.info("✅ No extra columns found")
        
        # Check target variable presence
        validation_results["classification_target_present"] = (CLASSIFICATION_TARGET in self.df.columns)
        validation_results["regression_target_present"] = (REGRESSION_TARGET in self.df.columns)
        
        if validation_results["classification_target_present"]:
            self.logger.info(f"✅ Classification target '{CLASSIFICATION_TARGET}' present")
        else:
            self.logger.error(f"❌ Classification target '{CLASSIFICATION_TARGET}' missing")
        
        if validation_results["regression_target_present"]:
            self.logger.info(f"✅ Regression target '{REGRESSION_TARGET}' present")
        else:
            self.logger.error(f"❌ Regression target '{REGRESSION_TARGET}' missing")
        
        # Overall validation status
        validation_results["overall_valid"] = all([
            validation_results["data_loaded"],
            validation_results["all_columns_present"],
            validation_results["classification_target_present"],
            validation_results["regression_target_present"]
        ])
        
        if validation_results["overall_valid"]:
            self.logger.info("\n✅ Dataset structure validation PASSED!")
        else:
            self.logger.error("\n❌ Dataset structure validation FAILED!")
        
        return validation_results
    
    def get_basic_statistics(self) -> Dict[str, pd.DataFrame]:
        """
        Generate basic statistical summary of the dataset
        
        Returns:
            Dictionary containing various statistics
        """
        self.logger.info("\n📊 Generating basic statistics...")
        
        stats = {}
        
        # Numerical statistics
        stats['numerical_summary'] = self.df.describe()
        
        # Categorical statistics
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            stats['categorical_summary'] = self.df[categorical_cols].describe()
        
        # Missing values
        missing = self.df.isnull().sum()
        missing_pct = (missing / len(self.df) * 100).round(2)
        stats['missing_values'] = pd.DataFrame({
            'Missing_Count': missing,
            'Missing_Percentage': missing_pct
        })
        
        # Data types
        stats['data_types'] = pd.DataFrame({
            'Column': self.df.columns,
            'Data_Type': self.df.dtypes.values,
            'Non_Null_Count': self.df.count().values,
            'Null_Count': self.df.isnull().sum().values
        })
        
        # Duplicate rows
        duplicate_count = self.df.duplicated().sum()
        stats['duplicate_info'] = {
            'duplicate_count': duplicate_count,
            'duplicate_percentage': (duplicate_count / len(self.df) * 100)
        }
        
        self.logger.info(f"✅ Statistics generated successfully!")
        self.logger.info(f"📈 Duplicate rows: {duplicate_count} ({stats['duplicate_info']['duplicate_percentage']:.2f}%)")
        
        return stats
    
    def check_target_distribution(self) -> Dict[str, pd.DataFrame]:
        """
        Check distribution of target variables
        
        Returns:
            Dictionary with target distributions
        """
        self.logger.info("\n🎯 Analyzing target variable distributions...")
        
        distributions = {}
        
        # Classification target distribution
        if CLASSIFICATION_TARGET in self.df.columns:
            class_dist = self.df[CLASSIFICATION_TARGET].value_counts()
            class_pct = (class_dist / len(self.df) * 100).round(2)
            
            distributions['classification'] = pd.DataFrame({
                'Class': class_dist.index,
                'Count': class_dist.values,
                'Percentage': class_pct.values
            })
            
            self.logger.info(f"\n📊 Classification Target Distribution:")
            for idx, row in distributions['classification'].iterrows():
                self.logger.info(f"   {row['Class']}: {row['Count']:,} ({row['Percentage']}%)")
        
        # Regression target statistics
        if REGRESSION_TARGET in self.df.columns:
            reg_stats = self.df[REGRESSION_TARGET].describe()
            distributions['regression'] = reg_stats
            
            self.logger.info(f"\n📊 Regression Target Statistics:")
            self.logger.info(f"   Mean: ₹{reg_stats['mean']:.2f}")
            self.logger.info(f"   Median: ₹{reg_stats['50%']:.2f}")
            self.logger.info(f"   Min: ₹{reg_stats['min']:.2f}")
            self.logger.info(f"   Max: ₹{reg_stats['max']:.2f}")
            self.logger.info(f"   Std Dev: ₹{reg_stats['std']:.2f}")
        
        return distributions
    
    def check_emi_scenario_distribution(self) -> pd.DataFrame:
        """
        Check distribution across EMI scenarios
        
        Returns:
            DataFrame with scenario distribution
        """
        self.logger.info("\n💼 Analyzing EMI Scenario Distribution...")
        
        if 'emi_scenario' not in self.df.columns:
            self.logger.error("❌ 'emi_scenario' column not found")
            return None
        
        scenario_dist = self.df['emi_scenario'].value_counts()
        scenario_pct = (scenario_dist / len(self.df) * 100).round(2)
        
        scenario_df = pd.DataFrame({
            'EMI_Scenario': scenario_dist.index,
            'Count': scenario_dist.values,
            'Percentage': scenario_pct.values
        })
        
        self.logger.info("\n📊 EMI Scenario Distribution:")
        for idx, row in scenario_df.iterrows():
            expected = EMI_SCENARIOS.get(row['EMI_Scenario'], {}).get('records', 'Unknown')
            self.logger.info(f"   {row['EMI_Scenario']}: {row['Count']:,} ({row['Percentage']}%) | Expected: {expected:,}")
        
        return scenario_df
    
    def generate_data_quality_report(self) -> Dict:
        """
        Generate comprehensive data quality report
        
        Returns:
            Dictionary containing quality metrics
        """
        self.logger.info("\n📋 Generating Data Quality Report...")
        
        report = {
            'total_rows': len(self.df),
            'total_columns': len(self.df.columns),
            'memory_usage_mb': get_memory_usage(self.df)['mb'],
            'duplicate_rows': self.df.duplicated().sum(),
            'missing_values_total': self.df.isnull().sum().sum(),
            'columns_with_missing': (self.df.isnull().sum() > 0).sum(),
            'data_types': self.df.dtypes.value_counts().to_dict()
        }
        
        # Quality score (simple metric)
        total_cells = report['total_rows'] * report['total_columns']
        missing_pct = (report['missing_values_total'] / total_cells) * 100
        duplicate_pct = (report['duplicate_rows'] / report['total_rows']) * 100
        
        quality_score = 100 - missing_pct - duplicate_pct
        report['quality_score'] = max(0, quality_score)
        
        self.logger.info(f"\n✅ Data Quality Report:")
        self.logger.info(f"   Total Rows: {report['total_rows']:,}")
        self.logger.info(f"   Total Columns: {report['total_columns']}")
        self.logger.info(f"   Memory Usage: {report['memory_usage_mb']:.2f} MB")
        self.logger.info(f"   Duplicate Rows: {report['duplicate_rows']:,}")
        self.logger.info(f"   Missing Values: {report['missing_values_total']:,}")
        self.logger.info(f"   Quality Score: {report['quality_score']:.2f}%")
        
        return report
    
    def get_data(self) -> pd.DataFrame:
        """
        Get the loaded DataFrame
        
        Returns:
            Loaded DataFrame
        """
        if self.df is None:
            self.logger.error("❌ No data loaded. Please load data first.")
            return None
        return self.df


# Example usage and testing
if __name__ == "__main__":
    print("="*80)
    print("EMIPredict AI - Data Loader Module")
    print("="*80)
    
    # Initialize loader
    loader = DataLoader()
    
    # Load data
    df = loader.load_data()
    
    # Validate structure
    validation = loader.validate_dataset_structure()
    
    # Get statistics
    stats = loader.get_basic_statistics()
    
    # Check target distributions
    target_dist = loader.check_target_distribution()
    
    # Check EMI scenario distribution
    scenario_dist = loader.check_emi_scenario_distribution()
    
    # Generate quality report
    quality_report = loader.generate_data_quality_report()
    
    # Display sample data
    print("\n" + "="*80)
    print("📊 Sample Data (First 5 Rows):")
    print("="*80)
    print(df.head())
    
    print("\n✅ Data loading and validation completed!")