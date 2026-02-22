"""
Comprehensive Exploratory Data Analysis (EDA) for EMIPredict AI
Generates detailed insights, statistics, and business recommendations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import sys
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.data.data_loader import DataLoader
from src.data.data_cleaner import DataCleaner
from src.data.data_validator import DataValidator
from src.visualization.plots import DataVisualizer
from src.utils.config import (
    CATEGORICAL_FEATURES, NUMERICAL_FEATURES,
    CLASSIFICATION_TARGET, REGRESSION_TARGET,
    EMI_SCENARIOS
)
from src.utils.helpers import setup_logger, timer, print_dataframe_info


class ComprehensiveEDA:
    """
    Comprehensive Exploratory Data Analysis
    """
    
    def __init__(self):
        """Initialize EDA with logger"""
        self.logger = setup_logger('ComprehensiveEDA')
        self.df = None
        self.insights = {
            'basic_statistics': {},
            'univariate_analysis': {},
            'bivariate_analysis': {},
            'multivariate_analysis': {},
            'business_insights': {},
            'recommendations': []
        }
        
        # Create output directory
        self.output_dir = project_root / "data" / "processed" / "eda_reports"
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    @timer
    def run_complete_eda(self, df: pd.DataFrame) -> dict:
        """
        Run complete EDA pipeline
        
        Args:
            df: Input DataFrame
        
        Returns:
            Dictionary containing all insights
        """
        self.logger.info("\n" + "="*80)
        self.logger.info("📊 COMPREHENSIVE EXPLORATORY DATA ANALYSIS")
        self.logger.info("="*80)
        
        self.df = df.copy()
        
        # Step 1: Basic Statistics
        self.logger.info("\n🔢 Step 1: Generating Basic Statistics...")
        self.generate_basic_statistics()
        
        # Step 2: Univariate Analysis
        self.logger.info("\n📈 Step 2: Performing Univariate Analysis...")
        self.perform_univariate_analysis()
        
        # Step 3: Bivariate Analysis
        self.logger.info("\n📊 Step 3: Performing Bivariate Analysis...")
        self.perform_bivariate_analysis()
        
        # Step 4: Multivariate Analysis
        self.logger.info("\n🔍 Step 4: Performing Multivariate Analysis...")
        self.perform_multivariate_analysis()
        
        # Step 5: Business Insights
        self.logger.info("\n💼 Step 5: Generating Business Insights...")
        self.generate_business_insights()
        
        # Step 6: Generate Recommendations
        self.logger.info("\n💡 Step 6: Generating Recommendations...")
        self.generate_recommendations()
        
        # Step 7: Create Summary Report
        self.logger.info("\n📋 Step 7: Creating Summary Report...")
        self.create_summary_report()
        
        return self.insights
    
    def generate_basic_statistics(self):
        """Generate basic statistical summary"""
        stats = {}
        
        # Dataset shape
        stats['shape'] = {
            'rows': len(self.df),
            'columns': len(self.df.columns)
        }
        
        # Memory usage
        memory_mb = self.df.memory_usage(deep=True).sum() / (1024**2)
        stats['memory_usage_mb'] = round(memory_mb, 2)
        
        # Data types
        # --------------------------------------------------------------------
        # FIX 1: Convert dtype objects (the keys) to strings
        # This was the cause of your 'Float64DType' key error
        # --------------------------------------------------------------------
        stats['data_types'] = self.df.dtypes.astype(str).value_counts().to_dict()
        
        # Missing values
        missing = self.df.isnull().sum()
        stats['missing_values'] = {
            'total': int(missing.sum()),
            'columns_with_missing': int((missing > 0).sum()),
            'percentage': round((missing.sum() / (len(self.df) * len(self.df.columns))) * 100, 2)
        }
        
        # Duplicates
        duplicates = self.df.duplicated().sum()
        stats['duplicates'] = {
            'count': int(duplicates),
            'percentage': round((duplicates / len(self.df)) * 100, 2)
        }
        
        self.insights['basic_statistics'] = stats
        
        self.logger.info(f"   ✅ Total Records: {stats['shape']['rows']:,}")
        self.logger.info(f"   ✅ Total Features: {stats['shape']['columns']}")
        self.logger.info(f"   ✅ Memory Usage: {stats['memory_usage_mb']:.2f} MB")
        self.logger.info(f"   ✅ Missing Values: {stats['missing_values']['total']:,} ({stats['missing_values']['percentage']}%)")
    
    def perform_univariate_analysis(self):
        """Perform univariate analysis on each feature"""
        univariate = {}
        
        # Numerical features analysis
        numerical_summary = {}
        for col in NUMERICAL_FEATURES:
            if col in self.df.columns:
                col_stats = {
                    'mean': float(self.df[col].mean()),
                    'median': float(self.df[col].median()),
                    'std': float(self.df[col].std()),
                    'min': float(self.df[col].min()),
                    'max': float(self.df[col].max()),
                    'q25': float(self.df[col].quantile(0.25)),
                    'q75': float(self.df[col].quantile(0.75)),
                    'skewness': float(self.df[col].skew()),
                    'kurtosis': float(self.df[col].kurtosis())
                }
                numerical_summary[col] = col_stats
        
        univariate['numerical_features'] = numerical_summary
        
        # Categorical features analysis
        categorical_summary = {}
        for col in CATEGORICAL_FEATURES:
            if col in self.df.columns:
                value_counts = self.df[col].value_counts()
                col_stats = {
                    'unique_values': int(self.df[col].nunique()),
                    'most_common': str(value_counts.index[0]),
                    'most_common_count': int(value_counts.iloc[0]),
                    'most_common_percentage': round((value_counts.iloc[0] / len(self.df)) * 100, 2)
                }
                categorical_summary[col] = col_stats
        
        univariate['categorical_features'] = categorical_summary
        
        # Target variables analysis
        if CLASSIFICATION_TARGET in self.df.columns:
            class_dist = self.df[CLASSIFICATION_TARGET].value_counts()
            
            # --------------------------------------------------------------------
            # FIX 2: Convert np.int64 and np.float64 values to native int/float
            # --------------------------------------------------------------------
            univariate['classification_target'] = {
                'distribution': {k: int(v) for k, v in class_dist.to_dict().items()},
                'percentages': {k: float(v) for k, v in (class_dist / len(self.df) * 100).round(2).to_dict().items()}
            }
        
        if REGRESSION_TARGET in self.df.columns:
            univariate['regression_target'] = {
                'mean': float(self.df[REGRESSION_TARGET].mean()),
                'median': float(self.df[REGRESSION_TARGET].median()),
                'std': float(self.df[REGRESSION_TARGET].std()),
                'min': float(self.df[REGRESSION_TARGET].min()),
                'max': float(self.df[REGRESSION_TARGET].max())
            }
        
        self.insights['univariate_analysis'] = univariate
        
        self.logger.info(f"   ✅ Analyzed {len(numerical_summary)} numerical features")
        self.logger.info(f"   ✅ Analyzed {len(categorical_summary)} categorical features")
        self.logger.info(f"   ✅ Analyzed target variables")
    
    def perform_bivariate_analysis(self):
        """Perform bivariate analysis between features and targets"""
        bivariate = {}
        
        # Correlation with regression target
        if REGRESSION_TARGET in self.df.columns:
            correlations = {}
            key_features = ['monthly_salary', 'credit_score', 'age', 
                            'current_emi_amount', 'bank_balance', 'emergency_fund',
                            'requested_amount', 'years_of_employment']
            
            for feature in key_features:
                if feature in self.df.columns:
                    corr = self.df[feature].corr(self.df[REGRESSION_TARGET])
                    correlations[feature] = float(corr)
            
            # Sort by absolute correlation
            correlations = dict(sorted(correlations.items(), 
                                      key=lambda x: abs(x[1]), reverse=True))
            bivariate['regression_correlations'] = correlations
            
            self.logger.info("\n   📊 Top 3 Correlations with Maximum EMI:")
            for i, (feat, corr) in enumerate(list(correlations.items())[:3], 1):
                self.logger.info(f"      {i}. {feat}: {corr:.3f}")
        
        # Classification target vs key features
        if CLASSIFICATION_TARGET in self.df.columns:
            target_stats = {}
            key_features = ['monthly_salary', 'credit_score', 'current_emi_amount', 
                            'bank_balance']
            
            for feature in key_features:
                if feature in self.df.columns:
                    stats_by_class = {}
                    for cls in self.df[CLASSIFICATION_TARGET].unique():
                        class_data = self.df[self.df[CLASSIFICATION_TARGET] == cls][feature]
                        stats_by_class[cls] = {
                            'mean': float(class_data.mean()),
                            'median': float(class_data.median()),
                            'std': float(class_data.std())
                        }
                    target_stats[feature] = stats_by_class
            
            bivariate['classification_feature_stats'] = target_stats
        
        # EMI Scenario analysis
        if 'emi_scenario' in self.df.columns:
            scenario_stats = {}
            
            # --------------------------------------------------------------------
            # FIX 3: Convert nested dictionaries from to_dict('index')
            # --------------------------------------------------------------------
            
            # Average requested amount by scenario
            if 'requested_amount' in self.df.columns:
                avg_amount_raw = self.df.groupby('emi_scenario')['requested_amount'].agg([
                    'mean', 'median', 'min', 'max'
                ]).round(2).to_dict('index')
                # Convert inner values to float
                avg_amount = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in avg_amount_raw.items()}
                scenario_stats['requested_amount'] = avg_amount
            
            # Average EMI by scenario
            if REGRESSION_TARGET in self.df.columns:
                avg_emi_raw = self.df.groupby('emi_scenario')[REGRESSION_TARGET].agg([
                    'mean', 'median', 'min', 'max'
                ]).round(2).to_dict('index')
                # Convert inner values to float
                avg_emi = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in avg_emi_raw.items()}
                scenario_stats['max_monthly_emi'] = avg_emi
            
            # Eligibility by scenario
            if CLASSIFICATION_TARGET in self.df.columns:
                eligibility_dist = pd.crosstab(
                    self.df['emi_scenario'], 
                    self.df[CLASSIFICATION_TARGET], 
                    normalize='index'
                ) * 100
                eligibility_dist_raw = eligibility_dist.round(2).to_dict('index')
                # Convert inner values to float
                scenario_stats['eligibility_distribution'] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in eligibility_dist_raw.items()}
            
            bivariate['emi_scenario_analysis'] = scenario_stats
            
            self.logger.info("\n   📊 EMI Scenario Analysis completed")
        
        self.insights['bivariate_analysis'] = bivariate
        self.logger.info("   ✅ Bivariate analysis completed")
    
    def perform_multivariate_analysis(self):
        """Perform multivariate analysis"""
        multivariate = {}
        
        # Calculate financial ratios
        self.logger.info("\n   💰 Calculating Financial Ratios...")
        
        # Debt-to-Income Ratio
        if 'current_emi_amount' in self.df.columns and 'monthly_salary' in self.df.columns:
            self.df['dti_ratio'] = (self.df['current_emi_amount'] / 
                                    self.df['monthly_salary']) * 100
            
            multivariate['dti_ratio'] = {
                'mean': float(self.df['dti_ratio'].mean()),
                'median': float(self.df['dti_ratio'].median()),
                'std': float(self.df['dti_ratio'].std())
            }
        
        # Expense-to-Income Ratio
        expense_cols = ['monthly_rent', 'school_fees', 'college_fees', 
                        'travel_expenses', 'groceries_utilities', 'other_monthly_expenses']
        if all(col in self.df.columns for col in expense_cols + ['monthly_salary']):
            self.df['total_expenses'] = self.df[expense_cols].sum(axis=1)
            self.df['eti_ratio'] = (self.df['total_expenses'] / 
                                    self.df['monthly_salary']) * 100
            
            multivariate['eti_ratio'] = {
                'mean': float(self.df['eti_ratio'].mean()),
                'median': float(self.df['eti_ratio'].median()),
                'std': float(self.df['eti_ratio'].std())
            }
        
        # Savings Ratio
        if 'bank_balance' in self.df.columns and 'monthly_salary' in self.df.columns:
            self.df['savings_ratio'] = (self.df['bank_balance'] / 
                                        (self.df['monthly_salary'] * 6)) * 100  # 6 months savings
            
            multivariate['savings_ratio'] = {
                'mean': float(self.df['savings_ratio'].mean()),
                'median': float(self.df['savings_ratio'].median()),
                'std': float(self.df['savings_ratio'].std())
            }
        
        # Affordability Score (custom metric)
        if all(col in self.df.columns for col in ['monthly_salary', 'credit_score', 
                                                 'bank_balance', 'current_emi_amount']):
            # Simple affordability calculation
            self.df['affordability_score'] = (
                (self.df['monthly_salary'] / 50000) * 0.3 +
                (self.df['credit_score'] / 850) * 0.3 +
                (self.df['bank_balance'] / 100000) * 0.2 +
                (1 - self.df['current_emi_amount'] / self.df['monthly_salary']) * 0.2
            ) * 100
            
            multivariate['affordability_score'] = {
                'mean': float(self.df['affordability_score'].mean()),
                'median': float(self.df['affordability_score'].median()),
                'std': float(self.df['affordability_score'].std())
            }
        
        self.insights['multivariate_analysis'] = multivariate
        
        self.logger.info("   ✅ Financial ratios calculated")
        self.logger.info(f"      • Average DTI Ratio: {multivariate.get('dti_ratio', {}).get('mean', 0):.2f}%")
        self.logger.info(f"      • Average ETI Ratio: {multivariate.get('eti_ratio', {}).get('mean', 0):.2f}%")
    
    def generate_business_insights(self):
        """Generate business-relevant insights"""
        insights = {}
        
        self.logger.info("\n   💼 Generating Business Insights...")
        
        # 1. Credit Score Impact
        if 'credit_score' in self.df.columns and CLASSIFICATION_TARGET in self.df.columns:
            eligible = self.df[self.df[CLASSIFICATION_TARGET] == 'Eligible']['credit_score'].mean()
            not_eligible = self.df[self.df[CLASSIFICATION_TARGET] == 'Not_Eligible']['credit_score'].mean()
            
            insights['credit_score_impact'] = {
                'eligible_avg': float(eligible),
                'not_eligible_avg': float(not_eligible),
                'difference': float(eligible - not_eligible)
            }
            
            self.logger.info(f"\n   📊 Credit Score Impact:")
            self.logger.info(f"      • Eligible: {eligible:.0f}")
            self.logger.info(f"      • Not Eligible: {not_eligible:.0f}")
            self.logger.info(f"      • Difference: {eligible - not_eligible:.0f} points")
        
        # 2. Salary Impact
        if 'monthly_salary' in self.df.columns and CLASSIFICATION_TARGET in self.df.columns:
            salary_by_class = self.df.groupby(CLASSIFICATION_TARGET)['monthly_salary'].mean()
            
            # --------------------------------------------------------------------
            # FIX 4: Convert np.float64 values to float
            # --------------------------------------------------------------------
            insights['salary_impact'] = {k: float(v) for k, v in salary_by_class.to_dict().items()}
            
            self.logger.info(f"\n   📊 Average Salary by Eligibility:")
            for cls, salary in salary_by_class.items():
                self.logger.info(f"      • {cls}: ₹{salary:,.0f}")
        
        # 3. Existing Loan Burden
        if 'existing_loans' in self.df.columns and CLASSIFICATION_TARGET in self.df.columns:
            loan_dist = pd.crosstab(
                self.df['existing_loans'], 
                self.df[CLASSIFICATION_TARGET], 
                normalize='index'
            ) * 100
            
            # --------------------------------------------------------------------
            # FIX 5: Convert nested dictionary values from to_dict('index')
            # --------------------------------------------------------------------
            loan_dist_raw = loan_dist.to_dict('index')
            insights['existing_loans_impact'] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in loan_dist_raw.items()}
        
        # 4. High-Risk Segments
        if CLASSIFICATION_TARGET in self.df.columns:
            high_risk_pct = (self.df[CLASSIFICATION_TARGET] == 'High_Risk').sum() / len(self.df) * 100
            not_eligible_pct = (self.df[CLASSIFICATION_TARGET] == 'Not_Eligible').sum() / len(self.df) * 100
            
            insights['risk_distribution'] = {
                'high_risk_percentage': float(high_risk_pct),
                'not_eligible_percentage': float(not_eligible_pct),
                'total_risky_percentage': float(high_risk_pct + not_eligible_pct)
            }
            
            self.logger.info(f"\n   📊 Risk Distribution:")
            self.logger.info(f"      • High Risk: {high_risk_pct:.2f}%")
            self.logger.info(f"      • Not Eligible: {not_eligible_pct:.2f}%")
        
        # 5. Best EMI Scenarios
        if 'emi_scenario' in self.df.columns and CLASSIFICATION_TARGET in self.df.columns:
            scenario_approval = self.df.groupby('emi_scenario')[CLASSIFICATION_TARGET].apply(
                lambda x: (x == 'Eligible').sum() / len(x) * 100
            ).sort_values(ascending=False)
            
            # --------------------------------------------------------------------
            # FIX 6: Convert np.float64 values to float
            # --------------------------------------------------------------------
            insights['best_emi_scenarios'] = {k: float(v) for k, v in scenario_approval.to_dict().items()}
            
            self.logger.info(f"\n   📊 Approval Rate by Scenario:")
            for scenario, rate in scenario_approval.items():
                self.logger.info(f"      • {scenario}: {rate:.2f}%")
        
        # 6. Demographics Analysis
        if 'age' in self.df.columns and CLASSIFICATION_TARGET in self.df.columns:
            self.df['age_group'] = pd.cut(self.df['age'], 
                                          bins=[0, 30, 40, 50, 100],
                                          labels=['25-30', '31-40', '41-50', '51+'])
            age_approval = self.df.groupby('age_group')[CLASSIFICATION_TARGET].apply(
                lambda x: (x == 'Eligible').sum() / len(x) * 100
            )
            
            # --------------------------------------------------------------------
            # FIX 7: Convert keys (categorical index) to str and values to float
            # --------------------------------------------------------------------
            insights['age_group_approval'] = {str(k): float(v) for k, v in age_approval.to_dict().items()}
        
        self.insights['business_insights'] = insights
        self.logger.info("\n   ✅ Business insights generated")
    
    def generate_recommendations(self):
        """Generate actionable recommendations"""
        recommendations = []
        
        # Based on credit score analysis
        if 'credit_score_impact' in self.insights.get('business_insights', {}):
            diff = self.insights['business_insights']['credit_score_impact']['difference']
            if diff > 50:
                recommendations.append({
                    'category': 'Credit Score',
                    'priority': 'High',
                    'recommendation': f'Focus on improving credit scores. Eligible customers have {diff:.0f} points higher scores on average.',
                    'action': 'Implement credit education programs and partner with credit improvement services.'
                })
        
        # Based on risk distribution
        if 'risk_distribution' in self.insights.get('business_insights', {}):
            risky_pct = self.insights['business_insights']['risk_distribution']['total_risky_percentage']
            if risky_pct > 40:
                recommendations.append({
                    'category': 'Risk Management',
                    'priority': 'High',
                    'recommendation': f'{risky_pct:.1f}% of applications are high-risk or not eligible.',
                    'action': 'Implement stricter pre-qualification criteria and risk-based pricing strategies.'
                })
        
        # Based on DTI ratio
        if 'dti_ratio' in self.insights.get('multivariate_analysis', {}):
            avg_dti = self.insights['multivariate_analysis']['dti_ratio']['mean']
            if avg_dti > 40:
                recommendations.append({
                    'category': 'Debt Management',
                    'priority': 'Medium',
                    'recommendation': f'Average DTI ratio is {avg_dti:.1f}%, which is concerning.',
                    'action': 'Provide debt consolidation options and financial counseling services.'
                })
        
        # EMI Scenario recommendations
        if 'best_emi_scenarios' in self.insights.get('business_insights', {}):
            scenarios = self.insights['business_insights']['best_emi_scenarios']
            best_scenario = max(scenarios.items(), key=lambda x: x[1])
            worst_scenario = min(scenarios.items(), key=lambda x: x[1])
            
            recommendations.append({
                'category': 'Product Strategy',
                'priority': 'Medium',
                'recommendation': f'{best_scenario[0]} has highest approval rate ({best_scenario[1]:.1f}%), while {worst_scenario[0]} has lowest ({worst_scenario[1]:.1f}%).',
                'action': f'Focus marketing efforts on {best_scenario[0]} and improve underwriting for {worst_scenario[0]}.'
            })
        
        # Data quality recommendation
        if self.insights['basic_statistics']['missing_values']['percentage'] > 1:
            recommendations.append({
                'category': 'Data Quality',
                'priority': 'Low',
                'recommendation': f"Dataset has {self.insights['basic_statistics']['missing_values']['percentage']}% missing values.",
                'action': 'Implement mandatory field validation in application forms.'
            })
        
        # General recommendations
        recommendations.extend([
            {
                'category': 'Automation',
                'priority': 'High',
                'recommendation': 'Implement AI-powered instant approval for low-risk applicants.',
                'action': 'Deploy ML models to production with real-time scoring capabilities.'
            },
            {
                'category': 'Customer Experience',
                'priority': 'Medium',
                'recommendation': 'Provide personalized EMI recommendations based on financial profile.',
                'action': 'Develop recommendation engine using customer segmentation.'
            }
        ])
        
        self.insights['recommendations'] = recommendations
        
        self.logger.info(f"\n   ✅ Generated {len(recommendations)} recommendations")
        self.logger.info("\n   💡 Top 3 Recommendations:")
        for i, rec in enumerate(recommendations[:3], 1):
            self.logger.info(f"      {i}. [{rec['priority']}] {rec['category']}: {rec['recommendation']}")
    
    def create_summary_report(self):
        """Create comprehensive summary report"""
        report_path = self.output_dir / f"eda_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        # Add metadata
        self.insights['metadata'] = {
            'generated_at': datetime.now().isoformat(),
            'dataset_shape': self.insights['basic_statistics']['shape'],
            'total_insights': len(self.insights)
        }
        
        # Save JSON report
        with open(report_path, 'w') as f:
            json.dump(self.insights, f, indent=4)
        
        self.logger.info(f"\n   ✅ Report saved: {report_path}")
        
        # Create text summary
        text_report_path = self.output_dir / f"eda_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        with open(text_report_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("COMPREHENSIVE EDA REPORT - EMIPredict AI\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("DATASET OVERVIEW\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total Records: {self.insights['basic_statistics']['shape']['rows']:,}\n")
            f.write(f"Total Features: {self.insights['basic_statistics']['shape']['columns']}\n")
            f.write(f"Memory Usage: {self.insights['basic_statistics']['memory_usage_mb']:.2f} MB\n\n")
            
            f.write("KEY INSIGHTS\n")
            f.write("-" * 80 + "\n")
            for i, rec in enumerate(self.insights['recommendations'][:5], 1):
                f.write(f"{i}. [{rec['priority']}] {rec['category']}\n")
                f.write(f"   {rec['recommendation']}\n")
                f.write(f"   Action: {rec['action']}\n\n")
            
            f.write("="*80 + "\n")
        
        self.logger.info(f"   ✅ Summary saved: {text_report_path}")
        
        return report_path, text_report_path


# Main execution
if __name__ == "__main__":
    print("="*80)
    print("EMIPredict AI - Comprehensive Exploratory Data Analysis")
    print("="*80)
    
    # Step 1: Load data
    print("\n📂 Step 1: Loading Data...")
    loader = DataLoader()
    df = loader.load_data()
    
    # Step 2: Clean data
    print("\n🧹 Step 2: Cleaning Data...")
    cleaner = DataCleaner()
    df_cleaned = cleaner.clean_data(df)
    
    # Step 3: Validate data
    print("\n✔️  Step 3: Validating Data...")
    validator = DataValidator()
    validation_report = validator.validate_all(df_cleaned)
    
    # Step 4: Create visualizations
    print("\n📊 Step 4: Creating Visualizations...")
    visualizer = DataVisualizer()
    
    visualizer.plot_target_distribution(df_cleaned)
    visualizer.plot_numerical_distributions(df_cleaned)
    visualizer.plot_categorical_distributions(df_cleaned)
    visualizer.plot_correlation_heatmap(df_cleaned)
    visualizer.plot_target_vs_features(df_cleaned)
    visualizer.plot_emi_scenario_analysis(df_cleaned)
    visualizer.plot_financial_ratios(df_cleaned)
    
    # Step 5: Run comprehensive EDA
    print("\n🔍 Step 5: Running Comprehensive EDA...")
    eda = ComprehensiveEDA()
    insights = eda.run_complete_eda(df_cleaned)
    
    print("\n" + "="*80)
    print("✅ EXPLORATORY DATA ANALYSIS COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\n📁 Reports saved in: {eda.output_dir}")
    print(f"📊 Visualizations saved in: {visualizer.plots_dir}")
    print("\n🎯 Ready to proceed with Feature Engineering!")