"""
Visualization Module for EMIPredict AI Platform
Creates comprehensive plots and charts for EDA
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import List, Tuple, Dict, Optional
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.utils.config import (
    CATEGORICAL_FEATURES, NUMERICAL_FEATURES,
    CLASSIFICATION_TARGET, REGRESSION_TARGET,
    COLORS
)
from src.utils.helpers import setup_logger


class DataVisualizer:
    """
    Class to create various data visualizations
    """
    
    def __init__(self, style: str = 'seaborn-v0_8'):
        """
        Initialize DataVisualizer
        
        Args:
            style: Matplotlib style to use
        """
        self.logger = setup_logger('DataVisualizer')
        
        # Set style
        try:
            plt.style.use(style)
        except:
            plt.style.use('default')
        
        # Set seaborn style
        sns.set_palette("husl")
        
        # Create output directory for plots
        self.plots_dir = project_root / "data" / "processed" / "plots"
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info("✅ DataVisualizer initialized")
    
    def plot_target_distribution(self, df: pd.DataFrame, 
                                 save: bool = True) -> plt.Figure:
        """
        Plot distribution of both target variables
        
        Args:
            df: Input DataFrame
            save: Whether to save the plot
        
        Returns:
            Matplotlib figure
        """
        self.logger.info("📊 Creating target distribution plots...")
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Classification target
        if CLASSIFICATION_TARGET in df.columns:
            class_counts = df[CLASSIFICATION_TARGET].value_counts()
            colors_list = [COLORS['success'], COLORS['warning'], COLORS['danger']]
            
            axes[0].bar(class_counts.index, class_counts.values, 
                       color=colors_list[:len(class_counts)])
            axes[0].set_xlabel('EMI Eligibility Class', fontsize=12, fontweight='bold')
            axes[0].set_ylabel('Count', fontsize=12, fontweight='bold')
            axes[0].set_title('Classification Target Distribution', 
                            fontsize=14, fontweight='bold')
            axes[0].grid(True, alpha=0.3)
            
            # Add percentage labels
            total = class_counts.sum()
            for i, (label, count) in enumerate(class_counts.items()):
                pct = (count / total) * 100
                axes[0].text(i, count, f'{count:,}\n({pct:.1f}%)', 
                           ha='center', va='bottom', fontweight='bold')
        
        # Regression target
        if REGRESSION_TARGET in df.columns:
            axes[1].hist(df[REGRESSION_TARGET], bins=50, 
                        color=COLORS['primary'], edgecolor='black', alpha=0.7)
            axes[1].set_xlabel('Maximum Monthly EMI (₹)', fontsize=12, fontweight='bold')
            axes[1].set_ylabel('Frequency', fontsize=12, fontweight='bold')
            axes[1].set_title('Regression Target Distribution', 
                            fontsize=14, fontweight='bold')
            axes[1].grid(True, alpha=0.3)
            
            # Add statistics
            mean_val = df[REGRESSION_TARGET].mean()
            median_val = df[REGRESSION_TARGET].median()
            axes[1].axvline(mean_val, color='red', linestyle='--', 
                          linewidth=2, label=f'Mean: ₹{mean_val:,.0f}')
            axes[1].axvline(median_val, color='green', linestyle='--', 
                          linewidth=2, label=f'Median: ₹{median_val:,.0f}')
            axes[1].legend()
        
        plt.tight_layout()
        
        if save:
            save_path = self.plots_dir / "target_distribution.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"   ✅ Saved: {save_path}")
        
        return fig
    
    def plot_numerical_distributions(self, df: pd.DataFrame, 
                                    features: List[str] = None,
                                    save: bool = True) -> plt.Figure:
        """
        Plot distributions of numerical features
        
        Args:
            df: Input DataFrame
            features: List of features to plot (default: all numerical)
            save: Whether to save the plot
        
        Returns:
            Matplotlib figure
        """
        self.logger.info("📊 Creating numerical distribution plots...")
        
        if features is None:
            features = [col for col in NUMERICAL_FEATURES if col in df.columns][:12]
        
        n_features = len(features)
        n_cols = 4
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 4))
        axes = axes.flatten() if n_features > 1 else [axes]
        
        for idx, feature in enumerate(features):
            if feature in df.columns:
                axes[idx].hist(df[feature].dropna(), bins=30, 
                             color=COLORS['primary'], edgecolor='black', alpha=0.7)
                axes[idx].set_xlabel(feature, fontsize=10, fontweight='bold')
                axes[idx].set_ylabel('Frequency', fontsize=10)
                axes[idx].set_title(f'Distribution: {feature}', fontsize=11, fontweight='bold')
                axes[idx].grid(True, alpha=0.3)
                
                # Add statistics
                mean_val = df[feature].mean()
                median_val = df[feature].median()
                axes[idx].axvline(mean_val, color='red', linestyle='--', linewidth=1.5)
                axes[idx].axvline(median_val, color='green', linestyle='--', linewidth=1.5)
        
        # Hide unused subplots
        for idx in range(n_features, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save:
            save_path = self.plots_dir / "numerical_distributions.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"   ✅ Saved: {save_path}")
        
        return fig
    
    def plot_categorical_distributions(self, df: pd.DataFrame,
                                      features: List[str] = None,
                                      save: bool = True) -> plt.Figure:
        """
        Plot distributions of categorical features
        
        Args:
            df: Input DataFrame
            features: List of features to plot (default: all categorical)
            save: Whether to save the plot
        
        Returns:
            Matplotlib figure
        """
        self.logger.info("📊 Creating categorical distribution plots...")
        
        if features is None:
            features = [col for col in CATEGORICAL_FEATURES if col in df.columns]
        
        n_features = len(features)
        n_cols = 3
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, n_rows * 4))
        axes = axes.flatten() if n_features > 1 else [axes]
        
        for idx, feature in enumerate(features):
            if feature in df.columns:
                counts = df[feature].value_counts()
                axes[idx].bar(range(len(counts)), counts.values, 
                            color=COLORS['info'], edgecolor='black', alpha=0.7)
                axes[idx].set_xticks(range(len(counts)))
                axes[idx].set_xticklabels(counts.index, rotation=45, ha='right')
                axes[idx].set_xlabel(feature, fontsize=10, fontweight='bold')
                axes[idx].set_ylabel('Count', fontsize=10)
                axes[idx].set_title(f'Distribution: {feature}', fontsize=11, fontweight='bold')
                axes[idx].grid(True, alpha=0.3, axis='y')
                
                # Add count labels
                for i, count in enumerate(counts.values):
                    axes[idx].text(i, count, f'{count:,}', 
                                 ha='center', va='bottom', fontsize=8)
        
        # Hide unused subplots
        for idx in range(n_features, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save:
            save_path = self.plots_dir / "categorical_distributions.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"   ✅ Saved: {save_path}")
        
        return fig
    
    def plot_correlation_heatmap(self, df: pd.DataFrame,
                                features: List[str] = None,
                                save: bool = True) -> plt.Figure:
        """
        Plot correlation heatmap for numerical features
        
        Args:
            df: Input DataFrame
            features: List of features to include
            save: Whether to save the plot
        
        Returns:
            Matplotlib figure
        """
        self.logger.info("📊 Creating correlation heatmap...")
        
        if features is None:
            features = [col for col in NUMERICAL_FEATURES if col in df.columns][:15]
        
        # Include target variables
        if REGRESSION_TARGET in df.columns:
            features.append(REGRESSION_TARGET)
        
        # Calculate correlation
        corr_matrix = df[features].corr()
        
        # Create figure
        fig, ax = plt.subplots(figsize=(14, 12))
        
        # Create heatmap
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, linewidths=1, 
                   cbar_kws={"shrink": 0.8}, ax=ax, annot_kws={'size': 8})
        
        ax.set_title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save:
            save_path = self.plots_dir / "correlation_heatmap.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"   ✅ Saved: {save_path}")
        
        return fig
    
    def plot_target_vs_features(self, df: pd.DataFrame,
                               features: List[str] = None,
                               save: bool = True) -> plt.Figure:
        """
        Plot relationship between features and classification target
        
        Args:
            df: Input DataFrame
            features: List of features to plot
            save: Whether to save the plot
        
        Returns:
            Matplotlib figure
        """
        self.logger.info("📊 Creating target vs features plots...")
        
        if features is None:
            features = ['monthly_salary', 'credit_score', 'age', 
                       'current_emi_amount', 'bank_balance', 'emergency_fund']
        
        features = [f for f in features if f in df.columns]
        n_features = len(features)
        n_cols = 3
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, n_rows * 4))
        axes = axes.flatten() if n_features > 1 else [axes]
        
        for idx, feature in enumerate(features):
            if CLASSIFICATION_TARGET in df.columns:
                for target_class in df[CLASSIFICATION_TARGET].unique():
                    data = df[df[CLASSIFICATION_TARGET] == target_class][feature]
                    axes[idx].hist(data.dropna(), bins=30, alpha=0.5, 
                                 label=target_class, edgecolor='black')
                
                axes[idx].set_xlabel(feature, fontsize=10, fontweight='bold')
                axes[idx].set_ylabel('Frequency', fontsize=10)
                axes[idx].set_title(f'{feature} by Eligibility', 
                                  fontsize=11, fontweight='bold')
                axes[idx].legend()
                axes[idx].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(n_features, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save:
            save_path = self.plots_dir / "target_vs_features.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"   ✅ Saved: {save_path}")
        
        return fig
    
    def plot_emi_scenario_analysis(self, df: pd.DataFrame,
                                   save: bool = True) -> plt.Figure:
        """
        Plot EMI scenario analysis
        
        Args:
            df: Input DataFrame
            save: Whether to save the plot
        
        Returns:
            Matplotlib figure
        """
        self.logger.info("📊 Creating EMI scenario analysis...")
        
        if 'emi_scenario' not in df.columns:
            self.logger.warning("⚠️  'emi_scenario' column not found")
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Scenario distribution
        scenario_counts = df['emi_scenario'].value_counts()
        axes[0, 0].bar(range(len(scenario_counts)), scenario_counts.values,
                      color=COLORS['primary'], edgecolor='black', alpha=0.7)
        axes[0, 0].set_xticks(range(len(scenario_counts)))
        axes[0, 0].set_xticklabels(scenario_counts.index, rotation=45, ha='right')
        axes[0, 0].set_ylabel('Count', fontsize=12, fontweight='bold')
        axes[0, 0].set_title('EMI Scenario Distribution', fontsize=14, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        # 2. Eligibility by scenario
        if CLASSIFICATION_TARGET in df.columns:
            scenario_eligibility = pd.crosstab(df['emi_scenario'], 
                                              df[CLASSIFICATION_TARGET], 
                                              normalize='index') * 100
            scenario_eligibility.plot(kind='bar', ax=axes[0, 1], 
                                     color=[COLORS['success'], COLORS['warning'], COLORS['danger']],
                                     edgecolor='black', alpha=0.7)
            axes[0, 1].set_xlabel('EMI Scenario', fontsize=12, fontweight='bold')
            axes[0, 1].set_ylabel('Percentage', fontsize=12, fontweight='bold')
            axes[0, 1].set_title('Eligibility Distribution by Scenario', 
                               fontsize=14, fontweight='bold')
            axes[0, 1].legend(title='Eligibility', bbox_to_anchor=(1.05, 1))
            axes[0, 1].grid(True, alpha=0.3, axis='y')
            plt.setp(axes[0, 1].xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # 3. Average requested amount by scenario
        if 'requested_amount' in df.columns:
            avg_amount = df.groupby('emi_scenario')['requested_amount'].mean().sort_values()
            axes[1, 0].barh(range(len(avg_amount)), avg_amount.values,
                           color=COLORS['info'], edgecolor='black', alpha=0.7)
            axes[1, 0].set_yticks(range(len(avg_amount)))
            axes[1, 0].set_yticklabels(avg_amount.index)
            axes[1, 0].set_xlabel('Average Requested Amount (₹)', fontsize=12, fontweight='bold')
            axes[1, 0].set_title('Average Requested Amount by Scenario', 
                               fontsize=14, fontweight='bold')
            axes[1, 0].grid(True, alpha=0.3, axis='x')
        
        # 4. Average EMI by scenario
        if REGRESSION_TARGET in df.columns:
            avg_emi = df.groupby('emi_scenario')[REGRESSION_TARGET].mean().sort_values()
            axes[1, 1].barh(range(len(avg_emi)), avg_emi.values,
                           color=COLORS['success'], edgecolor='black', alpha=0.7)
            axes[1, 1].set_yticks(range(len(avg_emi)))
            axes[1, 1].set_yticklabels(avg_emi.index)
            axes[1, 1].set_xlabel('Average Maximum EMI (₹)', fontsize=12, fontweight='bold')
            axes[1, 1].set_title('Average Maximum EMI by Scenario', 
                               fontsize=14, fontweight='bold')
            axes[1, 1].grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save:
            save_path = self.plots_dir / "emi_scenario_analysis.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"   ✅ Saved: {save_path}")
        
        return fig
    
    def plot_financial_ratios(self, df: pd.DataFrame,
                             save: bool = True) -> plt.Figure:
        """
        Plot financial ratio analysis
        
        Args:
            df: Input DataFrame
            save: Whether to save the plot
        
        Returns:
            Matplotlib figure
        """
        self.logger.info("📊 Creating financial ratio plots...")
        
        # Calculate ratios
        df_temp = df.copy()
        
        # Debt-to-Income ratio
        if 'current_emi_amount' in df.columns and 'monthly_salary' in df.columns:
            df_temp['dti_ratio'] = (df_temp['current_emi_amount'] / 
                                    df_temp['monthly_salary']) * 100
        
        # Expense-to-Income ratio
        expense_cols = ['monthly_rent', 'school_fees', 'college_fees', 
                       'travel_expenses', 'groceries_utilities', 'other_monthly_expenses']
        if all(col in df.columns for col in expense_cols + ['monthly_salary']):
            df_temp['total_expenses'] = df_temp[expense_cols].sum(axis=1)
            df_temp['eti_ratio'] = (df_temp['total_expenses'] / 
                                    df_temp['monthly_salary']) * 100
        
        # Savings ratio
        if 'bank_balance' in df.columns and 'monthly_salary' in df.columns:
            df_temp['savings_ratio'] = (df_temp['bank_balance'] / 
                                       (df_temp['monthly_salary'] * 12)) * 100
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot ratios
        ratio_cols = ['dti_ratio', 'eti_ratio', 'savings_ratio']
        titles = ['Debt-to-Income Ratio (%)', 'Expense-to-Income Ratio (%)', 
                 'Savings Ratio (%)']
        
        for idx, (ratio_col, title) in enumerate(zip(ratio_cols, titles)):
            if ratio_col in df_temp.columns:
                row = idx // 2
                col = idx % 2
                
                axes[row, col].hist(df_temp[ratio_col].dropna(), bins=50,
                                   color=COLORS['primary'], edgecolor='black', alpha=0.7)
                axes[row, col].set_xlabel(title, fontsize=12, fontweight='bold')
                axes[row, col].set_ylabel('Frequency', fontsize=12)
                axes[row, col].set_title(f'Distribution: {title}', 
                                       fontsize=14, fontweight='bold')
                axes[row, col].grid(True, alpha=0.3)
                
                # Add statistics
                mean_val = df_temp[ratio_col].mean()
                median_val = df_temp[ratio_col].median()
                axes[row, col].axvline(mean_val, color='red', linestyle='--', 
                                      linewidth=2, label=f'Mean: {mean_val:.1f}%')
                axes[row, col].axvline(median_val, color='green', linestyle='--', 
                                      linewidth=2, label=f'Median: {median_val:.1f}%')
                axes[row, col].legend()
        
        # Hide unused subplot
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        if save:
            save_path = self.plots_dir / "financial_ratios.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"   ✅ Saved: {save_path}")
        
        return fig
    
    def create_interactive_plot(self, df: pd.DataFrame,
                               plot_type: str = 'scatter',
                               x: str = None, y: str = None,
                               color: str = None) -> go.Figure:
        """
        Create interactive plotly visualization
        
        Args:
            df: Input DataFrame
            plot_type: Type of plot ('scatter', 'box', 'histogram')
            x: X-axis column
            y: Y-axis column
            color: Color grouping column
        
        Returns:
            Plotly figure
        """
        self.logger.info(f"📊 Creating interactive {plot_type} plot...")
        
        if plot_type == 'scatter' and x and y:
            fig = px.scatter(df, x=x, y=y, color=color,
                           title=f'{y} vs {x}',
                           template='plotly_white')
        
        elif plot_type == 'box' and x and y:
            fig = px.box(df, x=x, y=y, color=color,
                        title=f'{y} by {x}',
                        template='plotly_white')
        
        elif plot_type == 'histogram' and x:
            fig = px.histogram(df, x=x, color=color,
                             title=f'Distribution of {x}',
                             template='plotly_white')
        
        else:
            self.logger.warning("⚠️  Invalid plot configuration")
            return None
        
        return fig


# Example usage and testing
if __name__ == "__main__":
    from src.data.data_loader import DataLoader
    from src.data.data_cleaner import DataCleaner
    
    print("="*80)
    print("EMIPredict AI - Visualization Module")
    print("="*80)
    
    # Load and clean data
    loader = DataLoader()
    df = loader.load_data()
    
    cleaner = DataCleaner()
    df_cleaned = cleaner.clean_data(df)
    
    # Create visualizations
    visualizer = DataVisualizer()
    
    print("\n📊 Creating visualizations...")
    
    # 1. Target distribution
    visualizer.plot_target_distribution(df_cleaned)
    
    # 2. Numerical distributions
    visualizer.plot_numerical_distributions(df_cleaned)
    
    # 3. Categorical distributions
    visualizer.plot_categorical_distributions(df_cleaned)
    
    # 4. Correlation heatmap
    visualizer.plot_correlation_heatmap(df_cleaned)
    
    # 5. Target vs features
    visualizer.plot_target_vs_features(df_cleaned)
    
    # 6. EMI scenario analysis
    visualizer.plot_emi_scenario_analysis(df_cleaned)
    
    # 7. Financial ratios
    visualizer.plot_financial_ratios(df_cleaned)
    
    print("\n✅ All visualizations created successfully!")
    print(f"📁 Plots saved in: {visualizer.plots_dir}")