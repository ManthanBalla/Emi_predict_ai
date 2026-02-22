"""
Helper utility functions for the EMIPredict AI platform
"""

import logging
import time
from datetime import datetime
from functools import wraps
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns

from .config import LOG_FORMAT, LOG_LEVEL


def setup_logger(name: str, log_file: str = None) -> logging.Logger:
    """
    Setup logger with specified name and optional log file
    
    Args:
        name: Logger name
        log_file: Optional log file path
    
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, LOG_LEVEL))
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, LOG_LEVEL))
    formatter = logging.Formatter(LOG_FORMAT)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if log_file provided)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, LOG_LEVEL))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def timer(func):
    """
    Decorator to measure function execution time
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        
        print(f"⏱️  {func.__name__} executed in {execution_time:.2f} seconds")
        return result
    return wrapper


def get_memory_usage(df: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate memory usage of DataFrame
    
    Args:
        df: Input DataFrame
    
    Returns:
        Dictionary with memory usage statistics
    """
    memory_bytes = df.memory_usage(deep=True).sum()
    memory_mb = memory_bytes / (1024 ** 2)
    memory_gb = memory_bytes / (1024 ** 3)
    
    return {
        'bytes': memory_bytes,
        'mb': memory_mb,
        'gb': memory_gb
    }


def print_dataframe_info(df: pd.DataFrame, name: str = "DataFrame") -> None:
    """
    Print comprehensive DataFrame information
    
    Args:
        df: Input DataFrame
        name: Name of the DataFrame for display
    """
    print(f"\n{'='*80}")
    print(f"📊 {name} Information")
    print(f"{'='*80}")
    print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    memory = get_memory_usage(df)
    print(f"Memory Usage: {memory['mb']:.2f} MB ({memory['gb']:.4f} GB)")
    
    print(f"\n📋 Column Data Types:")
    print(df.dtypes.value_counts())
    
    print(f"\n🔍 Missing Values:")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        missing_df = pd.DataFrame({
            'Missing Count': missing[missing > 0],
            'Percentage': (missing[missing > 0] / len(df) * 100).round(2)
        })
        print(missing_df)
    else:
        print("✅ No missing values found!")
    
    print(f"{'='*80}\n")


def detect_outliers_iqr(df: pd.DataFrame, column: str, 
                        multiplier: float = 1.5) -> Tuple[pd.Series, Dict]:
    """
    Detect outliers using IQR method
    
    Args:
        df: Input DataFrame
        column: Column name to check for outliers
        multiplier: IQR multiplier (default: 1.5)
    
    Returns:
        Tuple of (outlier mask, statistics dictionary)
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
    
    stats = {
        'Q1': Q1,
        'Q3': Q3,
        'IQR': IQR,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'outlier_count': outliers.sum(),
        'outlier_percentage': (outliers.sum() / len(df)) * 100
    }
    
    return outliers, stats


def create_distribution_plot(data: pd.Series, title: str, 
                            figsize: Tuple[int, int] = (12, 4)) -> None:
    """
    Create distribution plots (histogram and boxplot)
    
    Args:
        data: Data series to plot
        title: Plot title
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Histogram
    axes[0].hist(data.dropna(), bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_title(f'{title} - Distribution')
    axes[0].set_xlabel('Value')
    axes[0].set_ylabel('Frequency')
    axes[0].grid(True, alpha=0.3)
    
    # Boxplot
    axes[1].boxplot(data.dropna(), vert=True)
    axes[1].set_title(f'{title} - Boxplot')
    axes[1].set_ylabel('Value')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def calculate_class_distribution(df: pd.DataFrame, 
                                 target_column: str) -> pd.DataFrame:
    """
    Calculate class distribution with percentages
    
    Args:
        df: Input DataFrame
        target_column: Target column name
    
    Returns:
        DataFrame with class distribution
    """
    distribution = df[target_column].value_counts().sort_index()
    percentages = (distribution / len(df) * 100).round(2)
    
    result = pd.DataFrame({
        'Count': distribution,
        'Percentage': percentages
    })
    
    return result


def save_model_artifacts(model: Any, scaler: Any, encoder: Any, 
                        feature_names: List[str], 
                        filepath: str, logger: logging.Logger = None) -> bool:
    """
    Save model and preprocessing artifacts
    
    Args:
        model: Trained model
        scaler: Fitted scaler
        encoder: Fitted encoder
        feature_names: List of feature names
        filepath: Path to save artifacts
        logger: Optional logger instance
    
    Returns:
        Success status
    """
    import joblib
    
    try:
        artifacts = {
            'model': model,
            'scaler': scaler,
            'encoder': encoder,
            'feature_names': feature_names,
            'timestamp': datetime.now().isoformat()
        }
        
        joblib.dump(artifacts, filepath)
        
        if logger:
            logger.info(f"✅ Model artifacts saved to {filepath}")
        else:
            print(f"✅ Model artifacts saved to {filepath}")
        
        return True
    
    except Exception as e:
        if logger:
            logger.error(f"❌ Error saving model artifacts: {str(e)}")
        else:
            print(f"❌ Error saving model artifacts: {str(e)}")
        
        return False


def load_model_artifacts(filepath: str, 
                        logger: logging.Logger = None) -> Dict[str, Any]:
    """
    Load model and preprocessing artifacts
    
    Args:
        filepath: Path to load artifacts from
        logger: Optional logger instance
    
    Returns:
        Dictionary containing model artifacts
    """
    import joblib
    
    try:
        artifacts = joblib.load(filepath)
        
        if logger:
            logger.info(f"✅ Model artifacts loaded from {filepath}")
        else:
            print(f"✅ Model artifacts loaded from {filepath}")
        
        return artifacts
    
    except Exception as e:
        if logger:
            logger.error(f"❌ Error loading model artifacts: {str(e)}")
        else:
            print(f"❌ Error loading model artifacts: {str(e)}")
        
        return None


def format_large_number(number: float) -> str:
    """
    Format large numbers with Indian numbering system
    
    Args:
        number: Number to format
    
    Returns:
        Formatted string
    """
    if number >= 10000000:  # 1 Crore
        return f"₹{number/10000000:.2f} Cr"
    elif number >= 100000:  # 1 Lakh
        return f"₹{number/100000:.2f} L"
    elif number >= 1000:  # 1 Thousand
        return f"₹{number/1000:.2f} K"
    else:
        return f"₹{number:.2f}"


def create_correlation_heatmap(df: pd.DataFrame, 
                               features: List[str],
                               figsize: Tuple[int, int] = (12, 10)) -> None:
    """
    Create correlation heatmap for specified features
    
    Args:
        df: Input DataFrame
        features: List of feature names
        figsize: Figure size
    """
    correlation_matrix = df[features].corr()
    
    plt.figure(figsize=figsize)
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', 
                cmap='coolwarm', center=0, 
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()


# Initialize default logger
default_logger = setup_logger('EMIPredict')

print("✅ Helper utilities loaded successfully!")