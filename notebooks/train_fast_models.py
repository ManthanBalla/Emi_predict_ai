"""
Fast Model Training Script for EMIPredict AI
Trains only the fastest and most effective models
"""

import pandas as pd
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.models.classification_models import ClassificationModelTrainer
from src.models.regression_models import RegressionModelTrainer
from src.utils.config import (
    CLASSIFICATION_TARGET, REGRESSION_TARGET,
    TRAIN_DATA_PATH, VALIDATION_DATA_PATH
)
from src.utils.helpers import setup_logger


def train_top_models_only():
    """Train only the top performing models (faster training)"""
    logger = setup_logger('FastModelTraining')
    
    print("="*80)
    print("EMIPredict AI - Fast Model Training (Top 3 Models Only)")
    print("="*80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    # Step 1: Load data
    logger.info("\n📂 Loading Data...")
    train_df = pd.read_csv(TRAIN_DATA_PATH)
    val_df = pd.read_csv(VALIDATION_DATA_PATH)
    
    logger.info(f"   ✅ Training: {len(train_df):,} samples")
    logger.info(f"   ✅ Validation: {len(val_df):,} samples")
    
    # Prepare features
    exclude_cols = ['emi_eligibility', 'emi_eligibility_encoded', 
                    'max_monthly_emi', REGRESSION_TARGET]
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    logger.info(f"   ✅ Features: {len(feature_cols)}")
    
    # Classification - Top 3 Models Only
    logger.info("\n" + "="*80)
    logger.info("🎯 Training Top 3 Classification Models")
    logger.info("="*80)
    
    target_col = f'{CLASSIFICATION_TARGET}_encoded'
    X_train_cls = train_df[feature_cols]
    y_train_cls = train_df[target_col]
    X_val_cls = val_df[feature_cols]
    y_val_cls = val_df[target_col]
    
    cls_trainer = ClassificationModelTrainer()
    cls_configs = cls_trainer.get_model_configs()
    
    # Train only: Logistic Regression, Random Forest, XGBoost
    top_cls_models = ['Logistic Regression', 'Random Forest Classifier', 'XGBoost Classifier']
    
    for model_name in top_cls_models:
        if model_name in cls_configs:
            config = cls_configs[model_name]
            try:
                results = cls_trainer.train_model(
                    model_name=model_name,
                    model=config['model'],
                    params=config['params'],
                    X_train=X_train_cls,
                    y_train=y_train_cls,
                    X_val=X_val_cls,
                    y_val=y_val_cls,
                    feature_names=feature_cols
                )
                cls_trainer.results[model_name] = results
                cls_trainer.models[model_name] = results['model']
            except Exception as e:
                logger.error(f"❌ Error training {model_name}: {str(e)}")
    
    cls_trainer.print_summary()
    cls_trainer.save_best_model()
    
    # Save results
    cls_results_df = cls_trainer.get_results_dataframe()
    cls_results_path = project_root / "data" / "processed" / "classification_results_fast.csv"
    cls_results_df.to_csv(cls_results_path, index=False)
    
    # Regression - Top 3 Models Only
    logger.info("\n" + "="*80)
    logger.info("💰 Training Top 3 Regression Models")
    logger.info("="*80)
    
    X_train_reg = train_df[feature_cols]
    y_train_reg = train_df[REGRESSION_TARGET]
    X_val_reg = val_df[feature_cols]
    y_val_reg = val_df[REGRESSION_TARGET]
    
    reg_trainer = RegressionModelTrainer()
    reg_configs = reg_trainer.get_model_configs()
    
    # Train only: Linear Regression, Random Forest, XGBoost
    top_reg_models = ['Linear Regression', 'Random Forest Regressor', 'XGBoost Regressor']
    
    for model_name in top_reg_models:
        if model_name in reg_configs:
            config = reg_configs[model_name]
            try:
                results = reg_trainer.train_model(
                    model_name=model_name,
                    model=config['model'],
                    params=config['params'],
                    X_train=X_train_reg,
                    y_train=y_train_reg,
                    X_val=X_val_reg,
                    y_val=y_val_reg,
                    feature_names=feature_cols
                )
                reg_trainer.results[model_name] = results
                reg_trainer.models[model_name] = results['model']
            except Exception as e:
                logger.error(f"❌ Error training {model_name}: {str(e)}")
    
    reg_trainer.print_summary()
    reg_trainer.save_best_model()
    
    # Save results
    reg_results_df = reg_trainer.get_results_dataframe()
    reg_results_path = project_root / "data" / "processed" / "regression_results_fast.csv"
    reg_results_df.to_csv(reg_results_path, index=False)
    
    # Final Summary
    print("\n" + "="*80)
    print("📊 FINAL SUMMARY")
    print("="*80)
    
    print("\n🎯 Classification Models:")
    print(cls_results_df.to_string(index=False))
    print(f"\n🏆 Best: {cls_trainer.best_model_name} (Accuracy: {cls_trainer.best_score:.4f})")
    
    print("\n💰 Regression Models:")
    print(reg_results_df.to_string(index=False))
    print(f"\n🏆 Best: {reg_trainer.best_model_name} (RMSE: ₹{reg_trainer.best_score:.2f})")
    
    print("\n" + "="*80)
    print("✅ FAST MODEL TRAINING COMPLETED!")
    print("="*80)
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n💡 To train all 6 models (slower), use: python notebooks/train_all_models.py")


if __name__ == "__main__":
    train_top_models_only()