"""
Complete Model Training Script for EMIPredict AI
Trains all classification and regression models with MLflow tracking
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
    TRAIN_DATA_PATH, VALIDATION_DATA_PATH, TEST_DATA_PATH
)
from src.utils.helpers import setup_logger


def main():
    """Main training pipeline"""
    logger = setup_logger('ModelTraining')
    
    print("="*80)
    print("EMIPredict AI - Complete Model Training Pipeline")
    print("="*80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    # Step 1: Load data
    logger.info("\n📂 Step 1: Loading Transformed Data...")
    
    try:
        train_df = pd.read_csv(TRAIN_DATA_PATH)
        val_df = pd.read_csv(VALIDATION_DATA_PATH)
        test_df = pd.read_csv(TEST_DATA_PATH)
        
        logger.info(f"   ✅ Training set: {len(train_df):,} samples")
        logger.info(f"   ✅ Validation set: {len(val_df):,} samples")
        logger.info(f"   ✅ Test set: {len(test_df):,} samples")
        
    except FileNotFoundError as e:
        logger.error(f"❌ Data files not found: {e}")
        logger.error("Please run feature engineering first: python src/features/feature_engineering.py")
        return
    
    # Step 2: Prepare features
    logger.info("\n🔧 Step 2: Preparing Features...")
    
    # Identify feature columns
    exclude_cols = ['emi_eligibility', 'emi_eligibility_encoded', 
                    'max_monthly_emi', REGRESSION_TARGET]
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    logger.info(f"   ✅ Total features: {len(feature_cols)}")
    
    # Step 3: Train Classification Models
    logger.info("\n" + "="*80)
    logger.info("🎯 Step 3: Training Classification Models")
    logger.info("="*80)
    
    # Prepare classification data
    target_col = f'{CLASSIFICATION_TARGET}_encoded'
    
    X_train_cls = train_df[feature_cols]
    y_train_cls = train_df[target_col]
    X_val_cls = val_df[feature_cols]
    y_val_cls = val_df[target_col]
    
    # Train classification models
    cls_trainer = ClassificationModelTrainer()
    cls_results = cls_trainer.train_all_models(
        X_train=X_train_cls,
        y_train=y_train_cls,
        X_val=X_val_cls,
        y_val=y_val_cls,
        feature_names=feature_cols
    )
    
    # Save best classification model
    cls_trainer.save_best_model()
    
    # Save classification results
    cls_results_df = cls_trainer.get_results_dataframe()
    cls_results_path = project_root / "data" / "processed" / "classification_results.csv"
    cls_results_df.to_csv(cls_results_path, index=False)
    logger.info(f"✅ Classification results saved: {cls_results_path}")
    
    # Step 4: Train Regression Models
    logger.info("\n" + "="*80)
    logger.info("💰 Step 4: Training Regression Models")
    logger.info("="*80)
    
    # Prepare regression data
    X_train_reg = train_df[feature_cols]
    y_train_reg = train_df[REGRESSION_TARGET]
    X_val_reg = val_df[feature_cols]
    y_val_reg = val_df[REGRESSION_TARGET]
    
    # Train regression models
    reg_trainer = RegressionModelTrainer()
    reg_results = reg_trainer.train_all_models(
        X_train=X_train_reg,
        y_train=y_train_reg,
        X_val=X_val_reg,
        y_val=y_val_reg,
        feature_names=feature_cols
    )
    
    # Save best regression model
    reg_trainer.save_best_model()
    
    # Save regression results
    reg_results_df = reg_trainer.get_results_dataframe()
    reg_results_path = project_root / "data" / "processed" / "regression_results.csv"
    reg_results_df.to_csv(reg_results_path, index=False)
    logger.info(f"✅ Regression results saved: {reg_results_path}")
    
    # Step 5: Final Summary
    print("\n" + "="*80)
    print("📊 FINAL TRAINING SUMMARY")
    print("="*80)
    
    print("\n🎯 Classification Models:")
    print(cls_results_df.to_string(index=False))
    print(f"\n🏆 Best Classification Model: {cls_trainer.best_model_name}")
    print(f"   Accuracy: {cls_trainer.best_score:.4f}")
    
    print("\n💰 Regression Models:")
    print(reg_results_df.to_string(index=False))
    print(f"\n🏆 Best Regression Model: {reg_trainer.best_model_name}")
    print(f"   RMSE: ₹{reg_trainer.best_score:.2f}")
    
    print("\n" + "="*80)
    print("✅ ALL MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("\n📁 Outputs:")
    print(f"   • Best Classification Model: {cls_trainer.best_model_name}")
    print(f"   • Best Regression Model: {reg_trainer.best_model_name}")
    print(f"   • MLflow Tracking: {TRAIN_DATA_PATH.parent.parent / 'mlruns'}")
    
    print("\n🎯 Next Steps:")
    print("   1. View MLflow UI: mlflow ui --backend-store-uri file:///path/to/mlruns")
    print("   2. Evaluate models on test set")
    print("   3. Deploy best models to Streamlit application")
    print("="*80)


if __name__ == "__main__":
    main()