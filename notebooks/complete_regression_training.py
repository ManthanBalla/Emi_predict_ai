"""
Complete Regression Training Only
"""

import pandas as pd
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.models.regression_models import RegressionModelTrainer
from src.utils.config import REGRESSION_TARGET, TRAIN_DATA_PATH, VALIDATION_DATA_PATH
from src.utils.helpers import setup_logger

def main():
    logger = setup_logger('RegressionOnly')
    
    print("="*80)
    print("Completing Regression Model Training")
    print("="*80)
    
    # Load data
    print("\n📂 Loading data...")
    train_df = pd.read_csv(TRAIN_DATA_PATH)
    val_df = pd.read_csv(VALIDATION_DATA_PATH)
    
    # Prepare features
    exclude_cols = ['emi_eligibility', 'emi_eligibility_encoded', 'max_monthly_emi', REGRESSION_TARGET]
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    X_train = train_df[feature_cols]
    y_train = train_df[REGRESSION_TARGET]
    X_val = val_df[feature_cols]
    y_val = val_df[REGRESSION_TARGET]
    
    print(f"   ✅ Training: {len(X_train):,}")
    print(f"   ✅ Validation: {len(X_val):,}")
    print(f"   ✅ Features: {len(feature_cols)}")
    
    # Initialize trainer
    reg_trainer = RegressionModelTrainer()
    reg_configs = reg_trainer.get_model_configs()
    
    # Train each model individually with error handling
    models_to_train = ['Linear Regression', 'Random Forest Regressor', 'XGBoost Regressor']
    
    for model_name in models_to_train:
        print(f"\n{'='*80}")
        print(f"Training: {model_name}")
        print(f"{'='*80}")
        
        config = reg_configs[model_name]
        
        try:
            results = reg_trainer.train_model(
                model_name=model_name,
                model=config['model'],
                params=config['params'],
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                feature_names=feature_cols
            )
            
            reg_trainer.results[model_name] = results
            reg_trainer.models[model_name] = results['model']
            
            print(f"✅ {model_name} completed!")
            
        except KeyboardInterrupt:
            print(f"\n⚠️  Training interrupted for {model_name}")
            print("Continuing to next model...")
            continue
        except Exception as e:
            print(f"❌ Error with {model_name}: {str(e)}")
            continue
    
    # Print summary and save
    if reg_trainer.results:
        reg_trainer.print_summary()
        reg_trainer.save_best_model()
        
        results_df = reg_trainer.get_results_dataframe()
        results_path = project_root / "data" / "processed" / "regression_results.csv"
        results_df.to_csv(results_path, index=False)
        
        print("\n" + "="*80)
        print("📊 REGRESSION RESULTS")
        print("="*80)
        print(results_df.to_string(index=False))
        print(f"\n🏆 Best Model: {reg_trainer.best_model_name}")
        print(f"   RMSE: ₹{reg_trainer.best_score:.2f}")
        print("\n✅ Regression training completed!")
    else:
        print("\n⚠️  No models completed successfully")

if __name__ == "__main__":
    main()