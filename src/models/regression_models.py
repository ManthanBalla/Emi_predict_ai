"""
Regression Models Module for EMIPredict AI Platform
Trains multiple regression models with MLflow tracking
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error
)
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple, Any
import sys
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.utils.config import (
    REGRESSION_TARGET, REGRESSION_MODELS,
    MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_REGRESSION,
    BEST_REGRESSION_MODEL_PATH, MAX_REGRESSION_RMSE
)
from src.utils.helpers import setup_logger, timer


class RegressionModelTrainer:
    """
    Train and evaluate regression models
    """
    
    def __init__(self):
        """Initialize Regression Model Trainer"""
        self.logger = setup_logger('RegressionTrainer')
        
        # Setup MLflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_REGRESSION)
        
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.best_score = float('inf')  # Lower is better for RMSE
        
        self.logger.info("✅ Regression Model Trainer initialized")
        self.logger.info(f"📊 MLflow Tracking URI: {MLFLOW_TRACKING_URI}")
        self.logger.info(f"🎯 Experiment: {MLFLOW_EXPERIMENT_REGRESSION}")
    
    def get_model_configs(self) -> Dict[str, Dict]:
        """
        Get model configurations
        
        Returns:
            Dictionary of model configurations
        """
        configs = {
            'Linear Regression': {
                'model': LinearRegression(
                    n_jobs=-1
                ),
                'params': {
                    'fit_intercept': True
                }
            },
            'Random Forest Regressor': {
                'model': RandomForestRegressor(
                    n_estimators=100,
                    max_depth=15,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1
                ),
                'params': {
                    'n_estimators': 100,
                    'max_depth': 15,
                    'min_samples_split': 5,
                    'min_samples_leaf': 2
                }
            },
            'XGBoost Regressor': {
                'model': XGBRegressor(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=-1
                ),
                'params': {
                    'n_estimators': 100,
                    'max_depth': 6,
                    'learning_rate': 0.1,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8
                }
            },
            'Gradient Boosting Regressor': {
                'model': GradientBoostingRegressor(
                    n_estimators=100,
                    max_depth=5,
                    learning_rate=0.1,
                    subsample=0.8,
                    random_state=42
                ),
                'params': {
                    'n_estimators': 100,
                    'max_depth': 5,
                    'learning_rate': 0.1,
                    'subsample': 0.8
                }
            },
            'Decision Tree Regressor': {
                'model': DecisionTreeRegressor(
                    max_depth=10,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42
                ),
                'params': {
                    'max_depth': 10,
                    'min_samples_split': 5,
                    'min_samples_leaf': 2
                }
            },
            'Support Vector Regressor': {
                'model': SVR(
                    kernel='rbf',
                    C=1.0,
                    gamma='scale',
                    epsilon=0.1
                ),
                'params': {
                    'kernel': 'rbf',
                    'C': 1.0,
                    'gamma': 'scale',
                    'epsilon': 0.1
                }
            }
        }
        
        return configs
    
    @timer
    def evaluate_model(self, model: Any, X_test: pd.DataFrame, 
                      y_test: pd.Series) -> Dict[str, float]:
        """
        Evaluate model performance
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
        
        Returns:
            Dictionary of metrics
        """
        # Predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # MAPE (handle division by zero)
        try:
            mape = mean_absolute_percentage_error(y_test, y_pred) * 100
        except:
            mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1e-10))) * 100
        
        metrics = {
            'rmse': rmse,
            'mae': mae,
            'r2_score': r2,
            'mape': mape
        }
        
        return metrics
    
    def plot_predictions(self, y_true: pd.Series, y_pred: np.ndarray,
                        model_name: str) -> plt.Figure:
        """
        Plot actual vs predicted values
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name: Name of the model
        
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Scatter plot
        axes[0].scatter(y_true, y_pred, alpha=0.5, s=10)
        axes[0].plot([y_true.min(), y_true.max()], 
                    [y_true.min(), y_true.max()], 
                    'r--', lw=2, label='Perfect Prediction')
        axes[0].set_xlabel('Actual EMI (₹)', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Predicted EMI (₹)', fontsize=12, fontweight='bold')
        axes[0].set_title(f'Actual vs Predicted - {model_name}', 
                         fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Residual plot
        residuals = y_true - y_pred
        axes[1].scatter(y_pred, residuals, alpha=0.5, s=10)
        axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[1].set_xlabel('Predicted EMI (₹)', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Residuals (₹)', fontsize=12, fontweight='bold')
        axes[1].set_title(f'Residual Plot - {model_name}', 
                         fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_error_distribution(self, y_true: pd.Series, y_pred: np.ndarray,
                               model_name: str) -> plt.Figure:
        """
        Plot error distribution
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name: Name of the model
        
        Returns:
            Matplotlib figure
        """
        errors = y_true - y_pred
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(errors, bins=50, edgecolor='black', alpha=0.7)
        ax.axvline(x=0, color='r', linestyle='--', linewidth=2, label='Zero Error')
        ax.set_xlabel('Prediction Error (₹)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax.set_title(f'Error Distribution - {model_name}', 
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_feature_importance(self, model: Any, feature_names: list,
                               model_name: str, top_n: int = 20) -> plt.Figure:
        """
        Plot feature importance
        
        Args:
            model: Trained model
            feature_names: List of feature names
            model_name: Name of the model
            top_n: Number of top features to show
        
        Returns:
            Matplotlib figure
        """
        # Get feature importance
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_)
        else:
            return None
        
        # Create DataFrame
        feature_imp_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False).head(top_n)
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.barplot(data=feature_imp_df, y='feature', x='importance', ax=ax, palette='viridis')
        
        ax.set_xlabel('Importance', fontsize=12, fontweight='bold')
        ax.set_ylabel('Feature', fontsize=12, fontweight='bold')
        ax.set_title(f'Top {top_n} Feature Importances - {model_name}', 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        return fig
    
    @timer
    def train_model(self, model_name: str, model: Any, params: Dict,
                   X_train: pd.DataFrame, y_train: pd.Series,
                   X_val: pd.DataFrame, y_val: pd.Series,
                   feature_names: list) -> Dict:
        """
        Train a single model with MLflow tracking
        
        Args:
            model_name: Name of the model
            model: Model instance
            params: Model parameters
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            feature_names: List of feature names
        
        Returns:
            Dictionary with results
        """
        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"Training: {model_name}")
        self.logger.info(f"{'='*80}")
        
        with mlflow.start_run(run_name=model_name):
            # Log parameters
            mlflow.log_params(params)
            mlflow.log_param("model_type", model_name)
            mlflow.log_param("n_features", X_train.shape[1])
            mlflow.log_param("n_train_samples", X_train.shape[0])
            mlflow.log_param("n_val_samples", X_val.shape[0])
            
            # Train model
            self.logger.info("🔧 Training model...")
            model.fit(X_train, y_train)
            
            # Evaluate on training set
            self.logger.info("📊 Evaluating on training set...")
            train_metrics = self.evaluate_model(model, X_train, y_train)
            
            # Evaluate on validation set
            self.logger.info("📊 Evaluating on validation set...")
            val_metrics = self.evaluate_model(model, X_val, y_val)
            
            # Log metrics
            for metric_name, value in train_metrics.items():
                mlflow.log_metric(f"train_{metric_name}", value)
            
            for metric_name, value in val_metrics.items():
                mlflow.log_metric(f"val_{metric_name}", value)
            
            # Log model
            mlflow.sklearn.log_model(model, "model")
            
            # Generate and log prediction plot
            self.logger.info("📊 Generating prediction plots...")
            y_val_pred = model.predict(X_val)
            
            pred_fig = self.plot_predictions(y_val, y_val_pred, model_name)
            mlflow.log_figure(pred_fig, f"predictions_{model_name.replace(' ', '_')}.png")
            plt.close(pred_fig)
            
            # Generate and log error distribution
            error_fig = self.plot_error_distribution(y_val, y_val_pred, model_name)
            mlflow.log_figure(error_fig, f"error_dist_{model_name.replace(' ', '_')}.png")
            plt.close(error_fig)
            
            # Generate and log feature importance
            self.logger.info("📊 Generating feature importance...")
            fi_fig = self.plot_feature_importance(model, feature_names, model_name)
            if fi_fig:
                mlflow.log_figure(fi_fig, f"feature_importance_{model_name.replace(' ', '_')}.png")
                plt.close(fi_fig)
            
            # Print results
            self.logger.info(f"\n📊 Training Results:")
            self.logger.info(f"   RMSE: ₹{train_metrics['rmse']:.2f}")
            self.logger.info(f"   MAE: ₹{train_metrics['mae']:.2f}")
            self.logger.info(f"   R² Score: {train_metrics['r2_score']:.4f}")
            
            self.logger.info(f"\n📊 Validation Results:")
            self.logger.info(f"   RMSE: ₹{val_metrics['rmse']:.2f}")
            self.logger.info(f"   MAE: ₹{val_metrics['mae']:.2f}")
            self.logger.info(f"   R² Score: {val_metrics['r2_score']:.4f}")
            self.logger.info(f"   MAPE: {val_metrics['mape']:.2f}%")
            
            # Store results
            results = {
                'model': model,
                'model_name': model_name,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'params': params
            }
            
            # Check if best model (lower RMSE is better)
            if val_metrics['rmse'] < self.best_score:
                self.best_score = val_metrics['rmse']
                self.best_model = model
                self.best_model_name = model_name
                mlflow.log_metric("is_best_model", 1)
                self.logger.info(f"\n🏆 New best model! RMSE: ₹{self.best_score:.2f}")
            else:
                mlflow.log_metric("is_best_model", 0)
            
            self.logger.info(f"✅ {model_name} training completed!")
        
        return results
    
    @timer
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                        X_val: pd.DataFrame, y_val: pd.Series,
                        feature_names: list) -> Dict:
        """
        Train all regression models
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            feature_names: List of feature names
        
        Returns:
            Dictionary with all results
        """
        self.logger.info("\n" + "="*80)
        self.logger.info("🎯 TRAINING ALL REGRESSION MODELS")
        self.logger.info("="*80)
        
        configs = self.get_model_configs()
        
        for model_name, config in configs.items():
            try:
                results = self.train_model(
                    model_name=model_name,
                    model=config['model'],
                    params=config['params'],
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    feature_names=feature_names
                )
                
                self.results[model_name] = results
                self.models[model_name] = results['model']
                
            except Exception as e:
                self.logger.error(f"❌ Error training {model_name}: {str(e)}")
                continue
        
        # Print summary
        self.print_summary()
        
        return self.results
    
    def print_summary(self):
        """Print training summary"""
        self.logger.info("\n" + "="*80)
        self.logger.info("📋 TRAINING SUMMARY - REGRESSION MODELS")
        self.logger.info("="*80)
        
        # Create summary DataFrame
        summary_data = []
        for model_name, results in self.results.items():
            val_metrics = results['val_metrics']
            summary_data.append({
                'Model': model_name,
                'RMSE': f"₹{val_metrics['rmse']:.2f}",
                'MAE': f"₹{val_metrics['mae']:.2f}",
                'R² Score': f"{val_metrics['r2_score']:.4f}",
                'MAPE': f"{val_metrics['mape']:.2f}%"
            })
        
        summary_df = pd.DataFrame(summary_data)
        self.logger.info(f"\n{summary_df.to_string(index=False)}")
        
        self.logger.info(f"\n🏆 Best Model: {self.best_model_name}")
        self.logger.info(f"🎯 Best RMSE: ₹{self.best_score:.2f}")
        
        if self.best_score <= MAX_REGRESSION_RMSE:
            self.logger.info(f"✅ Best model meets maximum RMSE requirement (≤₹{MAX_REGRESSION_RMSE})")
        else:
            self.logger.warning(f"⚠️  Best model above maximum RMSE requirement (≤₹{MAX_REGRESSION_RMSE})")
        
        self.logger.info("="*80 + "\n")
    
    def save_best_model(self) -> bool:
        """
        Save the best model
        
        Returns:
            Success status
        """
        if self.best_model is None:
            self.logger.error("❌ No best model to save")
            return False
        
        try:
            # Save model
            joblib.dump(self.best_model, BEST_REGRESSION_MODEL_PATH)
            
            # Save metadata
            metadata = {
                'model_name': self.best_model_name,
                'rmse': self.best_score,
                'metrics': self.results[self.best_model_name]['val_metrics']
            }
            
            metadata_path = BEST_REGRESSION_MODEL_PATH.parent / "best_regression_metadata.pkl"
            joblib.dump(metadata, metadata_path)
            
            self.logger.info(f"✅ Best model saved: {BEST_REGRESSION_MODEL_PATH}")
            self.logger.info(f"✅ Metadata saved: {metadata_path}")
            
            return True
        
        except Exception as e:
            self.logger.error(f"❌ Error saving best model: {str(e)}")
            return False
    
    def get_results_dataframe(self) -> pd.DataFrame:
        """
        Get results as DataFrame
        
        Returns:
            DataFrame with results
        """
        data = []
        for model_name, results in self.results.items():
            val_metrics = results['val_metrics']
            data.append({
                'Model': model_name,
                'RMSE': val_metrics['rmse'],
                'MAE': val_metrics['mae'],
                'R² Score': val_metrics['r2_score'],
                'MAPE': val_metrics['mape']
            })
        
        return pd.DataFrame(data).sort_values('RMSE', ascending=True)


# Example usage and testing
if __name__ == "__main__":
    print("="*80)
    print("EMIPredict AI - Regression Models Training")
    print("="*80)
    
    # Load transformed data
    print("\n📂 Loading transformed data...")
    train_df = pd.read_csv(project_root / "data" / "processed" / "train_data.csv")
    val_df = pd.read_csv(project_root / "data" / "processed" / "validation_data.csv")
    
    # Prepare features and targets
    feature_cols = [col for col in train_df.columns 
                   if col not in ['emi_eligibility', 'emi_eligibility_encoded', 
                                 'max_monthly_emi', REGRESSION_TARGET]]
    
    X_train = train_df[feature_cols]
    y_train = train_df[REGRESSION_TARGET]
    X_val = val_df[feature_cols]
    y_val = val_df[REGRESSION_TARGET]
    
    print(f"   ✅ Training samples: {len(X_train):,}")
    print(f"   ✅ Validation samples: {len(X_val):,}")
    print(f"   ✅ Features: {len(feature_cols)}")
    
    # Initialize trainer
    trainer = RegressionModelTrainer()
    
    # Train all models
    results = trainer.train_all_models(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        feature_names=feature_cols
    )
    
    # Save best model
    trainer.save_best_model()
    
    # Save results
    results_df = trainer.get_results_dataframe()
    results_path = project_root / "data" / "processed" / "regression_results.csv"
    results_df.to_csv(results_path, index=False)
    
    print(f"\n✅ Results saved: {results_path}")
    print("\n🎯 Regression model training completed!")