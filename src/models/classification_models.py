"""
Classification Models Module for EMIPredict AI Platform
Trains multiple classification models with MLflow tracking
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
    roc_curve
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
    CLASSIFICATION_TARGET, CLASSIFICATION_MODELS,
    MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_CLASSIFICATION,
    BEST_CLASSIFICATION_MODEL_PATH, MIN_CLASSIFICATION_ACCURACY
)
from src.utils.helpers import setup_logger, timer


class ClassificationModelTrainer:
    """
    Train and evaluate classification models
    """
    
    def __init__(self):
        """Initialize Classification Model Trainer"""
        self.logger = setup_logger('ClassificationTrainer')
        
        # Setup MLflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_CLASSIFICATION)
        
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.best_score = 0
        
        self.logger.info("✅ Classification Model Trainer initialized")
        self.logger.info(f"📊 MLflow Tracking URI: {MLFLOW_TRACKING_URI}")
        self.logger.info(f"🎯 Experiment: {MLFLOW_EXPERIMENT_CLASSIFICATION}")
    
    def get_model_configs(self) -> Dict[str, Dict]:
        """
        Get model configurations
        
        Returns:
            Dictionary of model configurations
        """
        configs = {
            'Logistic Regression': {
                'model': LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                    class_weight='balanced'
                ),
                'params': {
                    'max_iter': 1000,
                    'solver': 'lbfgs',
                    'class_weight': 'balanced'
                }
            },
            'Random Forest Classifier': {
                'model': RandomForestClassifier(
                    n_estimators=100,
                    max_depth=15,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                    class_weight='balanced'
                ),
                'params': {
                    'n_estimators': 100,
                    'max_depth': 15,
                    'min_samples_split': 5,
                    'min_samples_leaf': 2
                }
            },
            'XGBoost Classifier': {
                'model': XGBClassifier(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=-1,
                    eval_metric='mlogloss'
                ),
                'params': {
                    'n_estimators': 100,
                    'max_depth': 6,
                    'learning_rate': 0.1,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8
                }
            },
            'Gradient Boosting Classifier': {
                'model': GradientBoostingClassifier(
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
            'Decision Tree Classifier': {
                'model': DecisionTreeClassifier(
                    max_depth=10,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                    class_weight='balanced'
                ),
                'params': {
                    'max_depth': 10,
                    'min_samples_split': 5,
                    'min_samples_leaf': 2
                }
            },
            'Support Vector Classifier': {
                'model': SVC(
                    kernel='rbf',
                    C=1.0,
                    gamma='scale',
                    random_state=42,
                    probability=True,
                    class_weight='balanced'
                ),
                'params': {
                    'kernel': 'rbf',
                    'C': 1.0,
                    'gamma': 'scale'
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
        y_pred_proba = model.predict_proba(X_test)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision_macro': precision_score(y_test, y_pred, average='macro', zero_division=0),
            'precision_weighted': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall_macro': recall_score(y_test, y_pred, average='macro', zero_division=0),
            'recall_weighted': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_macro': f1_score(y_test, y_pred, average='macro', zero_division=0),
            'f1_weighted': f1_score(y_test, y_pred, average='weighted', zero_division=0)
        }
        
        # ROC AUC (for multiclass)
        try:
            metrics['roc_auc_ovr'] = roc_auc_score(y_test, y_pred_proba, 
                                                   multi_class='ovr', average='weighted')
            metrics['roc_auc_ovo'] = roc_auc_score(y_test, y_pred_proba, 
                                                   multi_class='ovo', average='weighted')
        except:
            metrics['roc_auc_ovr'] = 0.0
            metrics['roc_auc_ovo'] = 0.0
        
        return metrics
    
    def plot_confusion_matrix(self, y_true: pd.Series, y_pred: np.ndarray,
                             model_name: str, class_names: list) -> plt.Figure:
        """
        Plot confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of the model
            class_names: List of class names
        
        Returns:
            Matplotlib figure
        """
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names,
                   ax=ax, cbar_kws={'label': 'Count'})
        
        ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
        ax.set_title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        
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
            importances = np.abs(model.coef_[0])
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
            
            # Generate and log confusion matrix
            self.logger.info("📊 Generating confusion matrix...")
            y_val_pred = model.predict(X_val)
            class_names = ['Eligible', 'High_Risk', 'Not_Eligible']
            
            cm_fig = self.plot_confusion_matrix(y_val, y_val_pred, model_name, class_names)
            mlflow.log_figure(cm_fig, f"confusion_matrix_{model_name.replace(' ', '_')}.png")
            plt.close(cm_fig)
            
            # Generate and log feature importance
            self.logger.info("📊 Generating feature importance...")
            fi_fig = self.plot_feature_importance(model, feature_names, model_name)
            if fi_fig:
                mlflow.log_figure(fi_fig, f"feature_importance_{model_name.replace(' ', '_')}.png")
                plt.close(fi_fig)
            
            # Print results
            self.logger.info(f"\n📊 Training Results:")
            self.logger.info(f"   Accuracy: {train_metrics['accuracy']:.4f}")
            self.logger.info(f"   F1 Score (Weighted): {train_metrics['f1_weighted']:.4f}")
            
            self.logger.info(f"\n📊 Validation Results:")
            self.logger.info(f"   Accuracy: {val_metrics['accuracy']:.4f}")
            self.logger.info(f"   Precision (Weighted): {val_metrics['precision_weighted']:.4f}")
            self.logger.info(f"   Recall (Weighted): {val_metrics['recall_weighted']:.4f}")
            self.logger.info(f"   F1 Score (Weighted): {val_metrics['f1_weighted']:.4f}")
            self.logger.info(f"   ROC AUC (OVR): {val_metrics['roc_auc_ovr']:.4f}")
            
            # Store results
            results = {
                'model': model,
                'model_name': model_name,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'params': params
            }
            
            # Check if best model
            if val_metrics['accuracy'] > self.best_score:
                self.best_score = val_metrics['accuracy']
                self.best_model = model
                self.best_model_name = model_name
                mlflow.log_metric("is_best_model", 1)
                self.logger.info(f"\n🏆 New best model! Accuracy: {self.best_score:.4f}")
            else:
                mlflow.log_metric("is_best_model", 0)
            
            self.logger.info(f"✅ {model_name} training completed!")
        
        return results
    
    @timer
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                        X_val: pd.DataFrame, y_val: pd.Series,
                        feature_names: list) -> Dict:
        """
        Train all classification models
        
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
        self.logger.info("🎯 TRAINING ALL CLASSIFICATION MODELS")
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
        self.logger.info("📋 TRAINING SUMMARY - CLASSIFICATION MODELS")
        self.logger.info("="*80)
        
        # Create summary DataFrame
        summary_data = []
        for model_name, results in self.results.items():
            val_metrics = results['val_metrics']
            summary_data.append({
                'Model': model_name,
                'Accuracy': f"{val_metrics['accuracy']:.4f}",
                'Precision': f"{val_metrics['precision_weighted']:.4f}",
                'Recall': f"{val_metrics['recall_weighted']:.4f}",
                'F1-Score': f"{val_metrics['f1_weighted']:.4f}",
                'ROC-AUC': f"{val_metrics['roc_auc_ovr']:.4f}"
            })
        
        summary_df = pd.DataFrame(summary_data)
        self.logger.info(f"\n{summary_df.to_string(index=False)}")
        
        self.logger.info(f"\n🏆 Best Model: {self.best_model_name}")
        self.logger.info(f"🎯 Best Accuracy: {self.best_score:.4f}")
        
        if self.best_score >= MIN_CLASSIFICATION_ACCURACY:
            self.logger.info(f"✅ Best model meets minimum accuracy requirement ({MIN_CLASSIFICATION_ACCURACY:.2f})")
        else:
            self.logger.warning(f"⚠️  Best model below minimum accuracy requirement ({MIN_CLASSIFICATION_ACCURACY:.2f})")
        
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
            joblib.dump(self.best_model, BEST_CLASSIFICATION_MODEL_PATH)
            
            # Save metadata
            metadata = {
                'model_name': self.best_model_name,
                'accuracy': self.best_score,
                'metrics': self.results[self.best_model_name]['val_metrics']
            }
            
            metadata_path = BEST_CLASSIFICATION_MODEL_PATH.parent / "best_classification_metadata.pkl"
            joblib.dump(metadata, metadata_path)
            
            self.logger.info(f"✅ Best model saved: {BEST_CLASSIFICATION_MODEL_PATH}")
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
                'Accuracy': val_metrics['accuracy'],
                'Precision (Weighted)': val_metrics['precision_weighted'],
                'Recall (Weighted)': val_metrics['recall_weighted'],
                'F1-Score (Weighted)': val_metrics['f1_weighted'],
                'ROC-AUC (OVR)': val_metrics['roc_auc_ovr']
            })
        
        return pd.DataFrame(data).sort_values('Accuracy', ascending=False)


# Example usage and testing
if __name__ == "__main__":
    print("="*80)
    print("EMIPredict AI - Classification Models Training")
    print("="*80)
    
    # Load transformed data
    print("\n📂 Loading transformed data...")
    train_df = pd.read_csv(project_root / "data" / "processed" / "train_data.csv")
    val_df = pd.read_csv(project_root / "data" / "processed" / "validation_data.csv")
    
    # Prepare features and targets
    target_col = f'{CLASSIFICATION_TARGET}_encoded'
    
    feature_cols = [col for col in train_df.columns 
                   if col not in [CLASSIFICATION_TARGET, target_col, 'max_monthly_emi']]
    
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_val = val_df[feature_cols]
    y_val = val_df[target_col]
    
    print(f"   ✅ Training samples: {len(X_train):,}")
    print(f"   ✅ Validation samples: {len(X_val):,}")
    print(f"   ✅ Features: {len(feature_cols)}")
    
    # Initialize trainer
    trainer = ClassificationModelTrainer()
    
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
    results_path = project_root / "data" / "processed" / "classification_results.csv"
    results_df.to_csv(results_path, index=False)
    
    print(f"\n✅ Results saved: {results_path}")
    print("\n🎯 Classification model training completed!")