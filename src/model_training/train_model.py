"""
Enhanced Model Training Module with Incremental Learning, Hyperparameter Optimization, and Efficient Management
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb
from typing import Dict, Any, Optional, Tuple, List
import logging
from datetime import datetime
import joblib
import json
from pathlib import Path
import optuna
from optuna.samplers import TPESampler

logger = logging.getLogger(__name__)

class ModelTrainer:
    """Advanced model training supporting multiple algorithms, hyperparameter tuning, incremental updates"""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.trained_models: Dict[str, Any] = {}
        self.training_history: Dict[str, Dict] = {}
        self.best_model: Optional[str] = None
        self.best_score: float = 0.0

    def get_model_configs(self) -> Dict[str, Dict]:
        """Default model hyperparameters which can be overridden or tuned"""
        return {
            'xgboost': {
                'objective': 'binary:logistic',
                'eval_metric': 'auc',
                'eta': 0.05,
                'max_depth': 6,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'min_child_weight': 1,
                'reg_alpha': 0.1,
                'reg_lambda': 1.0,
                'random_state': self.random_state,
                'verbosity': 0,
                'n_jobs': -1
            },
            'lightgbm': {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'learning_rate': 0.05,
                'num_leaves': 31,
                'feature_fraction': 0.8,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'min_child_samples': 20,
                'reg_alpha': 0.1,
                'reg_lambda': 1.0,
                'random_state': self.random_state,
                'verbosity': -1,
                'n_jobs': -1
            },
            'random_forest': {
                'n_estimators': 200,
                'max_depth': 15,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'max_features': 'sqrt',
                'random_state': self.random_state,
                'n_jobs': -1
            },
            'gradient_boosting': {
                'n_estimators': 200,
                'learning_rate': 0.1,
                'max_depth': 6,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'subsample': 0.8,
                'random_state': self.random_state
            },
            'logistic_regression': {
                'C': 1.0,
                'penalty': 'l2',
                'solver': 'liblinear',
                'random_state': self.random_state,
                'max_iter': 1000
            }
        }

    def _optuna_objective(self, trial: optuna.Trial, X_train: np.ndarray, y_train: np.ndarray,
                          model_name: str, n_folds: int = 3) -> float:
        """Objective function for Optuna hyperparameter tuning"""

        if model_name == 'xgboost':
            params = {
                'objective': 'binary:logistic',
                'eval_metric': 'auc',
                'eta': trial.suggest_float('eta', 0.01, 0.3, log=True),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 2.0),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 10.0, log=True),
                'random_state': self.random_state,
                'verbosity': 0,
                'n_jobs': -1
            }
            dtrain = xgb.DMatrix(X_train, label=y_train)
            cv_result = xgb.cv(
                params, dtrain,
                nfold=n_folds,
                num_boost_round=200,
                early_stopping_rounds=20,
                metrics='auc',
                seed=self.random_state,
                verbose_eval=False
            )
            return cv_result['test-auc-mean'].max()

        elif model_name == 'lightgbm':
            params = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'num_leaves': trial.suggest_int('num_leaves', 15, 255),
                'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 1.0),
                'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 1.0),
                'bagging_freq': trial.suggest_int('bagging_freq', 1, 10),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 2.0),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 10.0, log=True),
                'random_state': self.random_state,
                'verbosity': -1,
                'n_jobs': -1
            }
            lgb_train = lgb.Dataset(X_train, label=y_train)
            cv_result = lgb.cv(
                params, lgb_train,
                nfold=n_folds,
                num_boost_round=200,
                early_stopping_rounds=20,
                metrics='auc',
                seed=self.random_state,
                verbose_eval=False
            )
            return max(cv_result['auc-mean'])

        else:
            raise NotImplementedError(f"Optuna tuning not implemented for {model_name}")

    def auto_tune_and_train(self, model_name: str, X_train: np.ndarray, y_train: np.ndarray,
                           n_trials: int = 40, n_folds: int = 3) -> Tuple[Any, Dict[str, Any]]:
        """Perform hyperparameter tuning with Optuna and train final model"""

        def objective(trial):
            return self._optuna_objective(trial, X_train, y_train, model_name, n_folds)

        study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=self.random_state))
        logger.info(f"Starting Optuna tuning for {model_name}")
        study.optimize(objective, n_trials=n_trials)
        logger.info(f"Best Optuna params: {study.best_params}")

        best_params = study.best_params.copy()
        if model_name == 'xgboost':
            best_params.update({
                'objective': 'binary:logistic',
                'eval_metric': 'auc',
                'random_state': self.random_state,
                'verbosity': 0,
                'n_jobs': -1
            })
            dtrain = xgb.DMatrix(X_train, label=y_train)
            model = xgb.train(best_params, dtrain, num_boost_round=500)
        elif model_name == 'lightgbm':
            best_params.update({
                'objective': 'binary',
                'metric': 'auc',
                'random_state': self.random_state,
                'verbosity': -1,
                'n_jobs': -1
            })
            train_data = lgb.Dataset(X_train, label=y_train)
            model = lgb.train(best_params, train_data, num_boost_round=500)
        else:
            raise NotImplementedError("Auto tuning is implemented only for xgboost and lightgbm.")

        # Evaluate final model on training set (could add validation later)
        if model_name == 'xgboost':
            y_pred_train = model.predict(xgb.DMatrix(X_train))
        elif model_name == 'lightgbm':
            y_pred_train = model.predict(X_train, num_iteration=model.best_iteration if hasattr(model, 'best_iteration') else None)
        else:
            y_pred_train = None  # Should not occur

        train_auc = roc_auc_score(y_train, y_pred_train) if y_pred_train is not None else None
        metrics = {
            'train_auc': train_auc,
            'best_params': study.best_params,
            'trials': n_trials,
            'trained_at': datetime.now().isoformat()
        }

        self.trained_models[model_name] = model
        self.training_history[model_name] = metrics
        self.best_model = model_name
        self.best_score = train_auc if train_auc else 0.0

        logger.info(f"Completed tuning and training for {model_name} with train AUC {train_auc:.4f}" if train_auc else
                    f"Completed tuning and training for {model_name}")

        return model, metrics

    def train_multiple(self, X_train: np.ndarray, y_train: np.ndarray,
                       X_val: np.ndarray, y_val: np.ndarray,
                       model_list: Optional[List[str]] = None) -> Dict[str, Tuple[Any, Dict]]:
        """Train multiple models with default params and optionally tune"""

        if model_list is None:
            model_list = ['xgboost', 'lightgbm', 'random_forest', 'logistic_regression']

        results = {}

        for model_name in model_list:
            logger.info(f"Starting training for {model_name}")

            try:
                if model_name in ['xgboost', 'lightgbm']:
                    # Perform auto tuning
                    model, metrics = self.auto_tune_and_train(model_name, X_train, y_train)
                else:
                    # Train sklearn models
                    params = self.get_model_configs().get(model_name, {})
                    if model_name == 'random_forest':
                        from sklearn.ensemble import RandomForestClassifier
                        model = RandomForestClassifier(**params)
                    elif model_name == 'gradient_boosting':
                        from sklearn.ensemble import GradientBoostingClassifier
                        model = GradientBoostingClassifier(**params)
                    elif model_name == 'logistic_regression':
                        from sklearn.linear_model import LogisticRegression
                        model = LogisticRegression(**params)
                    else:
                        raise ValueError(f"Unknown model {model_name}")

                    model.fit(X_train, y_train)
                    y_pred_train = model.predict_proba(X_train)[:, 1]
                    y_pred_val = model.predict_proba(X_val)[:, 1]

                    train_auc = roc_auc_score(y_train, y_pred_train)
                    val_auc = roc_auc_score(y_val, y_pred_val)

                    metrics = {
                        'train_auc': train_auc,
                        'val_auc': val_auc,
                        'trained_at': datetime.now().isoformat()
                    }
                    self.trained_models[model_name] = model
                    self.training_history[model_name] = metrics

                results[model_name] = (model, metrics)
                if metrics['train_auc'] and metrics['train_auc'] > self.best_score:
                    self.best_score = metrics['train_auc']
                    self.best_model = model_name

                logger.info(f"Training completed for {model_name} with AUC {metrics.get('train_auc', 0):.4f}")

            except Exception as e:
                logger.error(f"Training failed for {model_name}: {e}")
                continue

        logger.info(f"Best model: {self.best_model} with AUC {self.best_score:.4f}")
        return results

    def ensemble_predictions(self, X: np.ndarray, models: Dict[str, Any],
                             weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """Weighted ensemble prediction from models"""

        if weights is None:
            weights = {name: 1.0 / len(models) for name in models}

        preds = []
        for name, model in models.items():
            if name == 'xgboost':
                dmatrix = xgb.DMatrix(X) if not hasattr(X, "values") else xgb.DMatrix(X.values)
                pred = model.predict(dmatrix)
            elif name == 'lightgbm':
                pred = model.predict(X, num_iteration=model.best_iteration if hasattr(model, "best_iteration") else None)
            else:
                pred = model.predict_proba(X)[:, 1]
            preds.append(pred * weights.get(name, 1.0))

        ensemble_pred = np.sum(preds, axis=0)
        logger.info(f"Generated ensemble prediction from models: {list(models.keys())}")
        return ensemble_pred

    def save_models(self, save_dir: str):
        """Save all trained models to disk with metadata"""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        for model_name, model in self.trained_models.items():
            model_path = save_dir / f"{model_name}_model.pkl"
            try:
                if model_name in ['xgboost', 'lightgbm']:
                    ext = '.txt' if model_name == 'xgboost' else '.txt'
                    model.save_model(str(model_path).replace('.pkl', ext))
                else:
                    joblib.dump(model, model_path)
                logger.info(f"Saved {model_name} model to {model_path}")
            except Exception as e:
                logger.error(f"Error saving model {model_name}: {e}")

        # Save training history
        history_path = save_dir / "training_history.json"
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2, default=str)

        metadata = {
            "best_model": self.best_model,
            "best_score": self.best_score,
            "saved_at": datetime.now().isoformat(),
            "models_trained": list(self.trained_models.keys()),
        }
        metadata_path = save_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Saved metadata to {metadata_path}")
