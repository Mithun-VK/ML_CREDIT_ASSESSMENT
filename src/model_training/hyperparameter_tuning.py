"""
Hyperparameter Tuning Module
Advanced hyperparameter optimization using multiple strategies
"""

import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.metrics import make_scorer, roc_auc_score
import optuna
from typing import Dict, Any, List, Callable, Optional
import logging
from datetime import datetime
import json

logger = logging.getLogger(__name__)


class HyperparameterTuner:
    """Advanced hyperparameter tuning with multiple optimization strategies"""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.tuning_results = {}
        
    def get_parameter_grids(self) -> Dict[str, Dict]:
        """Get parameter grids for different models"""
        return {
            'xgboost': {
                'eta': [0.01, 0.05, 0.1, 0.2],
                'max_depth': [3, 4, 5, 6, 7],
                'subsample': [0.7, 0.8, 0.9, 1.0],
                'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
                'min_child_weight': [1, 3, 5],
                'reg_alpha': [0, 0.1, 0.5, 1.0],
                'reg_lambda': [0.1, 1.0, 5.0, 10.0]
            },
            'lightgbm': {
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'num_leaves': [15, 31, 63, 127],
                'feature_fraction': [0.7, 0.8, 0.9, 1.0],
                'bagging_fraction': [0.7, 0.8, 0.9, 1.0],
                'min_child_samples': [10, 20, 30, 50],
                'reg_alpha': [0, 0.1, 0.5, 1.0],
                'reg_lambda': [0.1, 1.0, 5.0, 10.0]
            },
            'random_forest': {
                'n_estimators': [100, 200, 300, 500],
                'max_depth': [5, 10, 15, 20, None],
                'min_samples_split': [2, 5, 10, 20],
                'min_samples_leaf': [1, 2, 4, 8],
                'max_features': ['sqrt', 'log2', 0.3, 0.5]
            },
            'logistic_regression': {
                'C': [0.01, 0.1, 1.0, 10.0, 100.0],
                'penalty': ['l1', 'l2', 'elasticnet'],
                'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9],
                'solver': ['liblinear', 'saga']
            }
        }
        
    def grid_search_tuning(self, model, param_grid: Dict, X_train: np.ndarray, 
                          y_train: np.ndarray, cv: int = 5, 
                          scoring: str = 'roc_auc', n_jobs: int = -1) -> Dict[str, Any]:
        """Perform grid search hyperparameter tuning"""
        
        logger.info(f"Starting grid search tuning with {len(param_grid)} parameters")
        
        scorer = make_scorer(roc_auc_score, needs_proba=True)
        
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            cv=cv,
            scoring=scorer,
            n_jobs=n_jobs,
            verbose=1,
            return_train_score=True
        )
        
        start_time = datetime.now()
        grid_search.fit(X_train, y_train)
        end_time = datetime.now()
        
        results = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'best_estimator': grid_search.best_estimator_,
            'cv_results': grid_search.cv_results_,
            'tuning_time': (end_time - start_time).total_seconds(),
            'method': 'grid_search'
        }
        
        logger.info(f"Grid search completed in {results['tuning_time']:.2f} seconds")
        logger.info(f"Best score: {results['best_score']:.4f}")
        logger.info(f"Best params: {results['best_params']}")
        
        return results
        
    def random_search_tuning(self, model, param_distributions: Dict, X_train: np.ndarray,
                           y_train: np.ndarray, n_iter: int = 100, cv: int = 5,
                           scoring: str = 'roc_auc', n_jobs: int = -1) -> Dict[str, Any]:
        """Perform random search hyperparameter tuning"""
        
        logger.info(f"Starting random search tuning with {n_iter} iterations")
        
        scorer = make_scorer(roc_auc_score, needs_proba=True)
        
        random_search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_distributions,
            n_iter=n_iter,
            cv=cv,
            scoring=scorer,
            n_jobs=n_jobs,
            verbose=1,
            random_state=self.random_state,
            return_train_score=True
        )
        
        start_time = datetime.now()
        random_search.fit(X_train, y_train)
        end_time = datetime.now()
        
        results = {
            'best_params': random_search.best_params_,
            'best_score': random_search.best_score_,
            'best_estimator': random_search.best_estimator_,
            'cv_results': random_search.cv_results_,
            'tuning_time': (end_time - start_time).total_seconds(),
            'method': 'random_search'
        }
        
        logger.info(f"Random search completed in {results['tuning_time']:.2f} seconds")
        logger.info(f"Best score: {results['best_score']:.4f}")
        logger.info(f"Best params: {results['best_params']}")
        
        return results
        
    def optuna_tuning(self, model_class, X_train: np.ndarray, y_train: np.ndarray,
                     model_type: str, n_trials: int = 100, cv: int = 5) -> Dict[str, Any]:
        """Perform Bayesian optimization using Optuna"""
        
        def objective(trial):
            # Define parameter search space based on model type
            if model_type == 'xgboost':
                params = {
                    'eta': trial.suggest_float('eta', 0.01, 0.3, log=True),
                    'max_depth': trial.suggest_int('max_depth', 3, 10),
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                    'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                    'reg_alpha': trial.suggest_float('reg_alpha', 0, 2.0),
                    'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 10.0, log=True),
                    'random_state': self.random_state
                }
            elif model_type == 'lightgbm':
                params = {
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                    'num_leaves': trial.suggest_int('num_leaves', 10, 200),
                    'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 1.0),
                    'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 1.0),
                    'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
                    'reg_alpha': trial.suggest_float('reg_alpha', 0, 2.0),
                    'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 10.0, log=True),
                    'random_state': self.random_state,
                    'verbosity': -1
                }
            elif model_type == 'random_forest':
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 50, 500),
                    'max_depth': trial.suggest_int('max_depth', 3, 20),
                    'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                    'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                    'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', 0.3, 0.5]),
                    'random_state': self.random_state,
                    'n_jobs': -1
                }
            else:
                raise ValueError(f"Unsupported model type: {model_type}")
                
            model = model_class(**params)
            
            # Perform cross-validation
            scorer = make_scorer(roc_auc_score, needs_proba=True)
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring=scorer, n_jobs=-1)
            
            return scores.mean()
            
        logger.info(f"Starting Optuna optimization with {n_trials} trials")
        
        study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=self.random_state))
        
        start_time = datetime.now()
        study.optimize(objective, n_trials=n_trials)
        end_time = datetime.now()
        
        # Train best model
        best_model = model_class(**study.best_params)
        best_model.fit(X_train, y_train)
        
        results = {
            'best_params': study.best_params,
            'best_score': study.best_value,
            'best_estimator': best_model,
            'study': study,
            'tuning_time': (end_time - start_time).total_seconds(),
            'method': 'optuna',
            'n_trials': n_trials
        }
        
        logger.info(f"Optuna optimization completed in {results['tuning_time']:.2f} seconds")
        logger.info(f"Best score: {results['best_score']:.4f}")
        logger.info(f"Best params: {results['best_params']}")
        
        return results
        
    def compare_tuning_methods(self, model_class, X_train: np.ndarray, y_train: np.ndarray,
                             model_type: str) -> Dict[str, Dict[str, Any]]:
        """Compare different tuning methods"""
        
        results = {}
        param_grid = self.get_parameter_grids()[model_type]
        
        # Grid Search (limited for speed)
        limited_grid = {k: v[:2] for k, v in param_grid.items()}  # Limit to 2 values per param
        try:
            results['grid_search'] = self.grid_search_tuning(
                model_class(), limited_grid, X_train, y_train, cv=3
            )
        except Exception as e:
            logger.error(f"Grid search failed: {str(e)}")
            
        # Random Search
        try:
            results['random_search'] = self.random_search_tuning(
                model_class(), param_grid, X_train, y_train, n_iter=50, cv=3
            )
        except Exception as e:
            logger.error(f"Random search failed: {str(e)}")
            
        # Optuna
        try:
            results['optuna'] = self.optuna_tuning(
                model_class, X_train, y_train, model_type, n_trials=50, cv=3
            )
        except Exception as e:
            logger.error(f"Optuna optimization failed: {str(e)}")
            
        # Compare results
        comparison = {}
        for method, result in results.items():
            comparison[method] = {
                'best_score': result['best_score'],
                'tuning_time': result['tuning_time'],
                'best_params': result['best_params']
            }
            
        logger.info("Tuning method comparison:")
        for method, comp in comparison.items():
            logger.info(f"{method}: Score={comp['best_score']:.4f}, Time={comp['tuning_time']:.2f}s")
            
        self.tuning_results[model_type] = results
        
        return results
        
    def save_tuning_results(self, filepath: str):
        """Save tuning results to file"""
        # Convert non-serializable objects
        serializable_results = {}
        for model_type, methods in self.tuning_results.items():
            serializable_results[model_type] = {}
            for method, result in methods.items():
                serializable_results[model_type][method] = {
                    'best_params': result['best_params'],
                    'best_score': result['best_score'],
                    'tuning_time': result['tuning_time'],
                    'method': result['method']
                }
                
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2, default=str)
            
        logger.info(f"Tuning results saved to {filepath}")
