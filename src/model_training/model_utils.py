"""
Enhanced Model Utilities Module
Model loading, prediction, and deployment utilities
"""

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from typing import Any, Dict, List, Optional, Union, Tuple
import logging
from pathlib import Path
import json
from datetime import datetime
import pickle

logger = logging.getLogger(__name__)


class ModelManager:
    """Enhanced model management with versioning and monitoring"""
    
    def __init__(self):
        self.loaded_models = {}
        self.model_metadata = {}
        self.prediction_history = []
        
    def load_model(self, model_path: str, model_type: str = 'auto') -> Any:
        """Load model with automatic type detection"""
        
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
            
        try:
            if model_type == 'auto':
                # Auto-detect model type from file extension or content
                if model_path.suffix == '.txt':
                    # Likely XGBoost or LightGBM
                    if 'xgb' in model_path.name.lower():
                        model_type = 'xgboost'
                    elif 'lgb' in model_path.name.lower():
                        model_type = 'lightgbm'
                elif model_path.suffix == '.pkl':
                    model_type = 'sklearn'
                    
            if model_type == 'xgboost':
                model = xgb.Booster()
                model.load_model(str(model_path))
            elif model_type == 'lightgbm':
                model = lgb.Booster(model_file=str(model_path))
            else:
                model = joblib.load(model_path)
                
            # Load metadata if available
            metadata_path = model_path.parent / f"{model_path.stem}_metadata.json"
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                self.model_metadata[str(model_path)] = metadata
                
            self.loaded_models[str(model_path)] = model
            logger.info(f"Successfully loaded {model_type} model from {model_path}")
            
            return model
            
        except Exception as e:
            logger.error(f"Error loading model from {model_path}: {str(e)}")
            raise
            
    def predict_single(self, model: Any, preprocessor: Any, X: Union[pd.DataFrame, np.ndarray],
                      model_type: str = 'auto') -> Dict[str, Any]:
        """Make prediction for single sample with preprocessing"""
        
        try:
            # Preprocess input
            if preprocessor is not None:
                if hasattr(preprocessor, 'transform'):
                    X_processed = preprocessor.transform(X)
                else:
                    X_processed = X
            else:
                X_processed = X
                
            # Make prediction based on model type
            if model_type == 'xgboost' or str(type(model)).find('xgboost') != -1:
                if hasattr(X_processed, 'values'):
                    dmatrix = xgb.DMatrix(X_processed.values)
                else:
                    dmatrix = xgb.DMatrix(X_processed)
                prob = model.predict(dmatrix)[0]
                
            elif model_type == 'lightgbm' or str(type(model)).find('lightgbm') != -1:
                prob = model.predict(X_processed)[0]
                
            else:
                # Scikit-learn models
                prob = model.predict_proba(X_processed)[0, 1]
                
            # Convert probability to credit score (300-900 range)
            credit_score = self._probability_to_credit_score(prob)
            
            # Determine risk category and recommendation
            risk_category = self._get_risk_category(credit_score)
            recommendation = self._get_recommendation(risk_category, prob)
            
            result = {
                'probability': float(prob),
                'credit_score': int(credit_score),
                'risk_category': risk_category,
                'recommendation': recommendation,
                'confidence': self._calculate_confidence(prob),
                'prediction_timestamp': datetime.now().isoformat()
            }
            
            # Log prediction for monitoring
            self.prediction_history.append(result)
            
            return result
            
        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            raise
            
    def predict_batch(self, model: Any, preprocessor: Any, X: Union[pd.DataFrame, np.ndarray],
                     model_type: str = 'auto', batch_size: int = 1000) -> List[Dict[str, Any]]:
        """Make batch predictions with memory management"""
        
        results = []
        n_samples = len(X)
        
        for i in range(0, n_samples, batch_size):
            end_idx = min(i + batch_size, n_samples)
            X_batch = X[i:end_idx] if isinstance(X, np.ndarray) else X.iloc[i:end_idx]
            
            try:
                # Preprocess batch
                if preprocessor is not None:
                    X_processed = preprocessor.transform(X_batch)
                else:
                    X_processed = X_batch
                    
                # Make predictions
                if model_type == 'xgboost' or str(type(model)).find('xgboost') != -1:
                    if hasattr(X_processed, 'values'):
                        dmatrix = xgb.DMatrix(X_processed.values)
                    else:
                        dmatrix = xgb.DMatrix(X_processed)
                    probs = model.predict(dmatrix)
                    
                elif model_type == 'lightgbm' or str(type(model)).find('lightgbm') != -1:
                    probs = model.predict(X_processed)
                    
                else:
                    probs = model.predict_proba(X_processed)[:, 1]
                    
                # Process each prediction
                for j, prob in enumerate(probs):
                    credit_score = self._probability_to_credit_score(prob)
                    risk_category = self._get_risk_category(credit_score)
                    recommendation = self._get_recommendation(risk_category, prob)
                    
                    result = {
                        'sample_index': i + j,
                        'probability': float(prob),
                        'credit_score': int(credit_score),
                        'risk_category': risk_category,
                        'recommendation': recommendation,
                        'confidence': self._calculate_confidence(prob),
                        'prediction_timestamp': datetime.now().isoformat()
                    }
                    
                    results.append(result)
                    
            except Exception as e:
                logger.error(f"Error in batch prediction for samples {i}-{end_idx}: {str(e)}")
                continue
                
        logger.info(f"Completed batch prediction for {len(results)} samples")
        return results
        
    def _probability_to_credit_score(self, probability: float) -> float:
        """Convert default probability to credit score (300-900 scale)"""
        # Lower probability of default = higher credit score
        # Using logistic transformation for smooth mapping
        
        # Clamp probability to avoid extreme values
        prob = max(0.001, min(0.999, probability))
        
        # Convert to credit score scale
        # High probability of default (close to 1) -> Low score (close to 300)
        # Low probability of default (close to 0) -> High score (close to 900)
        
        odds = prob / (1 - prob)
        log_odds = np.log(odds)
        
        # Map log odds to credit score range
        # Typical range: log_odds from -6 to 6
        score = 600 - (log_odds * 50)  # Center around 600
        
        # Ensure score is in valid range
        score = max(300, min(900, score))
        
        return score
        
    def _get_risk_category(self, credit_score: float) -> str:
        """Determine risk category based on credit score"""
        if credit_score >= 750:
            return "Low"
        elif credit_score >= 600:
            return "Medium"
        else:
            return "High"
            
    def _get_recommendation(self, risk_category: str, probability: float) -> str:
        """Get lending recommendation based on risk"""
        if risk_category == "Low":
            return "APPROVE"
        elif risk_category == "Medium":
            if probability < 0.3:
                return "APPROVE"
            else:
                return "CONDITIONAL_APPROVE"
        else:
            return "REJECT"
            
    def _calculate_confidence(self, probability: float) -> float:
        """Calculate prediction confidence based on probability"""
        # Higher confidence when probability is closer to 0 or 1
        # Lower confidence when probability is around 0.5
        
        distance_from_center = abs(probability - 0.5)
        confidence = 0.5 + distance_from_center
        
        return min(1.0, confidence)
        
    def create_prediction_explanation(self, model: Any, X_processed: np.ndarray,
                                    feature_names: List[str] = None,
                                    top_features: int = 5) -> Dict[str, Any]:
        """Create explanation for model prediction"""
        
        explanation = {}
        
        # Feature importance for tree-based models
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            
            if feature_names is None:
                feature_names = [f'feature_{i}' for i in range(len(importances))]
                
            # Get top contributing features
            feature_contributions = []
            for i, (name, importance) in enumerate(zip(feature_names, importances)):
                if i < len(X_processed.flatten()):
                    contribution = importance * X_processed.flatten()[i]
                    feature_contributions.append({
                        'feature': name,
                        'value': float(X_processed.flatten()[i]),
                        'importance': float(importance),
                        'contribution': float(contribution)
                    })
                    
            # Sort by absolute contribution
            feature_contributions.sort(key=lambda x: abs(x['contribution']), reverse=True)
            
            explanation = {
                'top_features': feature_contributions[:top_features],
                'explanation_method': 'feature_importance',
                'total_features': len(feature_names)
            }
            
        return explanation
        
    def save_prediction_history(self, filepath: str):
        """Save prediction history for monitoring"""
        with open(filepath, 'w') as f:
            json.dump(self.prediction_history, f, indent=2, default=str)
        logger.info(f"Prediction history saved to {filepath}")
        
    def get_model_performance_summary(self, model_path: str) -> Dict[str, Any]:
        """Get performance summary for loaded model"""
        
        if model_path in self.model_metadata:
            metadata = self.model_metadata[model_path]
            
            # Get recent predictions
            recent_predictions = self.prediction_history[-100:] if self.prediction_history else []
            
            summary = {
                'model_path': model_path,
                'training_metrics': metadata.get('training_metrics', {}),
                'recent_predictions_count': len(recent_predictions),
                'avg_prediction_score': np.mean([p['credit_score'] for p in recent_predictions]) if recent_predictions else 0,
                'risk_distribution': self._calculate_risk_distribution(recent_predictions),
                'last_prediction': recent_predictions[-1] if recent_predictions else None
            }
            
            return summary
            
        return {'error': 'No metadata available for model'}
        
    def _calculate_risk_distribution(self, predictions: List[Dict]) -> Dict[str, int]:
        """Calculate risk category distribution"""
        distribution = {'Low': 0, 'Medium': 0, 'High': 0}
        
        for pred in predictions:
            risk = pred.get('risk_category', 'Unknown')
            if risk in distribution:
                distribution[risk] += 1
                
        return distribution
