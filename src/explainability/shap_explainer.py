"""
Enhanced SHAP (SHapley Additive exPlanations) Explainer Module
Provides comprehensive global and local explanations for credit scoring models with ML integration
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Union, Tuple
import json
import pickle
from datetime import datetime
import warnings
from pathlib import Path

# Import actual SHAP library for production
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    warnings.warn("SHAP library not available. Using mock explainer.")

from utils.logging_config import get_logger

logger = get_logger(__name__)

class EnhancedSHAPExplainer:
    """Enhanced SHAP-based model explainer for credit scoring with ML integration"""
    
    def __init__(self, model=None, model_type: str = "tree", background_data: Optional[np.ndarray] = None):
        """
        Initialize enhanced SHAP explainer
        
        Args:
            model: Trained ML model (XGBoost, LightGBM, RandomForest, etc.)
            model_type: Type of model ("tree", "linear", "kernel", "deep")
            background_data: Background dataset for SHAP explainer initialization
        """
        self.model = model
        self.model_type = model_type
        self.explainer = None
        self.feature_names = None
        self.expected_value = None
        self.background_data = background_data
        self.shap_values_cache = {}
        
        if model is not None:
            self._initialize_explainer()
    
    def _initialize_explainer(self):
        """Initialize the appropriate SHAP explainer based on model type"""
        try:
            if SHAP_AVAILABLE:
                if self.model_type in ["xgboost", "lightgbm", "catboost", "tree"]:
                    # Tree-based models
                    self.explainer = shap.TreeExplainer(
                        self.model,
                        data=self.background_data,
                        feature_perturbation='interventional'
                    )
                    logger.info(f"Initialized TreeExplainer for {self.model_type}")
                
                elif self.model_type == "linear":
                    # Linear models
                    self.explainer = shap.LinearExplainer(
                        self.model,
                        self.background_data
                    )
                    logger.info("Initialized LinearExplainer")
                
                elif self.model_type == "kernel":
                    # Model-agnostic kernel explainer
                    self.explainer = shap.KernelExplainer(
                        self.model.predict,
                        self.background_data
                    )
                    logger.info("Initialized KernelExplainer")
                
                else:
                    # Default to permutation explainer
                    self.explainer = shap.PermutationExplainer(
                        self.model.predict,
                        self.background_data
                    )
                    logger.info("Initialized PermutationExplainer")
                
                # Calculate expected value
                if hasattr(self.explainer, 'expected_value'):
                    self.expected_value = self.explainer.expected_value
                    if isinstance(self.expected_value, (list, np.ndarray)):
                        self.expected_value = self.expected_value[0]
                else:
                    self.expected_value = 0.5  # Default for binary classification
                    
            else:
                # Fallback to enhanced mock explainer
                self.explainer = EnhancedMockSHAPExplainer(self.model, self.model_type)
                self.expected_value = 0.5
                logger.info(f"Initialized enhanced mock SHAP explainer for {self.model_type}")
                
        except Exception as e:
            logger.error(f"Error initializing SHAP explainer: {e}")
            # Fallback to mock explainer
            self.explainer = EnhancedMockSHAPExplainer(self.model, self.model_type)
            self.expected_value = 0.5
            logger.info("Fallback to mock SHAP explainer due to initialization error")
    
    def explain_instance(self, instance: Union[pd.DataFrame, np.ndarray, Dict[str, float]], 
                        feature_names: Optional[List[str]] = None,
                        return_dict: bool = True) -> Dict[str, Any]:
        """
        Generate enhanced SHAP explanations for a single instance
        
        Args:
            instance: Single instance to explain
            feature_names: List of feature names
            return_dict: Whether to return structured dictionary
            
        Returns:
            Dictionary containing comprehensive SHAP values and explanations
        """
        try:
            if self.explainer is None:
                raise ValueError("SHAP explainer not initialized")
            
            # Convert instance to the right format
            instance_array, feature_names = self._prepare_instance(instance, feature_names)
            
            # Generate SHAP values
            if SHAP_AVAILABLE and not isinstance(self.explainer, EnhancedMockSHAPExplainer):
                shap_values = self.explainer.shap_values(instance_array)
                
                # Handle multi-class output
                if isinstance(shap_values, list):
                    shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
                
                # Ensure 1D array for single instance
                if len(shap_values.shape) > 1:
                    shap_values = shap_values[0]
            else:
                # Mock explainer
                shap_values = self.explainer.explain_instance(instance_array, feature_names)
            
            if not return_dict:
                return shap_values
            
            # Create comprehensive explanation dictionary
            explanation = self._create_explanation_dict(shap_values, feature_names, instance_array[0])
            
            logger.debug(f"Generated SHAP explanation for instance with {len(shap_values)} features")
            return explanation
            
        except Exception as e:
            logger.error(f"Error generating SHAP explanation: {e}")
            raise
    
    def explain_batch(self, instances: Union[pd.DataFrame, np.ndarray],
                     feature_names: Optional[List[str]] = None,
                     max_instances: int = 1000) -> List[Dict[str, Any]]:
        """
        Generate enhanced SHAP explanations for multiple instances
        
        Args:
            instances: Multiple instances to explain
            feature_names: List of feature names
            max_instances: Maximum number of instances to process
            
        Returns:
            List of explanation dictionaries
        """
        try:
            instances_array, feature_names = self._prepare_instances(instances, feature_names)
            
            # Limit batch size for performance
            if len(instances_array) > max_instances:
                logger.warning(f"Limiting batch size from {len(instances_array)} to {max_instances}")
                instances_array = instances_array[:max_instances]
            
            explanations = []
            
            if SHAP_AVAILABLE and not isinstance(self.explainer, EnhancedMockSHAPExplainer):
                # Use actual SHAP for batch processing
                batch_shap_values = self.explainer.shap_values(instances_array)
                
                # Handle multi-class output
                if isinstance(batch_shap_values, list):
                    batch_shap_values = batch_shap_values[1] if len(batch_shap_values) > 1 else batch_shap_values[0]
                
                # Generate explanations for each instance
                for i in range(len(instances_array)):
                    instance_shap = batch_shap_values[i] if len(batch_shap_values.shape) > 1 else batch_shap_values
                    explanation = self._create_explanation_dict(
                        instance_shap, feature_names, instances_array[i]
                    )
                    explanation["instance_index"] = i
                    explanations.append(explanation)
            else:
                # Process individually with mock explainer
                for i in range(len(instances_array)):
                    instance_explanation = self.explain_instance(instances_array[i:i+1], feature_names)
                    instance_explanation["instance_index"] = i
                    explanations.append(instance_explanation)
            
            logger.info(f"Generated SHAP explanations for {len(explanations)} instances")
            return explanations
            
        except Exception as e:
            logger.error(f"Error generating batch SHAP explanations: {e}")
            raise
    
    def get_global_feature_importance(self, X: Union[pd.DataFrame, np.ndarray],
                                    feature_names: Optional[List[str]] = None,
                                    max_samples: int = 1000) -> Dict[str, Any]:
        """
        Calculate enhanced global feature importance using SHAP values
        
        Args:
            X: Dataset to calculate global importance on
            feature_names: List of feature names
            max_samples: Maximum samples to use for calculation
            
        Returns:
            Dictionary with comprehensive global feature importance metrics
        """
        try:
            X_array, feature_names = self._prepare_instances(X, feature_names)
            
            # Sample data if too large
            if len(X_array) > max_samples:
                sample_indices = np.random.choice(len(X_array), max_samples, replace=False)
                X_sample = X_array[sample_indices]
            else:
                X_sample = X_array
            
            # Calculate SHAP values for all samples
            if SHAP_AVAILABLE and not isinstance(self.explainer, EnhancedMockSHAPExplainer):
                all_shap_values = self.explainer.shap_values(X_sample)
                
                # Handle multi-class output
                if isinstance(all_shap_values, list):
                    all_shap_values = all_shap_values[1] if len(all_shap_values) > 1 else all_shap_values[0]
            else:
                # Mock explainer batch processing
                all_shap_values = []
                for i in range(len(X_sample)):
                    shap_values = self.explainer.explain_instance(X_sample[i:i+1], feature_names)
                    all_shap_values.append(shap_values)
                all_shap_values = np.array(all_shap_values)
            
            # Calculate comprehensive importance metrics
            importance_dict = self._calculate_global_importance_metrics(
                all_shap_values, feature_names, X_sample
            )
            
            logger.info(f"Calculated global feature importance for {len(X_sample)} samples")
            return importance_dict
            
        except Exception as e:
            logger.error(f"Error calculating global feature importance: {e}")
            raise
    
    def _prepare_instance(self, instance: Union[pd.DataFrame, np.ndarray, Dict[str, float]], 
                         feature_names: Optional[List[str]] = None) -> Tuple[np.ndarray, List[str]]:
        """Prepare single instance for SHAP analysis"""
        if isinstance(instance, dict):
            if feature_names is None:
                feature_names = list(instance.keys())
            feature_values = [instance.get(name, 0.0) for name in feature_names]
            instance_array = np.array(feature_values).reshape(1, -1)
        elif isinstance(instance, pd.DataFrame):
            feature_names = list(instance.columns)
            instance_array = instance.values
        else:
            instance_array = np.array(instance).reshape(1, -1)
            if feature_names is None:
                feature_names = [f"feature_{i}" for i in range(instance_array.shape[1])]
        
        self.feature_names = feature_names
        return instance_array, feature_names
    
    def _prepare_instances(self, instances: Union[pd.DataFrame, np.ndarray],
                          feature_names: Optional[List[str]] = None) -> Tuple[np.ndarray, List[str]]:
        """Prepare multiple instances for SHAP analysis"""
        if isinstance(instances, pd.DataFrame):
            feature_names = list(instances.columns)
            instances_array = instances.values
        else:
            instances_array = np.array(instances)
            if feature_names is None:
                feature_names = [f"feature_{i}" for i in range(instances_array.shape[1])]
        
        self.feature_names = feature_names
        return instances_array, feature_names
    
    def _create_explanation_dict(self, shap_values: np.ndarray, 
                               feature_names: List[str], 
                               feature_values: np.ndarray) -> Dict[str, Any]:
        """Create comprehensive explanation dictionary"""
        
        # Basic SHAP explanation
        explanation = {
            "shap_values": dict(zip(feature_names, shap_values.astype(float))),
            "expected_value": float(self.expected_value),
            "prediction_value": float(self.expected_value + np.sum(shap_values)),
            "feature_contributions": self._get_feature_contributions(shap_values, feature_names),
            "top_positive_features": self._get_top_features(shap_values, feature_names, positive=True),
            "top_negative_features": self._get_top_features(shap_values, feature_names, positive=False),
            "explanation_text": self._generate_explanation_text(shap_values, feature_names)
        }
        
        # Enhanced explanations
        explanation.update({
            "feature_impacts": self._calculate_feature_impacts(shap_values, feature_names, feature_values),
            "contribution_analysis": self._analyze_contributions(shap_values, feature_names),
            "interaction_effects": self._estimate_interaction_effects(shap_values, feature_names),
            "explanation_quality": self._assess_explanation_quality(shap_values),
            "waterfall_data": self._create_waterfall_data(shap_values, feature_names),
            "force_plot_data": self._create_force_plot_data(shap_values, feature_names, feature_values)
        })
        
        return explanation
    
    def _calculate_global_importance_metrics(self, all_shap_values: np.ndarray, 
                                           feature_names: List[str],
                                           X_sample: np.ndarray) -> Dict[str, Any]:
        """Calculate comprehensive global importance metrics"""
        
        # Basic metrics
        mean_abs_shap = np.abs(all_shap_values).mean(axis=0)
        mean_shap = all_shap_values.mean(axis=0)
        std_shap = all_shap_values.std(axis=0)
        
        # Advanced metrics
        median_abs_shap = np.median(np.abs(all_shap_values), axis=0)
        percentile_95_shap = np.percentile(np.abs(all_shap_values), 95, axis=0)
        
        # Stability metrics (consistency across samples)
        stability_scores = 1 - (std_shap / (mean_abs_shap + 1e-8))
        
        # Feature interaction strength
        interaction_strength = self._calculate_interaction_strength(all_shap_values)
        
        importance_dict = {
            "mean_absolute_shap": dict(zip(feature_names, mean_abs_shap.astype(float))),
            "mean_shap": dict(zip(feature_names, mean_shap.astype(float))),
            "std_shap": dict(zip(feature_names, std_shap.astype(float))),
            "median_absolute_shap": dict(zip(feature_names, median_abs_shap.astype(float))),
            "percentile_95_shap": dict(zip(feature_names, percentile_95_shap.astype(float))),
            "stability_scores": dict(zip(feature_names, stability_scores.astype(float))),
            "interaction_strength": dict(zip(feature_names, interaction_strength.astype(float))),
            "feature_ranking": self._rank_features(mean_abs_shap, feature_names),
            "positive_contributors": self._get_positive_contributors(mean_shap, feature_names),
            "negative_contributors": self._get_negative_contributors(mean_shap, feature_names),
            "feature_clusters": self._cluster_features(all_shap_values, feature_names),
            "summary_stats": {
                "total_features": len(feature_names),
                "significant_features": int(np.sum(mean_abs_shap > 0.01)),
                "positive_features": int(np.sum(mean_shap > 0)),
                "negative_features": int(np.sum(mean_shap < 0)),
                "max_importance": float(np.max(mean_abs_shap)),
                "min_importance": float(np.min(mean_abs_shap))
            }
        }
        
        return importance_dict
    
    def _get_feature_contributions(self, shap_values: np.ndarray, 
                                  feature_names: List[str]) -> List[Dict[str, Any]]:
        """Get enhanced feature contributions sorted by absolute impact"""
        contributions = []
        
        for i, (feature_name, shap_value) in enumerate(zip(feature_names, shap_values)):
            contributions.append({
                "feature": feature_name,
                "shap_value": float(shap_value),
                "abs_shap_value": float(abs(shap_value)),
                "contribution_type": "positive" if shap_value > 0 else "negative",
                "contribution_strength": self._categorize_contribution_strength(abs(shap_value)),
                "feature_index": i
            })
        
        contributions.sort(key=lambda x: x["abs_shap_value"], reverse=True)
        return contributions
    
    def _calculate_feature_impacts(self, shap_values: np.ndarray, 
                                  feature_names: List[str],
                                  feature_values: np.ndarray) -> Dict[str, Any]:
        """Calculate detailed feature impact analysis"""
        impacts = {}
        
        for i, (name, shap_val, feat_val) in enumerate(zip(feature_names, shap_values, feature_values)):
            impacts[name] = {
                "shap_value": float(shap_val),
                "feature_value": float(feat_val),
                "normalized_impact": float(shap_val / (np.sum(np.abs(shap_values)) + 1e-8)),
                "impact_category": self._categorize_impact(shap_val),
                "value_category": self._categorize_feature_value(feat_val, name)
            }
        
        return impacts
    
    def _analyze_contributions(self, shap_values: np.ndarray, 
                              feature_names: List[str]) -> Dict[str, Any]:
        """Analyze contribution patterns"""
        positive_contrib = shap_values[shap_values > 0]
        negative_contrib = shap_values[shap_values < 0]
        
        return {
            "total_positive_contribution": float(np.sum(positive_contrib)),
            "total_negative_contribution": float(np.sum(negative_contrib)),
            "net_contribution": float(np.sum(shap_values)),
            "contribution_balance": float(np.sum(positive_contrib) / (abs(np.sum(negative_contrib)) + 1e-8)),
            "dominant_direction": "positive" if np.sum(positive_contrib) > abs(np.sum(negative_contrib)) else "negative",
            "contribution_concentration": float(np.sum(np.abs(shap_values[:3])) / np.sum(np.abs(shap_values)))
        }
    
    def _estimate_interaction_effects(self, shap_values: np.ndarray, 
                                     feature_names: List[str]) -> List[Dict[str, Any]]:
        """Estimate potential interaction effects (simplified)"""
        interactions = []
        
        # Find features with similar magnitude contributions
        abs_shap = np.abs(shap_values)
        sorted_indices = np.argsort(abs_shap)[::-1]
        
        for i in range(min(5, len(sorted_indices))):
            for j in range(i+1, min(5, len(sorted_indices))):
                idx1, idx2 = sorted_indices[i], sorted_indices[j]
                
                interaction_score = abs_shap[idx1] * abs_shap[idx2] / np.sum(abs_shap)
                
                if interaction_score > 0.01:  # Threshold for significant interactions
                    interactions.append({
                        "feature_1": feature_names[idx1],
                        "feature_2": feature_names[idx2],
                        "interaction_score": float(interaction_score),
                        "synergy_type": "reinforcing" if np.sign(shap_values[idx1]) == np.sign(shap_values[idx2]) else "competing"
                    })
        
        return sorted(interactions, key=lambda x: x["interaction_score"], reverse=True)
    
    def _assess_explanation_quality(self, shap_values: np.ndarray) -> Dict[str, float]:
        """Assess the quality of the explanation"""
        abs_shap = np.abs(shap_values)
        
        return {
            "explanation_coverage": float(np.sum(abs_shap > 0.001) / len(abs_shap)),
            "feature_concentration": float(np.sum(abs_shap[:5]) / np.sum(abs_shap)) if len(abs_shap) >= 5 else 1.0,
            "explanation_clarity": float(1 - np.std(abs_shap) / (np.mean(abs_shap) + 1e-8)),
            "signal_to_noise": float(np.max(abs_shap) / (np.mean(abs_shap) + 1e-8))
        }
    
    def _create_waterfall_data(self, shap_values: np.ndarray, 
                              feature_names: List[str]) -> List[Dict[str, Any]]:
        """Create data for waterfall plot visualization"""
        waterfall_data = []
        cumulative_value = float(self.expected_value)
        
        # Add base value
        waterfall_data.append({
            "feature": "Base Value",
            "contribution": 0.0,
            "cumulative": cumulative_value,
            "type": "base"
        })
        
        # Sort features by absolute contribution
        sorted_indices = np.argsort(np.abs(shap_values))[::-1]
        
        for idx in sorted_indices:
            if abs(shap_values[idx]) > 0.001:  # Only significant contributions
                cumulative_value += shap_values[idx]
                waterfall_data.append({
                    "feature": feature_names[idx],
                    "contribution": float(shap_values[idx]),
                    "cumulative": float(cumulative_value),
                    "type": "positive" if shap_values[idx] > 0 else "negative"
                })
        
        # Add final prediction
        waterfall_data.append({
            "feature": "Final Prediction",
            "contribution": 0.0,
            "cumulative": float(cumulative_value),
            "type": "final"
        })
        
        return waterfall_data
    
    def _create_force_plot_data(self, shap_values: np.ndarray, 
                               feature_names: List[str],
                               feature_values: np.ndarray) -> Dict[str, Any]:
        """Create data for force plot visualization"""
        return {
            "base_value": float(self.expected_value),
            "prediction": float(self.expected_value + np.sum(shap_values)),
            "features": [
                {
                    "name": name,
                    "value": float(val),
                    "shap_value": float(shap_val),
                    "effect": "increases" if shap_val > 0 else "decreases"
                }
                for name, val, shap_val in zip(feature_names, feature_values, shap_values)
                if abs(shap_val) > 0.001
            ]
        }
    
    def _calculate_interaction_strength(self, all_shap_values: np.ndarray) -> np.ndarray:
        """Calculate interaction strength for each feature"""
        # Simplified interaction strength based on correlation with other features
        interaction_strength = np.zeros(all_shap_values.shape[1])
        
        for i in range(all_shap_values.shape[1]):
            correlations = []
            for j in range(all_shap_values.shape[1]):
                if i != j:
                    corr = np.corrcoef(all_shap_values[:, i], all_shap_values[:, j])[0, 1]
                    if not np.isnan(corr):
                        correlations.append(abs(corr))
            
            interaction_strength[i] = np.mean(correlations) if correlations else 0.0
        
        return interaction_strength
    
    def _cluster_features(self, all_shap_values: np.ndarray, 
                         feature_names: List[str]) -> List[Dict[str, Any]]:
        """Cluster features based on SHAP value patterns"""
        try:
            from sklearn.cluster import KMeans
            
            # Use correlation matrix for clustering
            corr_matrix = np.corrcoef(all_shap_values.T)
            corr_matrix = np.nan_to_num(corr_matrix)
            
            # Perform clustering
            n_clusters = min(5, len(feature_names) // 3)  # Reasonable number of clusters
            if n_clusters > 1:
                kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                clusters = kmeans.fit_predict(corr_matrix)
                
                cluster_info = []
                for cluster_id in range(n_clusters):
                    cluster_features = [feature_names[i] for i, c in enumerate(clusters) if c == cluster_id]
                    cluster_info.append({
                        "cluster_id": int(cluster_id),
                        "features": cluster_features,
                        "size": len(cluster_features)
                    })
                
                return cluster_info
            
        except Exception as e:
            logger.warning(f"Feature clustering failed: {e}")
        
        return [{"cluster_id": 0, "features": feature_names, "size": len(feature_names)}]
    
    def _categorize_contribution_strength(self, abs_shap_value: float) -> str:
        """Categorize the strength of a contribution"""
        if abs_shap_value > 0.1:
            return "high"
        elif abs_shap_value > 0.05:
            return "medium"
        elif abs_shap_value > 0.01:
            return "low"
        else:
            return "minimal"
    
    def _categorize_impact(self, shap_value: float) -> str:
        """Categorize the impact type"""
        if shap_value > 0.1:
            return "strong_positive"
        elif shap_value > 0.05:
            return "moderate_positive"
        elif shap_value > 0:
            return "weak_positive"
        elif shap_value > -0.05:
            return "weak_negative"
        elif shap_value > -0.1:
            return "moderate_negative"
        else:
            return "strong_negative"
    
    def _categorize_feature_value(self, feature_value: float, feature_name: str) -> str:
        """Categorize feature value (simplified)"""
        if feature_value > 0.8:
            return "high"
        elif feature_value > 0.5:
            return "medium"
        elif feature_value > 0.2:
            return "low"
        else:
            return "very_low"
    
    # Keep existing helper methods with enhancements
    def _get_top_features(self, shap_values: np.ndarray, feature_names: List[str], 
                         positive: bool = True, top_k: int = 10) -> List[Dict[str, Any]]:
        """Get enhanced top positive or negative contributing features"""
        feature_impacts = []
        
        for feature_name, shap_value in zip(feature_names, shap_values):
            if (positive and shap_value > 0) or (not positive and shap_value < 0):
                feature_impacts.append({
                    "feature": feature_name,
                    "shap_value": float(shap_value),
                    "abs_shap_value": float(abs(shap_value)),
                    "contribution_strength": self._categorize_contribution_strength(abs(shap_value))
                })
        
        feature_impacts.sort(key=lambda x: x["abs_shap_value"], reverse=True)
        return feature_impacts[:top_k]
    
    def _generate_explanation_text(self, shap_values: np.ndarray, 
                                  feature_names: List[str]) -> str:
        """Generate enhanced human-readable explanation text"""
        top_positive = self._get_top_features(shap_values, feature_names, positive=True, top_k=3)
        top_negative = self._get_top_features(shap_values, feature_names, positive=False, top_k=3)
        
        explanation_parts = []
        
        if top_positive:
            pos_features = [
                f"{f['feature']} ({f['contribution_strength']} impact: +{f['shap_value']:.3f})" 
                for f in top_positive
            ]
            explanation_parts.append(f"Primary factors increasing credit score: {', '.join(pos_features)}")
        
        if top_negative:
            neg_features = [
                f"{f['feature']} ({f['contribution_strength']} impact: {f['shap_value']:.3f})" 
                for f in top_negative
            ]
            explanation_parts.append(f"Primary factors decreasing credit score: {', '.join(neg_features)}")
        
        # Add overall assessment
        net_effect = np.sum(shap_values)
        explanation_parts.append(
            f"Net model contribution: {net_effect:+.3f} from base prediction of {self.expected_value:.3f}"
        )
        
        return ". ".join(explanation_parts)
    
    def _rank_features(self, importance_values: np.ndarray, 
                      feature_names: List[str]) -> List[Dict[str, Any]]:
        """Enhanced feature ranking"""
        sorted_indices = np.argsort(importance_values)[::-1]
        
        feature_ranking = []
        for rank, idx in enumerate(sorted_indices, 1):
            feature_ranking.append({
                "rank": rank,
                "feature": feature_names[idx],
                "importance": float(importance_values[idx]),
                "importance_category": self._categorize_contribution_strength(importance_values[idx])
            })
        
        return feature_ranking
    
    def _get_positive_contributors(self, mean_shap: np.ndarray, 
                                  feature_names: List[str]) -> List[Dict[str, Any]]:
        """Enhanced positive contributors"""
        positive_features = []
        
        for feature_name, mean_value in zip(feature_names, mean_shap):
            if mean_value > 0:
                positive_features.append({
                    "feature": feature_name,
                    "mean_contribution": float(mean_value),
                    "contribution_strength": self._categorize_contribution_strength(abs(mean_value))
                })
        
        positive_features.sort(key=lambda x: x["mean_contribution"], reverse=True)
        return positive_features
    
    def _get_negative_contributors(self, mean_shap: np.ndarray, 
                                  feature_names: List[str]) -> List[Dict[str, Any]]:
        """Enhanced negative contributors"""
        negative_features = []
        
        for feature_name, mean_value in zip(feature_names, mean_shap):
            if mean_value < 0:
                negative_features.append({
                    "feature": feature_name,
                    "mean_contribution": float(mean_value),
                    "contribution_strength": self._categorize_contribution_strength(abs(mean_value))
                })
        
        negative_features.sort(key=lambda x: x["mean_contribution"])
        return negative_features
    
    def save_explainer(self, filepath: str):
        """Save explainer state"""
        explainer_state = {
            'model_type': self.model_type,
            'expected_value': self.expected_value,
            'feature_names': self.feature_names,
            'background_data': self.background_data.tolist() if self.background_data is not None else None,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(explainer_state, f)
        
        logger.info(f"SHAP explainer state saved to {filepath}")
    
    def load_explainer(self, filepath: str):
        """Load explainer state"""
        with open(filepath, 'rb') as f:
            explainer_state = pickle.load(f)
        
        self.model_type = explainer_state['model_type']
        self.expected_value = explainer_state['expected_value']
        self.feature_names = explainer_state['feature_names']
        
        if explainer_state['background_data']:
            self.background_data = np.array(explainer_state['background_data'])
        
        logger.info(f"SHAP explainer state loaded from {filepath}")

class EnhancedMockSHAPExplainer:
    """Enhanced mock SHAP explainer with realistic credit scoring behavior"""
    
    def __init__(self, model, model_type: str = "tree"):
        self.model = model
        self.model_type = model_type
        
        # Enhanced feature importance weights for credit scoring
        self.feature_weights = {
            # GST features (highest importance)
            'gst_overall_compliance_score': 0.18,
            'gst_business_age_years': 0.15,
            'gst_avg_monthly_turnover': 0.12,
            'gst_turnover_growth_rate': 0.08,
            'gst_business_health_score': 0.10,
            
            # UPI behavioral features
            'upi_success_rate': 0.09,
            'upi_digital_adoption_score': 0.07,
            'upi_spending_consistency': 0.06,
            'upi_merchant_diversity': 0.05,
            'upi_behavioral_stability_score': 0.04,
            
            # Bank statement features
            'bank_cash_flow_ratio': 0.08,
            'bank_savings_rate': 0.06,
            'bank_income_stability': 0.05,
            'bank_balance_management_score': 0.04,
            
            # Negative contributors (risk factors)
            'gst_late_filing_ratio': -0.08,
            'gst_penalty_frequency': -0.07,
            'upi_velocity_risk_score': -0.06,
            'bank_overdraft_frequency': -0.05,
            'bank_balance_volatility': -0.04,
            'gst_zero_return_ratio': -0.04
        }
    
    def explain_instance(self, instance_array: np.ndarray, feature_names: List[str]) -> np.ndarray:
        """Generate enhanced mock SHAP values"""
        shap_values = []
        
        for i, feature_name in enumerate(feature_names):
            # Get base importance
            base_importance = self.feature_weights.get(feature_name, np.random.uniform(-0.02, 0.02))
            
            # Get feature value
            if i < len(instance_array[0]):
                feature_value = instance_array[0][i]
                # Normalize feature value
                if feature_value > 1:
                    feature_value = min(1.0, feature_value / max(1, feature_value))
                feature_value = max(0.0, feature_value)
            else:
                feature_value = 0.5
            
            # Calculate SHAP value with non-linear effects
            if base_importance > 0:
                # Positive features: higher values contribute more
                shap_value = base_importance * (feature_value ** 0.8)
            else:
                # Negative features: higher values hurt more
                shap_value = base_importance * (feature_value ** 1.2)
            
            # Add some realistic noise
            noise = np.random.normal(0, abs(base_importance) * 0.1)
            shap_value += noise
            
            shap_values.append(shap_value)
        
        return np.array(shap_values)

# Enhanced utility functions
def create_enhanced_waterfall_explanation(shap_explanation: Dict[str, Any]) -> Dict[str, Any]:
    """Create enhanced waterfall plot data from SHAP explanation"""
    return shap_explanation.get("waterfall_data", [])

def format_shap_explanation_for_api(shap_explanation: Dict[str, Any]) -> Dict[str, Any]:
    """Format enhanced SHAP explanation for API response"""
    return {
        "explanation_type": "Enhanced_SHAP",
        "model_prediction": {
            "expected_value": shap_explanation.get("expected_value", 0.5),
            "prediction_value": shap_explanation.get("prediction_value", 0.5),
            "total_shap_contribution": shap_explanation.get("prediction_value", 0.5) - shap_explanation.get("expected_value", 0.5)
        },
        "feature_contributions": shap_explanation.get("feature_contributions", [])[:15],
        "top_positive_factors": shap_explanation.get("top_positive_features", [])[:5],
        "top_negative_factors": shap_explanation.get("top_negative_features", [])[:5],
        "explanation_summary": shap_explanation.get("explanation_text", ""),
        "waterfall_plot_data": shap_explanation.get("waterfall_data", []),
        "force_plot_data": shap_explanation.get("force_plot_data", {}),
        "feature_impacts": shap_explanation.get("feature_impacts", {}),
        "contribution_analysis": shap_explanation.get("contribution_analysis", {}),
        "interaction_effects": shap_explanation.get("interaction_effects", []),
        "explanation_quality": shap_explanation.get("explanation_quality", {})
    }

# Create enhanced global explainer instance
global_shap_explainer = EnhancedSHAPExplainer()
