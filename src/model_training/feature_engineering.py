"""
Enhanced Feature Engineering Module
Advanced feature creation, selection, and transformation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, PowerTransformer
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from typing import List, Dict, Any, Optional, Tuple
import logging
from datetime import datetime
import joblib

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Advanced feature engineering with selection and transformation"""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.feature_pipeline = None
        self.feature_importance = {}
        self.selected_features = []
        
    def create_credit_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create domain-specific credit scoring features"""
        df = df.copy()
        
        # GST-based features
        if 'gst_turnover' in df.columns and 'gst_compliance_score' in df.columns:
            df['gst_risk_adjusted_turnover'] = df['gst_turnover'] * df['gst_compliance_score']
            df['gst_turnover_log'] = np.log1p(df['gst_turnover'])
            
        # UPI behavioral features
        if 'upi_transaction_count' in df.columns and 'upi_success_rate' in df.columns:
            df['upi_reliability_score'] = df['upi_transaction_count'] * df['upi_success_rate']
            df['upi_transaction_frequency'] = df['upi_transaction_count'] / 30  # per day
            
        # Bank statement features
        if 'avg_balance' in df.columns and 'monthly_credits' in df.columns:
            df['balance_stability'] = df['avg_balance'] / (df['monthly_credits'] + 1)
            df['cash_flow_ratio'] = df['monthly_credits'] / (df.get('monthly_debits', 1) + 1)
            
        # Time-based features
        if 'business_age' in df.columns:
            df['business_maturity'] = np.where(df['business_age'] > 2, 'Mature', 'New')
            df['business_age_squared'] = df['business_age'] ** 2
            
        # Interaction features
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) >= 2:
            for i, col1 in enumerate(numeric_cols[:5]):  # Limit to avoid explosion
                for col2 in numeric_cols[i+1:6]:
                    if col1 != col2:
                        df[f'{col1}_x_{col2}'] = df[col1] * df[col2]
                        
        logger.info(f"Created credit-specific features. New shape: {df.shape}")
        return df
        
    def detect_and_handle_outliers(self, df: pd.DataFrame, method: str = 'iqr') -> pd.DataFrame:
        """Advanced outlier detection and handling"""
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        outlier_counts = {}
        
        for col in numeric_cols:
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = ((df[col] < lower_bound) | (df[col] > upper_bound))
                outlier_counts[col] = outliers.sum()
                
                # Cap outliers instead of removing
                df[col] = df[col].clip(lower_bound, upper_bound)
                
            elif method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outliers = z_scores > 3
                outlier_counts[col] = outliers.sum()
                
                # Cap at 3 standard deviations
                mean_val = df[col].mean()
                std_val = df[col].std()
                df[col] = df[col].clip(mean_val - 3*std_val, mean_val + 3*std_val)
                
        logger.info(f"Handled outliers using {method} method: {outlier_counts}")
        return df
        
    def build_advanced_pipeline(self, numeric_features: List[str], 
                              categorical_features: List[str],
                              scaling_method: str = 'standard') -> Pipeline:
        """Build advanced preprocessing pipeline with multiple options"""
        
        # Choose scaler
        if scaling_method == 'standard':
            numeric_transformer = StandardScaler()
        elif scaling_method == 'robust':
            numeric_transformer = RobustScaler()
        elif scaling_method == 'minmax':
            numeric_transformer = MinMaxScaler()
        elif scaling_method == 'power':
            numeric_transformer = PowerTransformer(method='yeo-johnson')
        else:
            raise ValueError(f"Unknown scaling method: {scaling_method}")
            
        # For categorical features, use target encoding or leave-one-out encoding
        from sklearn.preprocessing import TargetEncoder
        categorical_transformer = TargetEncoder(random_state=self.random_state)
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ],
            remainder='drop',
            sparse_threshold=0
        )
        
        pipeline = Pipeline([
            ('preprocessor', preprocessor)
        ])
        
        return pipeline
        
    def select_features(self, X: np.ndarray, y: np.ndarray, 
                       method: str = 'mutual_info', n_features: int = 50) -> Tuple[np.ndarray, List[int]]:
        """Advanced feature selection with multiple methods"""
        
        if method == 'univariate':
            selector = SelectKBest(score_func=f_classif, k=n_features)
            X_selected = selector.fit_transform(X, y)
            selected_indices = selector.get_support(indices=True)
            
        elif method == 'rfe':
            estimator = RandomForestClassifier(n_estimators=50, random_state=self.random_state)
            selector = RFE(estimator, n_features_to_select=n_features)
            X_selected = selector.fit_transform(X, y)
            selected_indices = selector.get_support(indices=True)
            
        elif method == 'tree_importance':
            rf = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
            rf.fit(X, y)
            
            # Get feature importance and select top features
            importance_scores = rf.feature_importances_
            sorted_indices = np.argsort(importance_scores)[::-1]
            selected_indices = sorted_indices[:n_features]
            X_selected = X[:, selected_indices]
            
            self.feature_importance = {i: importance_scores[i] for i in selected_indices}
            
        else:
            raise ValueError(f"Unknown feature selection method: {method}")
            
        self.selected_features = selected_indices.tolist()
        logger.info(f"Selected {len(selected_indices)} features using {method} method")
        
        return X_selected, selected_indices
        
    def create_polynomial_features(self, X: pd.DataFrame, degree: int = 2, 
                                 interaction_only: bool = True) -> pd.DataFrame:
        """Create polynomial and interaction features"""
        from sklearn.preprocessing import PolynomialFeatures
        
        poly = PolynomialFeatures(degree=degree, interaction_only=interaction_only, 
                                include_bias=False)
        
        # Limit to numeric columns to avoid explosion
        numeric_cols = X.select_dtypes(include=[np.number]).columns[:10]  # Limit to 10 columns
        X_numeric = X[numeric_cols]
        
        X_poly = poly.fit_transform(X_numeric)
        feature_names = poly.get_feature_names_out(numeric_cols)
        
        X_poly_df = pd.DataFrame(X_poly, columns=feature_names, index=X.index)
        
        # Combine with original categorical features
        categorical_cols = X.select_dtypes(exclude=[np.number]).columns
        if len(categorical_cols) > 0:
            X_result = pd.concat([X_poly_df, X[categorical_cols]], axis=1)
        else:
            X_result = X_poly_df
            
        logger.info(f"Created polynomial features: {X_result.shape}")
        return X_result
        
    def prepare_features(self, X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame,
                        y_train: pd.Series, numeric_features: List[str], 
                        categorical_features: List[str], **kwargs) -> Tuple:
        """Comprehensive feature preparation pipeline"""
        
        # Build pipeline
        pipeline = self.build_advanced_pipeline(
            numeric_features, categorical_features, 
            scaling_method=kwargs.get('scaling_method', 'standard')
        )
        
        # Fit on training data and transform all sets
        X_train_prepared = pipeline.fit_transform(X_train, y_train)
        X_val_prepared = pipeline.transform(X_val)
        X_test_prepared = pipeline.transform(X_test)
        
        # Feature selection if requested
        if kwargs.get('feature_selection', False):
            X_train_prepared, selected_indices = self.select_features(
                X_train_prepared, y_train,
                method=kwargs.get('selection_method', 'tree_importance'),
                n_features=kwargs.get('n_features', 50)
            )
            X_val_prepared = X_val_prepared[:, selected_indices]
            X_test_prepared = X_test_prepared[:, selected_indices]
            
        self.feature_pipeline = pipeline
        
        logger.info(f"Feature preparation completed:")
        logger.info(f"Train: {X_train_prepared.shape}, Val: {X_val_prepared.shape}, Test: {X_test_prepared.shape}")
        
        return pipeline, X_train_prepared, X_val_prepared, X_test_prepared
        
    def save_feature_pipeline(self, path: str):
        """Save feature engineering pipeline"""
        pipeline_state = {
            'pipeline': self.feature_pipeline,
            'selected_features': self.selected_features,
            'feature_importance': self.feature_importance,
            'timestamp': datetime.now().isoformat()
        }
        
        joblib.dump(pipeline_state, path)
        logger.info(f"Feature pipeline saved to {path}")
        
    def load_feature_pipeline(self, path: str):
        """Load feature engineering pipeline"""
        pipeline_state = joblib.load(path)
        self.feature_pipeline = pipeline_state['pipeline']
        self.selected_features = pipeline_state['selected_features']
        self.feature_importance = pipeline_state['feature_importance']
        logger.info(f"Feature pipeline loaded from {path}")
