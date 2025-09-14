"""
Enhanced Data Preparation and Feature Engineering Module with Streaming and Self-Learning Support
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from typing import Tuple, Dict, List, Optional, Any
import logging
from pathlib import Path
import warnings
from datetime import datetime
import joblib

# Additional imports for streaming and feature enrichment
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline


warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Enhanced data preprocessing with validation, streaming support, and feature enrichment"""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.label_encoders = {}
        self.data_stats = {}
        self.scaler = StandardScaler()
        self.polynomial_transformer = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)

    def load_raw_data(self, path: str, file_type: str = 'csv') -> pd.DataFrame:
        """Load raw training data from various formats with error handling."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")
        try:
            if file_type.lower() == 'csv':
                data = pd.read_csv(path)
            elif file_type.lower() == 'parquet':
                data = pd.read_parquet(path)
            elif file_type.lower() == 'excel':
                data = pd.read_excel(path)
            else:
                raise ValueError(f"Unsupported file type: {file_type}")

            logger.info(f"Loaded data: {data.shape[0]} rows, {data.shape[1]} columns")
            return data
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise

    def validate_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Comprehensive data quality report with flagging for streaming ingestion."""
        quality_report = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'missing_values': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().mean() * 100).to_dict(),
            'duplicate_rows': df.duplicated().sum(),
            'data_types': df.dtypes.astype(str).to_dict(),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 ** 2,
            'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': df.select_dtypes(include=['object']).columns.tolist(),
            'datetime_columns': df.select_dtypes(include=['datetime64']).columns.tolist(),
        }

        issues = []
        if quality_report['duplicate_rows'] > 0:
            issues.append(f"Duplicate rows: {quality_report['duplicate_rows']}")
        high_missing = [col for col, pct in quality_report['missing_percentage'].items() if pct > 50]
        if high_missing:
            issues.append(f"High missing (>50%) in columns: {high_missing}")
        quality_report['issues'] = issues
        self.data_stats = quality_report
        return quality_report

    def clean_data(self, df: pd.DataFrame, target_col: Optional[str] = None) -> pd.DataFrame:
        """Advanced cleaning: missing value imputation, outlier capping, streaming safe."""
        df = df.copy()
        logger.info(f"Starting cleaning: {df.shape[0]} rows, {df.shape[1]} columns")

        # Remove duplicates
        initial_rows = df.shape[0]
        df.drop_duplicates(inplace=True)
        logger.info(f"Removed duplicates: {initial_rows - df.shape[0]} rows")

        for col in df.columns:
            if col == target_col:
                continue
            missing_pct = df[col].isnull().mean() * 100
            if missing_pct > 80:
                logger.warning(f"Dropping column {col} with {missing_pct:.1f}% missing")
                df.drop(columns=[col], inplace=True)
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                outliers = ((df[col] < lower) | (df[col] > upper)).sum()
                if outliers > 0:
                    logger.info(f"Capping outliers in {col}: {outliers} values")
                    df[col] = df[col].clip(lower, upper)
            elif pd.api.types.is_string_dtype(df[col]):
                mode_val = df[col].mode().iloc[0] if not df[col].mode().empty else 'Unknown'
                df[col].fillna(mode_val, inplace=True)
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col].fillna(method='ffill', inplace=True)

        logger.info(f"Finished cleaning: {df.shape[0]} rows, {df.shape[1]} columns")
        return df

    def encode_categorical(self, df: pd.DataFrame, categorical_cols: List[str]) -> pd.DataFrame:
        """Encode categorical vars with freq encoding for high cardinality, label encoding else."""
        df = df.copy()
        for col in categorical_cols:
            if col not in df.columns:
                continue
            n_unique = df[col].nunique()
            if n_unique > 50:
                freq_map = df[col].value_counts(normalize=True).to_dict()
                df[col + "_freq_enc"] = df[col].map(freq_map).fillna(0)
                df.drop(columns=[col], inplace=True)
                logger.info(f"Applied freq encoding on high cardinality column: {col}")
            else:
                if col not in self.label_encoders:
                    le = LabelEncoder()
                    df[col] = le.fit_transform(df[col].astype(str))
                    self.label_encoders[col] = le
                    logger.info(f"Label encoded column: {col}")
                else:
                    le = self.label_encoders[col]
                    df[col] = le.transform(df[col].astype(str))
        return df

    def enrich_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create polynomial features, interactions, nonlinear transforms for model readiness"""
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) >= 2:
            logger.info(f"Generating polynomial interaction features for numeric columns (up to 10)")
            selected_cols = numeric_cols[:10]
            poly_feats = self.polynomial_transformer.fit_transform(df[selected_cols])
            poly_features_names = self.polynomial_transformer.get_feature_names_out(selected_cols)
            poly_df = pd.DataFrame(poly_feats, columns=poly_features_names, index=df.index)
            df = pd.concat([df, poly_df], axis=1)

        # Example: Add log transform for skewed financial variables
        for col in numeric_cols:
            if (df[col] > 0).all():
                df[f"log_{col}"] = np.log1p(df[col])

        # Interaction example for key pairs
        if "gst_turnover" in df.columns and "payment_history_length" in df.columns:
            df["gst_turnover_x_pay_hist_len"] = df["gst_turnover"] * df["payment_history_length"]

        logger.info(f"Completed feature enrichment: total columns now {df.shape[1]}")
        return df

    # The rest unchanged: splitting, encoding, etc., with possible streaming-ready hooks

    # Added: method for partial training data update (streaming batch ingestion)
    def update_with_stream_batch(self, new_df: pd.DataFrame, target_col: Optional[str] = None):
        """
        Integrate new batch of labeled data for incremental training.
        """
        try:
            new_clean = self.clean_data(new_df, target_col=target_col)
            # Encode categorical and enrich features as needed (assuming existing encoders)
            cat_cols = new_clean.select_dtypes(include=['object']).columns.tolist()
            new_enc = self.encode_categorical(new_clean, cat_cols)
            new_features = self.enrich_features(new_enc)
            logger.info(f"New stream batch processed: {new_features.shape}")
            return new_features
        except Exception as e:
            logger.error(f"Stream batch update failed: {e}")
            return None

    # Serialization support
    def save(self, path: str):
        # Save encoders and scalers
        joblib.dump({
            "label_encoders": self.label_encoders,
            "scaler": self.scaler,
            "polynomial": self.polynomial_transformer,
            "data_stats": self.data_stats,
            "random_state": self.random_state
        }, path)
        logger.info(f"Preprocessor saved to {path}")

    def load(self, path: str):
        data = joblib.load(path)
        self.label_encoders = data.get("label_encoders", {})
        self.scaler = data.get("scaler", StandardScaler())
        self.polynomial_transformer = data.get("polynomial", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False))
        self.data_stats = data.get("data_stats", {})
        self.random_state = data.get("random_state", 42)
        logger.info(f"Preprocessor loaded from {path}")

