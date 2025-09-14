"""
Enhanced Behavioral Features Engineering Module with ML Integration
Advanced feature extraction from UPI transactions and bank statements
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import json
from collections import Counter
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

from utils.logging_config import get_logger

logger = get_logger(__name__)

@dataclass
class BehavioralFeatures:
    """Enhanced behavioral features with ML-ready structure"""
    
    # Transaction Volume Features
    total_transactions: int = 0
    transaction_frequency: float = 0.0
    avg_transaction_amount: float = 0.0
    median_transaction_amount: float = 0.0
    total_volume: float = 0.0
    
    # Reliability Features
    success_rate: float = 0.0
    failed_transaction_rate: float = 0.0
    failure_pattern_risk: float = 0.0
    
    # Behavioral Patterns
    merchant_diversity: int = 0
    category_diversity: int = 0
    weekend_transaction_ratio: float = 0.0
    night_transaction_ratio: float = 0.0
    recurring_payment_ratio: float = 0.0
    
    # Spending Behavior
    spending_velocity: float = 0.0
    spending_consistency: float = 0.0
    discretionary_spending_ratio: float = 0.0
    essential_spending_ratio: float = 0.0
    
    # Digital Maturity
    digital_adoption_score: float = 0.0
    payment_method_diversity: float = 0.0
    
    # Risk Indicators
    velocity_risk_score: float = 0.0
    amount_concentration_risk: float = 0.0
    
    # ML-Enhanced Features
    behavioral_stability_score: float = 0.0
    predictability_index: float = 0.0
    anomaly_score: float = 0.0

class EnhancedUPIBehavioralEngine:
    """Enhanced UPI behavioral feature engineering with ML capabilities"""
    
    def __init__(self):
        # Category classifications
        self.essential_categories = {
            'GROCERY', 'UTILITIES', 'FUEL', 'HEALTHCARE', 'EDUCATION', 'INSURANCE'
        }
        
        self.discretionary_categories = {
            'RESTAURANTS', 'ENTERTAINMENT', 'TRAVEL', 'SHOPPING', 'GAMING'
        }
        
        # Time patterns
        self.business_hours = range(9, 18)
        self.night_hours = list(range(22, 24)) + list(range(0, 6))
        self.weekend_days = [5, 6]
        
        # ML components
        self.scaler = StandardScaler()
        self.feature_selector = None
        self.feature_names_ = []
        
    def extract_transaction_features(self, transactions: List[Dict[str, Any]]) -> Dict[str, float]:
        """Extract enhanced ML-ready features from UPI transactions"""
        if not transactions:
            return self._get_default_upi_features()
        
        try:
            # Convert to DataFrame
            df = pd.DataFrame(transactions)
            
            # Ensure timestamp is datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            df = df.dropna(subset=['timestamp'])
            
            if df.empty:
                return self._get_default_upi_features()
            
            # Extract all feature categories
            features = {}
            features.update(self._calculate_volume_features(df))
            features.update(self._calculate_reliability_features(df))
            features.update(self._calculate_behavioral_patterns(df))
            features.update(self._calculate_spending_behavior(df))
            features.update(self._calculate_digital_maturity(df))
            features.update(self._calculate_risk_indicators(df))
            features.update(self._calculate_temporal_features(df))
            
            # ML-Enhanced features
            features.update(self._calculate_ml_enhanced_features(df))
            
            # Feature engineering and selection
            features = self._apply_feature_engineering(features)
            
            # Store feature names for ML pipeline
            self.feature_names_ = list(features.keys())
            
            logger.info(f"Generated {len(features)} enhanced UPI features")
            
        except Exception as e:
            logger.error(f"Error extracting UPI features: {e}")
            return self._get_default_upi_features()
        
        return features
    
    def _calculate_ml_enhanced_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate ML-enhanced behavioral features"""
        features = {}
        
        try:
            # Behavioral stability score
            if len(df) > 7:
                # Calculate week-over-week consistency
                df['week'] = df['timestamp'].dt.isocalendar().week
                weekly_amounts = df.groupby('week')['amount'].sum()
                
                if len(weekly_amounts) > 1:
                    cv = weekly_amounts.std() / weekly_amounts.mean() if weekly_amounts.mean() > 0 else 1
                    features['behavioral_stability_score'] = 1 / (1 + cv)
                else:
                    features['behavioral_stability_score'] = 0.5
            
            # Predictability index based on transaction patterns
            features['predictability_index'] = self._calculate_predictability_index(df)
            
            # Anomaly score using statistical methods
            features['anomaly_score'] = self._calculate_anomaly_score(df)
            
            # Advanced spending pattern analysis
            features.update(self._analyze_spending_patterns_advanced(df))
            
            # Network effect features
            features.update(self._calculate_network_features(df))
            
        except Exception as e:
            logger.error(f"Error calculating ML enhanced features: {e}")
            features.update({
                'behavioral_stability_score': 0.0,
                'predictability_index': 0.0,
                'anomaly_score': 0.0
            })
        
        return features
    
    def _calculate_predictability_index(self, df: pd.DataFrame) -> float:
        """Calculate transaction predictability index"""
        try:
            if len(df) < 10:
                return 0.0
            
            # Analyze day-of-week patterns
            dow_pattern = df.groupby(df['timestamp'].dt.dayofweek)['amount'].mean()
            dow_consistency = 1 - (dow_pattern.std() / dow_pattern.mean()) if dow_pattern.mean() > 0 else 0
            
            # Analyze hour-of-day patterns
            hour_pattern = df.groupby(df['timestamp'].dt.hour)['amount'].mean()
            hour_consistency = 1 - (hour_pattern.std() / hour_pattern.mean()) if hour_pattern.mean() > 0 else 0
            
            # Combine predictability scores
            predictability = (dow_consistency * 0.6 + hour_consistency * 0.4)
            return max(0, min(1, predictability))
            
        except Exception:
            return 0.0
    
    def _calculate_anomaly_score(self, df: pd.DataFrame) -> float:
        """Calculate anomaly score using Z-score method"""
        try:
            if len(df) < 5:
                return 0.0
            
            amounts = df['amount'].values
            z_scores = np.abs((amounts - np.mean(amounts)) / np.std(amounts))
            
            # Calculate percentage of transactions that are outliers (z > 2)
            outlier_ratio = np.sum(z_scores > 2) / len(z_scores)
            
            return min(1.0, outlier_ratio)
            
        except Exception:
            return 0.0
    
    def _analyze_spending_patterns_advanced(self, df: pd.DataFrame) -> Dict[str, float]:
        """Advanced spending pattern analysis"""
        features = {}
        
        try:
            # Transaction clustering based on amounts
            if len(df) > 5:
                amounts = df['amount'].values.reshape(-1, 1)
                from sklearn.cluster import KMeans
                
                # Use 3 clusters for low/medium/high transactions
                kmeans = KMeans(n_clusters=min(3, len(df)), random_state=42, n_init=10)
                clusters = kmeans.fit_predict(amounts)
                
                # Calculate cluster distribution
                unique, counts = np.unique(clusters, return_counts=True)
                cluster_distribution = counts / len(clusters)
                
                features['spending_cluster_entropy'] = -np.sum(cluster_distribution * np.log(cluster_distribution + 1e-8))
                features['dominant_cluster_ratio'] = np.max(cluster_distribution)
            
            # Spending burst detection
            features['spending_burst_score'] = self._detect_spending_bursts(df)
            
            # Regular vs irregular transaction ratio
            features['regularity_score'] = self._calculate_transaction_regularity(df)
            
        except Exception as e:
            logger.error(f"Error in advanced spending analysis: {e}")
            features.update({
                'spending_cluster_entropy': 0.0,
                'dominant_cluster_ratio': 1.0,
                'spending_burst_score': 0.0,
                'regularity_score': 0.0
            })
        
        return features
    
    def _detect_spending_bursts(self, df: pd.DataFrame) -> float:
        """Detect spending bursts (sudden high spending periods)"""
        try:
            if len(df) < 7:
                return 0.0
            
            # Calculate daily spending
            daily_spending = df.groupby(df['timestamp'].dt.date)['amount'].sum()
            
            if len(daily_spending) < 3:
                return 0.0
            
            # Calculate rolling mean and std
            rolling_mean = daily_spending.rolling(window=3, min_periods=1).mean()
            rolling_std = daily_spending.rolling(window=3, min_periods=1).std()
            
            # Detect days with spending > mean + 2*std
            burst_threshold = rolling_mean + 2 * rolling_std
            burst_days = (daily_spending > burst_threshold).sum()
            
            return burst_days / len(daily_spending)
            
        except Exception:
            return 0.0
    
    def _calculate_transaction_regularity(self, df: pd.DataFrame) -> float:
        """Calculate transaction regularity score"""
        try:
            if len(df) < 5:
                return 0.0
            
            # Calculate time intervals between transactions
            df_sorted = df.sort_values('timestamp')
            intervals = df_sorted['timestamp'].diff().dt.total_seconds().dropna()
            
            if len(intervals) < 2:
                return 0.0
            
            # Calculate coefficient of variation for intervals
            interval_cv = intervals.std() / intervals.mean() if intervals.mean() > 0 else 1
            
            # Convert to regularity score (lower CV = higher regularity)
            regularity = 1 / (1 + interval_cv)
            
            return regularity
            
        except Exception:
            return 0.0
    
    def _calculate_network_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate network-based features"""
        features = {}
        
        try:
            # Merchant network diversity
            if 'merchant_id' in df.columns:
                merchants = df['merchant_id'].value_counts()
                
                # Calculate Herfindahl-Hirschman Index for merchant concentration
                merchant_shares = merchants / merchants.sum()
                hhi = (merchant_shares ** 2).sum()
                features['merchant_hhi'] = hhi
                features['merchant_network_diversity'] = 1 - hhi
                
                # Top merchant dependency
                features['top_merchant_dependency'] = merchants.iloc[0] / len(df) if len(merchants) > 0 else 0
            
            # Transaction type diversity
            if 'transaction_type' in df.columns:
                type_counts = df['transaction_type'].value_counts()
                type_entropy = -np.sum((type_counts / type_counts.sum()) * np.log(type_counts / type_counts.sum() + 1e-8))
                features['transaction_type_entropy'] = type_entropy
            
        except Exception as e:
            logger.error(f"Error calculating network features: {e}")
            features.update({
                'merchant_hhi': 0.0,
                'merchant_network_diversity': 0.0,
                'top_merchant_dependency': 0.0,
                'transaction_type_entropy': 0.0
            })
        
        return features
    
    def _apply_feature_engineering(self, features: Dict[str, float]) -> Dict[str, float]:
        """Apply advanced feature engineering transformations"""
        engineered_features = features.copy()
        
        try:
            # Log transformations for skewed features
            skewed_features = [
                'total_volume', 'avg_transaction_amount', 'max_transaction_amount'
            ]
            
            for feature in skewed_features:
                if feature in engineered_features and engineered_features[feature] > 0:
                    engineered_features[f'{feature}_log'] = np.log1p(engineered_features[feature])
            
            # Ratio features
            if engineered_features.get('total_transactions', 0) > 0:
                engineered_features['avg_amount_per_transaction'] = (
                    engineered_features.get('total_volume', 0) / engineered_features['total_transactions']
                )
            
            # Interaction features
            if engineered_features.get('success_rate', 0) > 0 and engineered_features.get('digital_adoption_score', 0) > 0:
                engineered_features['reliability_adoption_interaction'] = (
                    engineered_features['success_rate'] * engineered_features['digital_adoption_score']
                )
            
            # Normalized features
            if engineered_features.get('merchant_diversity', 0) > 0:
                engineered_features['merchant_diversity_normalized'] = min(
                    1.0, engineered_features['merchant_diversity'] / 20.0
                )
            
        except Exception as e:
            logger.error(f"Error in feature engineering: {e}")
        
        return engineered_features
    
    def get_feature_names(self) -> List[str]:
        """Get feature names for ML pipeline"""
        return self.feature_names_
    
    def create_feature_vector(self, features: Dict[str, float], 
                            expected_features: Optional[List[str]] = None) -> np.ndarray:
        """Create standardized feature vector for ML model"""
        if expected_features is None:
            expected_features = self.feature_names_
        
        # Create feature vector with consistent ordering
        feature_vector = []
        for feature_name in expected_features:
            feature_vector.append(features.get(feature_name, 0.0))
        
        return np.array(feature_vector).reshape(1, -1)
    
    # Keep all existing methods from original implementation
    def _calculate_volume_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate transaction volume features"""
        features = {}
        
        # Basic counts and amounts
        features['total_transactions'] = len(df)
        features['total_volume'] = df['amount'].sum()
        features['avg_transaction_amount'] = df['amount'].mean()
        features['median_transaction_amount'] = df['amount'].median()
        features['max_transaction_amount'] = df['amount'].max()
        features['min_transaction_amount'] = df['amount'].min()
        
        # Transaction frequency
        date_range = (df['timestamp'].max() - df['timestamp'].min()).days
        features['transaction_frequency'] = len(df) / max(1, date_range)
        
        # Amount distribution
        features['amount_std'] = df['amount'].std()
        features['amount_cv'] = features['amount_std'] / features['avg_transaction_amount'] if features['avg_transaction_amount'] > 0 else 0
        
        return features
    
    def _calculate_reliability_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate transaction reliability features"""
        features = {}
        
        # Success/failure analysis
        if 'status' in df.columns:
            status_counts = df['status'].value_counts()
            total_txns = len(df)
            
            features['success_rate'] = status_counts.get('SUCCESS', 0) / total_txns
            features['failed_transaction_rate'] = status_counts.get('FAILED', 0) / total_txns
            features['pending_transaction_rate'] = status_counts.get('PENDING', 0) / total_txns
        else:
            # Default values if status column not present
            features['success_rate'] = 1.0
            features['failed_transaction_rate'] = 0.0
            features['pending_transaction_rate'] = 0.0
        
        return features
    
    def _calculate_behavioral_patterns(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate behavioral pattern features"""
        features = {}
        
        # Merchant diversity
        if 'merchant_id' in df.columns:
            unique_merchants = df['merchant_id'].nunique()
            features['merchant_diversity'] = unique_merchants
            features['merchant_loyalty'] = 1 / unique_merchants if unique_merchants > 0 else 0
        else:
            features['merchant_diversity'] = 1
            features['merchant_loyalty'] = 1.0
        
        # Category diversity
        if 'merchant_category' in df.columns:
            unique_categories = df['merchant_category'].nunique()
            features['category_diversity'] = unique_categories
        else:
            features['category_diversity'] = 1
        
        return features
    
    def _calculate_spending_behavior(self, df: pd.DataFrame) -> Dict[str, float]:
        """Analyze spending behavior patterns"""
        features = {}
        
        # Spending velocity (rate of change in spending)
        if len(df) > 10:
            df_sorted = df.sort_values('timestamp')
            mid_point = len(df_sorted) // 2
            
            first_half = df_sorted.iloc[:mid_point]
            second_half = df_sorted.iloc[mid_point:]
            
            first_daily_avg = first_half['amount'].sum() / max(1, (first_half['timestamp'].max() - first_half['timestamp'].min()).days)
            second_daily_avg = second_half['amount'].sum() / max(1, (second_half['timestamp'].max() - second_half['timestamp'].min()).days)
            
            if first_daily_avg > 0:
                features['spending_velocity'] = (second_daily_avg - first_daily_avg) / first_daily_avg
            else:
                features['spending_velocity'] = 0.0
        else:
            features['spending_velocity'] = 0.0
        
        # Spending consistency
        daily_spending = df.groupby(df['timestamp'].dt.date)['amount'].sum()
        if len(daily_spending) > 1:
            features['spending_consistency'] = 1 / (1 + daily_spending.std() / daily_spending.mean()) if daily_spending.mean() > 0 else 0
        else:
            features['spending_consistency'] = 1.0
        
        return features
    
    def _calculate_digital_maturity(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate digital payment maturity indicators"""
        features = {}
        
        # Merchant diversity as digital adoption indicator
        merchant_diversity = df['merchant_id'].nunique() if 'merchant_id' in df.columns else 1
        features['digital_adoption_score'] = min(1.0, merchant_diversity / 10.0)
        
        # Payment timing sophistication (off-peak usage)
        df['hour'] = df['timestamp'].dt.hour
        off_peak_transactions = df[~df['hour'].isin(self.business_hours)]
        features['off_peak_usage_ratio'] = len(off_peak_transactions) / len(df)
        
        # Small amount transactions (balance checks, micro-transactions)
        small_amount_txns = (df['amount'] <= 10).sum()
        features['micro_transaction_ratio'] = small_amount_txns / len(df)
        
        return features
    
    def _calculate_risk_indicators(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate behavioral risk indicators"""
        features = {}
        
        # Unusual amount patterns
        amount_outliers = self._detect_amount_outliers(df['amount'])
        features['amount_outlier_ratio'] = amount_outliers / len(df)
        
        # Velocity risk
        features['velocity_risk_score'] = self._calculate_velocity_risk(df)
        
        # Time pattern anomalies
        features['night_transaction_ratio'] = self._calculate_night_ratio(df)
        features['weekend_transaction_ratio'] = self._calculate_weekend_ratio(df)
        
        return features
    
    def _calculate_temporal_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate time-based behavioral features"""
        features = {}
        
        # Hour distribution
        df['hour'] = df['timestamp'].dt.hour
        hour_distribution = df['hour'].value_counts().sort_index()
        
        # Peak hours activity
        if len(hour_distribution) > 0:
            peak_hours = hour_distribution.nlargest(4).index.tolist()
            peak_transactions = df[df['hour'].isin(peak_hours)]
            features['peak_hours_ratio'] = len(peak_transactions) / len(df)
        else:
            features['peak_hours_ratio'] = 0.0
        
        # Day of week patterns
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        weekday_transactions = df[~df['day_of_week'].isin(self.weekend_days)]
        features['weekday_transaction_ratio'] = len(weekday_transactions) / len(df)
        
        return features
    
    def _detect_amount_outliers(self, amounts: pd.Series) -> int:
        """Detect outlier amounts using IQR method"""
        Q1 = amounts.quantile(0.25)
        Q3 = amounts.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = ((amounts < lower_bound) | (amounts > upper_bound)).sum()
        return outliers
    
    def _calculate_velocity_risk(self, df: pd.DataFrame) -> float:
        """Calculate velocity risk score"""
        if len(df) < 14:
            return 0.0
        
        df_sorted = df.sort_values('timestamp')
        split_point = len(df_sorted) - 7
        
        if split_point <= 0:
            return 0.0
        
        historical = df_sorted.iloc[:split_point]
        recent = df_sorted.iloc[split_point:]
        
        hist_daily_avg = historical['amount'].sum() / max(1, (historical['timestamp'].max() - historical['timestamp'].min()).days)
        recent_daily_avg = recent['amount'].sum() / max(1, (recent['timestamp'].max() - recent['timestamp'].min()).days)
        
        if hist_daily_avg > 0:
            velocity_ratio = recent_daily_avg / hist_daily_avg
            return max(0, min(1, (velocity_ratio - 1) / 2)) if velocity_ratio > 1 else 0
        
        return 0.0
    
    def _calculate_night_ratio(self, df: pd.DataFrame) -> float:
        """Calculate ratio of night-time transactions"""
        df['hour'] = df['timestamp'].dt.hour
        night_txns = df[df['hour'].isin(self.night_hours)]
        return len(night_txns) / len(df)
    
    def _calculate_weekend_ratio(self, df: pd.DataFrame) -> float:
        """Calculate ratio of weekend transactions"""
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        weekend_txns = df[df['day_of_week'].isin(self.weekend_days)]
        return len(weekend_txns) / len(df)
    
    def _get_default_upi_features(self) -> Dict[str, float]:
        """Default features when no UPI data available"""
        default_features = {
            'total_transactions': 0,
            'transaction_frequency': 0.0,
            'avg_transaction_amount': 0.0,
            'total_volume': 0.0,
            'success_rate': 0.0,
            'failed_transaction_rate': 0.0,
            'merchant_diversity': 0,
            'category_diversity': 0,
            'weekend_transaction_ratio': 0.0,
            'night_transaction_ratio': 0.0,
            'spending_velocity': 0.0,
            'spending_consistency': 0.0,
            'digital_adoption_score': 0.0,
            'velocity_risk_score': 0.0,
            'behavioral_stability_score': 0.0,
            'predictability_index': 0.0,
            'anomaly_score': 0.0,
            'merchant_hhi': 0.0,
            'merchant_network_diversity': 0.0
        }
        
        self.feature_names_ = list(default_features.keys())
        return default_features

class EnhancedBankStatementAnalyzer:
    """Enhanced Bank statement behavioral analysis with ML integration"""
    
    def __init__(self):
        self.salary_keywords = ['salary', 'pay', 'payroll', 'wages', 'income']
        self.loan_keywords = ['emi', 'loan', 'credit', 'repay', 'installment']
        self.utility_keywords = ['electric', 'water', 'gas', 'phone', 'internet', 'utility']
        self.feature_names_ = []
    
    def extract_cash_flow_features(self, transactions: List[Dict[str, Any]]) -> Dict[str, float]:
        """Extract enhanced cash flow behavioral features"""
        if not transactions:
            return self._get_default_bank_features()
        
        try:
            df = pd.DataFrame(transactions)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
            
            # Extract all feature categories
            features = {}
            features.update(self._calculate_cash_flow_basics(df))
            features.update(self._analyze_income_patterns(df))
            features.update(self._analyze_expense_patterns(df))
            features.update(self._analyze_balance_behavior(df))
            features.update(self._calculate_financial_discipline(df))
            
            # ML-Enhanced features
            features.update(self._calculate_ml_enhanced_bank_features(df))
            
            # Store feature names
            self.feature_names_ = list(features.keys())
            
            logger.info(f"Generated {len(features)} enhanced bank features")
            
        except Exception as e:
            logger.error(f"Error extracting bank features: {e}")
            return self._get_default_bank_features()
        
        return features
    
    def _calculate_ml_enhanced_bank_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate ML-enhanced bank features"""
        features = {}
        
        try:
            # Cash flow predictability
            features['cash_flow_predictability'] = self._calculate_cash_flow_predictability(df)
            
            # Transaction pattern stability
            features['transaction_pattern_stability'] = self._calculate_pattern_stability(df)
            
            # Financial stress indicators
            features.update(self._calculate_financial_stress_indicators(df))
            
            # Seasonality analysis
            features['seasonal_variation_score'] = self._calculate_seasonal_variation(df)
            
            # Advanced balance behavior
            features.update(self._analyze_advanced_balance_behavior(df))
            
        except Exception as e:
            logger.error(f"Error calculating ML enhanced bank features: {e}")
            features.update({
                'cash_flow_predictability': 0.0,
                'transaction_pattern_stability': 0.0,
                'seasonal_variation_score': 0.0
            })
        
        return features
    
    def _calculate_cash_flow_predictability(self, df: pd.DataFrame) -> float:
        """Calculate cash flow predictability score"""
        try:
            if len(df) < 30:  # Need at least a month of data
                return 0.0
            
            # Calculate daily net cash flow
            daily_flow = df.groupby(df['date'].dt.date)['amount'].sum()
            
            if len(daily_flow) < 7:
                return 0.0
            
            # Calculate rolling standard deviation
            rolling_std = daily_flow.rolling(window=7, min_periods=3).std()
            avg_rolling_std = rolling_std.mean()
            avg_flow = abs(daily_flow.mean())
            
            # Predictability is inverse of relative volatility
            if avg_flow > 0:
                predictability = 1 / (1 + avg_rolling_std / avg_flow)
            else:
                predictability = 0.0
            
            return predictability
            
        except Exception:
            return 0.0
    
    def _calculate_pattern_stability(self, df: pd.DataFrame) -> float:
        """Calculate transaction pattern stability"""
        try:
            if len(df) < 14:
                return 0.0
            
            # Analyze weekly patterns
            df['week'] = df['date'].dt.isocalendar().week
            weekly_patterns = df.groupby('week').agg({
                'amount': ['count', 'sum', 'mean']
            }).flatten()
            
            if len(weekly_patterns) < 2:
                return 0.0
            
            # Calculate coefficient of variation for weekly metrics
            cv_count = weekly_patterns['count'].std() / weekly_patterns['count'].mean() if weekly_patterns['count'].mean() > 0 else 1
            cv_sum = weekly_patterns['sum'].std() / abs(weekly_patterns['sum'].mean()) if weekly_patterns['sum'].mean() != 0 else 1
            
            # Stability is inverse of average CV
            stability = 1 / (1 + (cv_count + cv_sum) / 2)
            
            return stability
            
        except Exception:
            return 0.0
    
    def _calculate_financial_stress_indicators(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate financial stress indicators"""
        features = {}
        
        try:
            # Low balance stress
            if 'balance' in df.columns:
                balances = df['balance']
                low_balance_threshold = balances.quantile(0.25) if len(balances) > 0 else 0
                
                low_balance_days = (balances <= low_balance_threshold).sum()
                features['low_balance_stress'] = low_balance_days / len(balances)
                
                # Balance decline trend
                if len(balances) > 7:
                    recent_avg = balances.tail(7).mean()
                    earlier_avg = balances.head(7).mean()
                    
                    if earlier_avg > 0:
                        features['balance_decline_trend'] = max(0, (earlier_avg - recent_avg) / earlier_avg)
                    else:
                        features['balance_decline_trend'] = 0.0
            
            # Emergency transaction frequency (large unusual debits)
            debits = df[df['amount'] < 0]['amount'].abs()
            if len(debits) > 0:
                debit_threshold = debits.quantile(0.9)
                emergency_txns = (debits >= debit_threshold).sum()
                features['emergency_transaction_frequency'] = emergency_txns / len(df)
            
        except Exception:
            features.update({
                'low_balance_stress': 0.0,
                'balance_decline_trend': 0.0,
                'emergency_transaction_frequency': 0.0
            })
        
        return features
    
    def _calculate_seasonal_variation(self, df: pd.DataFrame) -> float:
        """Calculate seasonal variation in cash flow"""
        try:
            if len(df) < 90:  # Need at least 3 months
                return 0.0
            
            # Calculate monthly net cash flow
            monthly_flow = df.groupby(df['date'].dt.to_period('M'))['amount'].sum()
            
            if len(monthly_flow) < 3:
                return 0.0
            
            # Calculate coefficient of variation
            cv = monthly_flow.std() / abs(monthly_flow.mean()) if monthly_flow.mean() != 0 else 0
            
            return min(1.0, cv)  # Cap at 1.0
            
        except Exception:
            return 0.0
    
    def _analyze_advanced_balance_behavior(self, df: pd.DataFrame) -> Dict[str, float]:
        """Advanced balance behavior analysis"""
        features = {}
        
        try:
            if 'balance' not in df.columns:
                return {'balance_management_score': 0.0}
            
            balances = df['balance']
            
            # Balance management score
            if len(balances) > 1:
                # Reward stable positive balances
                positive_balance_ratio = (balances > 0).sum() / len(balances)
                balance_stability = 1 / (1 + balances.std() / abs(balances.mean())) if balances.mean() != 0 else 0
                
                features['balance_management_score'] = (positive_balance_ratio * 0.6 + balance_stability * 0.4)
            else:
                features['balance_management_score'] = 0.0
            
            # Buffer maintenance
            if len(balances) > 0:
                avg_balance = balances.mean()
                min_balance = balances.min()
                
                if avg_balance > 0:
                    features['balance_buffer_ratio'] = min_balance / avg_balance
                else:
                    features['balance_buffer_ratio'] = 0.0
            
        except Exception:
            features.update({
                'balance_management_score': 0.0,
                'balance_buffer_ratio': 0.0
            })
        
        return features
    
    def get_feature_names(self) -> List[str]:
        """Get feature names for ML pipeline"""
        return self.feature_names_
    
    # Keep all existing methods from original implementation
    def _calculate_cash_flow_basics(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate basic cash flow metrics"""
        features = {}
        
        credits = df[df['amount'] > 0]['amount']
        debits = df[df['amount'] < 0]['amount'].abs()
        
        features['total_credits'] = credits.sum()
        features['total_debits'] = debits.sum()
        features['net_cash_flow'] = features['total_credits'] - features['total_debits']
        
        features['avg_credit_amount'] = credits.mean() if len(credits) > 0 else 0
        features['avg_debit_amount'] = debits.mean() if len(debits) > 0 else 0
        
        features['credit_frequency'] = len(credits)
        features['debit_frequency'] = len(debits)
        
        if features['total_debits'] > 0:
            features['cash_flow_ratio'] = features['total_credits'] / features['total_debits']
        else:
            features['cash_flow_ratio'] = float('inf') if features['total_credits'] > 0 else 1.0
        
        return features
    
    def _analyze_income_patterns(self, df: pd.DataFrame) -> Dict[str, float]:
        """Analyze income patterns and regularity"""
        features = {}
        
        credits = df[df['amount'] > 0]
        
        if len(credits) == 0:
            return {'salary_regularity': 0.0, 'income_stability': 0.0}
        
        # Identify salary-like transactions
        salary_txns = credits[
            credits['description'].str.contains('|'.join(self.salary_keywords), case=False, na=False)
        ]
        
        features['salary_transaction_count'] = len(salary_txns)
        features['salary_income_ratio'] = salary_txns['amount'].sum() / credits['amount'].sum() if credits['amount'].sum() > 0 else 0
        
        # Monthly income analysis
        monthly_income = credits.groupby(credits['date'].dt.to_period('M'))['amount'].sum()
        
        if len(monthly_income) > 1:
            features['avg_monthly_income'] = monthly_income.mean()
            features['income_volatility'] = monthly_income.std() / monthly_income.mean() if monthly_income.mean() > 0 else 0
            features['income_stability'] = 1 / (1 + features['income_volatility'])
        
        return features
    
    def _analyze_expense_patterns(self, df: pd.DataFrame) -> Dict[str, float]:
        """Analyze expense patterns and categories"""
        features = {}
        
        debits = df[df['amount'] < 0]
        
        if len(debits) == 0:
            return self._get_default_expense_features()
        
        # Monthly expense analysis
        monthly_expenses = debits.groupby(debits['date'].dt.to_period('M'))['amount'].sum().abs()
        
        if len(monthly_expenses) > 1:
            features['avg_monthly_expenses'] = monthly_expenses.mean()
            features['expense_volatility'] = monthly_expenses.std() / monthly_expenses.mean() if monthly_expenses.mean() > 0 else 0
            features['expense_discipline'] = 1 / (1 + features['expense_volatility'])
        
        # Categorize expenses
        loan_expenses = debits[
            debits['description'].str.contains('|'.join(self.loan_keywords), case=False, na=False)
        ]['amount'].abs().sum()
        
        utility_expenses = debits[
            debits['description'].str.contains('|'.join(self.utility_keywords), case=False, na=False)
        ]['amount'].abs().sum()
        
        total_expenses = debits['amount'].abs().sum()
        
        features['loan_expense_ratio'] = loan_expenses / total_expenses if total_expenses > 0 else 0
        features['utility_expense_ratio'] = utility_expenses / total_expenses if total_expenses > 0 else 0
        
        return features
    
    def _analyze_balance_behavior(self, df: pd.DataFrame) -> Dict[str, float]:
        """Analyze balance patterns and volatility"""
        features = {}
        
        if 'balance' not in df.columns:
            return {'balance_volatility': 0.0}
        
        balances = df['balance']
        
        features['avg_balance'] = balances.mean()
        features['min_balance'] = balances.min()
        features['max_balance'] = balances.max()
        features['balance_range'] = features['max_balance'] - features['min_balance']
        
        if features['avg_balance'] != 0:
            features['balance_volatility'] = balances.std() / abs(features['avg_balance'])
        else:
            features['balance_volatility'] = 0.0
        
        low_balance_threshold = features['avg_balance'] * 0.1
        low_balance_days = (balances < low_balance_threshold).sum()
        features['low_balance_frequency'] = low_balance_days / len(balances)
        
        overdrafts = (balances < 0).sum()
        features['overdraft_frequency'] = overdrafts / len(balances)
        
        return features
    
    def _calculate_financial_discipline(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate financial discipline indicators"""
        features = {}
        
        credits = df[df['amount'] > 0]['amount'].sum()
        debits = df[df['amount'] < 0]['amount'].abs().sum()
        
        if credits > 0:
            features['savings_rate'] = max(0, (credits - debits) / credits)
        else:
            features['savings_rate'] = 0.0
        
        daily_net_flow = df.groupby(df['date'].dt.date)['amount'].sum()
        features['cash_flow_consistency'] = 1 / (1 + daily_net_flow.std() / abs(daily_net_flow.mean())) if daily_net_flow.mean() != 0 else 0
        
        return features
    
    def _get_default_expense_features(self) -> Dict[str, float]:
        """Default expense features"""
        return {
            'avg_monthly_expenses': 0.0,
            'expense_volatility': 0.0,
            'expense_discipline': 0.0,
            'loan_expense_ratio': 0.0,
            'utility_expense_ratio': 0.0
        }
    
    def _get_default_bank_features(self) -> Dict[str, float]:
        """Default features when no bank data available"""
        default_features = {
            'total_credits': 0.0,
            'total_debits': 0.0,
            'net_cash_flow': 0.0,
            'cash_flow_ratio': 1.0,
            'avg_balance': 0.0,
            'balance_volatility': 0.0,
            'savings_rate': 0.0,
            'income_stability': 0.0,
            'expense_discipline': 0.0,
            'overdraft_frequency': 0.0,
            'cash_flow_predictability': 0.0,
            'transaction_pattern_stability': 0.0,
            'balance_management_score': 0.0
        }
        
        self.feature_names_ = list(default_features.keys())
        return default_features

# Global instances with enhanced functionality
upi_behavioral_engine = EnhancedUPIBehavioralEngine()
bank_statement_analyzer = EnhancedBankStatementAnalyzer()
