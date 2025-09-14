"""
Enhanced GST Feature Engineering Module with ML Integration
Advanced feature extraction from GST profile and returns data
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import json
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from utils.logging_config import get_logger

logger = get_logger(__name__)

@dataclass
class EnhancedGSTFeatures:
    """Enhanced GST-derived features for ML credit scoring"""
    
    # Business Profile Features
    business_age_years: float = 0.0
    business_nature_score: float = 0.0
    aggregate_turnover: float = 0.0
    state_code_risk: float = 0.0
    
    # Compliance Features
    overall_compliance_score: float = 0.0
    filing_frequency_score: float = 0.0
    payment_punctuality_score: float = 0.0
    return_accuracy_score: float = 0.0
    
    # Turnover Analysis Features
    avg_monthly_turnover: float = 0.0
    turnover_trend_3m: float = 0.0
    turnover_trend_6m: float = 0.0
    turnover_trend_12m: float = 0.0
    turnover_volatility: float = 0.0
    turnover_growth_rate: float = 0.0
    seasonal_variation: float = 0.0
    
    # Tax Behavior Features
    avg_tax_rate: float = 0.0
    tax_consistency: float = 0.0
    itc_utilization_ratio: float = 0.0
    tax_payment_regularity: float = 0.0
    
    # Risk Indicators
    late_filing_ratio: float = 0.0
    penalty_frequency: float = 0.0
    amendment_frequency: float = 0.0
    zero_return_ratio: float = 0.0
    
    # ML-Enhanced Features
    business_stability_score: float = 0.0
    growth_momentum: float = 0.0
    compliance_trend: float = 0.0
    operational_efficiency: float = 0.0

class EnhancedGSTFeatureEngine:
    """Enhanced GST feature engineering with ML capabilities"""
    
    def __init__(self):
        self.business_nature_scores = {
            'Manufacturing': 0.8,
            'Trading': 0.6,
            'Service Provider': 0.7,
            'Retailer': 0.5,
            'Importer': 0.9,
            'Exporter': 0.9,
            'Job Worker': 0.4,
            'Input Service Distributor': 0.3
        }
        
        self.state_risk_scores = {
            '01': 0.7, '02': 0.8, '03': 0.6, '04': 0.7, '05': 0.8,
            '06': 0.9, '07': 0.8, '08': 0.7, '09': 0.9, '10': 0.8,
            '19': 0.9, '20': 0.8, '27': 0.9, '29': 0.9, '32': 0.8,
            '21': 0.7, '22': 0.6, '23': 0.7, '24': 0.6, '25': 0.7
        }
        
        # ML components
        self.scaler = StandardScaler()
        self.feature_names_ = []
    
    def create_gst_features(self, gst_data: Dict[str, Any]) -> Dict[str, float]:
        """Main method to create enhanced GST features"""
        all_features = {}
        
        try:
            # Extract profile features
            if 'profile' in gst_data and gst_data['profile']:
                profile_features = self.extract_profile_features(gst_data['profile'])
                all_features.update(profile_features)
            
            # Extract returns features
            if 'returns' in gst_data and gst_data['returns']:
                returns_features = self.extract_returns_features(gst_data['returns'])
                all_features.update(returns_features)
            
            # Extract compliance features
            if 'compliance_metrics' in gst_data and gst_data['compliance_metrics']:
                compliance_features = self.extract_compliance_features(gst_data['compliance_metrics'])
                all_features.update(compliance_features)
            
            # ML-Enhanced features
            all_features.update(self._calculate_ml_enhanced_features(all_features, gst_data))
            
            # Calculate derived features
            derived_features = self._calculate_derived_features(all_features)
            all_features.update(derived_features)
            
            # Apply feature engineering
            all_features = self._apply_advanced_feature_engineering(all_features)
            
            # Store feature names
            self.feature_names_ = list(all_features.keys())
            
            logger.info(f"Generated {len(all_features)} enhanced GST features")
            
        except Exception as e:
            logger.error(f"Error creating GST features: {e}")
            return self._get_default_gst_features()
        
        return all_features
    
    def _calculate_ml_enhanced_features(self, base_features: Dict[str, float], 
                                      gst_data: Dict[str, Any]) -> Dict[str, float]:
        """Calculate ML-enhanced GST features"""
        features = {}
        
        try:
            # Business stability score
            features['business_stability_score'] = self._calculate_business_stability(base_features)
            
            # Growth momentum
            features['growth_momentum'] = self._calculate_growth_momentum(base_features)
            
            # Compliance trend analysis
            if 'returns' in gst_data:
                features['compliance_trend'] = self._analyze_compliance_trend(gst_data['returns'])
            
            # Operational efficiency
            features['operational_efficiency'] = self._calculate_operational_efficiency(base_features)
            
            # Seasonal stability
            features['seasonal_stability'] = self._calculate_seasonal_stability(gst_data.get('returns', []))
            
            # Risk concentration
            features['risk_concentration'] = self._calculate_risk_concentration(base_features)
            
            # Business lifecycle stage
            features['lifecycle_stage_score'] = self._determine_lifecycle_stage(base_features)
            
        except Exception as e:
            logger.error(f"Error calculating ML enhanced GST features: {e}")
            features.update({
                'business_stability_score': 0.0,
                'growth_momentum': 0.0,
                'compliance_trend': 0.0,
                'operational_efficiency': 0.0
            })
        
        return features
    
    def _calculate_business_stability(self, features: Dict[str, float]) -> float:
        """Calculate overall business stability score"""
        try:
            stability_components = [
                features.get('overall_compliance_score', 0) * 0.3,
                (1 - features.get('turnover_volatility', 1)) * 0.3,
                features.get('business_maturity_score', 0) * 0.2,
                (1 - features.get('late_filing_ratio', 1)) * 0.2
            ]
            
            return sum(stability_components)
        except Exception:
            return 0.0
    
    def _calculate_growth_momentum(self, features: Dict[str, float]) -> float:
        """Calculate business growth momentum"""
        try:
            # Combine multiple growth indicators
            growth_indicators = [
                max(0, features.get('turnover_trend_3m', 0)) * 0.4,
                max(0, features.get('turnover_trend_6m', 0)) * 0.3,
                max(0, features.get('turnover_growth_rate', 0)) * 0.3
            ]
            
            momentum = sum(growth_indicators)
            return min(1.0, momentum)  # Cap at 1.0
        except Exception:
            return 0.0
    
    def _analyze_compliance_trend(self, returns_data: List[Dict[str, Any]]) -> float:
        """Analyze compliance trend over time"""
        try:
            if not returns_data or len(returns_data) < 3:
                return 0.0
            
            df = pd.DataFrame(returns_data)
            
            # Create compliance score for each return
            compliance_scores = []
            for _, row in df.iterrows():
                score = 0.0
                
                # On-time filing
                if row.get('status') == 'Filed':
                    score += 0.4
                elif row.get('status') == 'Late Filed':
                    score += 0.2
                
                # No penalties
                if row.get('late_fee', 0) == 0:
                    score += 0.3
                
                # Non-zero returns (business activity)
                if row.get('total_turnover', 0) > 0:
                    score += 0.3
                
                compliance_scores.append(score)
            
            # Calculate trend
            if len(compliance_scores) >= 3:
                recent_avg = np.mean(compliance_scores[-3:])
                earlier_avg = np.mean(compliance_scores[:3])
                
                if earlier_avg > 0:
                    trend = (recent_avg - earlier_avg) / earlier_avg
                    return max(-1.0, min(1.0, trend))  # Normalize to [-1, 1]
            
            return 0.0
        except Exception:
            return 0.0
    
    def _calculate_operational_efficiency(self, features: Dict[str, float]) -> float:
        """Calculate operational efficiency score"""
        try:
            efficiency_components = [
                features.get('tax_consistency', 0) * 0.3,
                (1 - features.get('amendment_frequency', 1)) * 0.3,
                features.get('activity_consistency', 0) * 0.2,
                (1 - features.get('penalty_frequency', 1)) * 0.2
            ]
            
            return sum(efficiency_components)
        except Exception:
            return 0.0
    
    def _calculate_seasonal_stability(self, returns_data: List[Dict[str, Any]]) -> float:
        """Calculate seasonal stability of business"""
        try:
            if not returns_data or len(returns_data) < 12:
                return 0.0
            
            df = pd.DataFrame(returns_data)
            turnovers = df['total_turnover'].astype(float)
            
            # Group by month and calculate coefficient of variation
            df['month'] = pd.to_datetime(df['period'], format='%m%Y').dt.month
            monthly_avg = df.groupby('month')['total_turnover'].mean()
            
            if len(monthly_avg) >= 6:  # Need at least 6 months
                cv = monthly_avg.std() / monthly_avg.mean() if monthly_avg.mean() > 0 else 1
                stability = 1 / (1 + cv)  # Higher stability = lower CV
                return stability
            
            return 0.0
        except Exception:
            return 0.0
    
    def _calculate_risk_concentration(self, features: Dict[str, float]) -> float:
        """Calculate risk concentration score"""
        try:
            risk_factors = [
                features.get('late_filing_ratio', 0),
                features.get('penalty_frequency', 0),
                features.get('zero_return_ratio', 0),
                features.get('turnover_volatility', 0)
            ]
            
            # Higher concentration = higher risk
            concentration = np.mean(risk_factors)
            return concentration
        except Exception:
            return 0.0
    
    def _determine_lifecycle_stage(self, features: Dict[str, float]) -> float:
        """Determine business lifecycle stage"""
        try:
            business_age = features.get('business_age_years', 0)
            growth_rate = features.get('turnover_growth_rate', 0)
            turnover = features.get('aggregate_turnover', 0)
            
            # Startup stage (0-2 years)
            if business_age <= 2:
                if growth_rate > 0.2:  # High growth
                    return 0.7  # Promising startup
                else:
                    return 0.3  # Struggling startup
            
            # Growth stage (2-5 years)
            elif business_age <= 5:
                if growth_rate > 0.1:
                    return 0.8  # Growing business
                else:
                    return 0.5  # Stable business
            
            # Mature stage (5+ years)
            else:
                if turnover > 10000000:  # Large business
                    return 0.9  # Established large business
                else:
                    return 0.7  # Established SME
        except Exception:
            return 0.5
    
    def _apply_advanced_feature_engineering(self, features: Dict[str, float]) -> Dict[str, float]:
        """Apply advanced feature engineering transformations"""
        engineered_features = features.copy()
        
        try:
            # Log transformations for skewed features
            skewed_features = ['aggregate_turnover', 'avg_monthly_turnover']
            for feature in skewed_features:
                if feature in engineered_features and engineered_features[feature] > 0:
                    engineered_features[f'{feature}_log'] = np.log1p(engineered_features[feature])
            
            # Ratio features
            if engineered_features.get('business_age_years', 0) > 0:
                engineered_features['turnover_per_year'] = (
                    engineered_features.get('aggregate_turnover', 0) / 
                    engineered_features['business_age_years']
                )
            
            # Interaction features
            compliance_score = engineered_features.get('overall_compliance_score', 0)
            growth_rate = engineered_features.get('turnover_growth_rate', 0)
            
            if compliance_score > 0 and growth_rate > 0:
                engineered_features['compliance_growth_interaction'] = compliance_score * growth_rate
            
            # Composite scores
            engineered_features['overall_health_score'] = self._calculate_overall_health_score(engineered_features)
            
        except Exception as e:
            logger.error(f"Error in advanced feature engineering: {e}")
        
        return engineered_features
    
    def _calculate_overall_health_score(self, features: Dict[str, float]) -> float:
        """Calculate overall business health score"""
        try:
            health_components = [
                features.get('business_stability_score', 0) * 0.3,
                features.get('growth_momentum', 0) * 0.2,
                features.get('operational_efficiency', 0) * 0.2,
                features.get('overall_compliance_score', 0) * 0.2,
                (1 - features.get('risk_concentration', 1)) * 0.1
            ]
            
            return sum(health_components)
        except Exception:
            return 0.0
    
    def get_feature_names(self) -> List[str]:
        """Get feature names for ML pipeline"""
        return self.feature_names_
    
    # Keep all existing methods from original implementation with enhancements
    def extract_profile_features(self, profile_data: Dict[str, Any]) -> Dict[str, float]:
        """Extract enhanced features from GST profile data"""
        features = {}
        
        try:
            # Business age calculation with enhanced scoring
            if 'registration_date' in profile_data and profile_data['registration_date']:
                if isinstance(profile_data['registration_date'], str):
                    reg_date = datetime.fromisoformat(profile_data['registration_date'].replace('Z', '+00:00'))
                else:
                    reg_date = profile_data['registration_date']
                
                business_age = (datetime.now() - reg_date).days / 365.25
                features['business_age_years'] = business_age
                
                # Enhanced age-based scoring
                if business_age < 0.5:
                    features['business_maturity_score'] = 0.1
                elif business_age < 1:
                    features['business_maturity_score'] = 0.3
                elif business_age < 2:
                    features['business_maturity_score'] = 0.5
                elif business_age < 5:
                    features['business_maturity_score'] = 0.8
                else:
                    features['business_maturity_score'] = 1.0
            
            # Enhanced business nature scoring
            business_nature = profile_data.get('business_nature', '')
            features['business_nature_score'] = self.business_nature_scores.get(business_nature, 0.5)
            
            # Enhanced turnover analysis
            features['aggregate_turnover'] = float(profile_data.get('aggregate_turnover', 0))
            
            turnover = features['aggregate_turnover']
            if turnover > 0:
                features['turnover_category'] = self._enhanced_categorize_turnover(turnover)
                features['size_classification'] = self._enhanced_classify_business_size(turnover)
                features['turnover_risk_score'] = self._calculate_turnover_risk(turnover, business_nature)
            
            # Enhanced state-based analysis
            gstin = profile_data.get('gstin', '')
            if len(gstin) >= 2:
                state_code = gstin[:2]
                features['state_code_risk'] = self.state_risk_scores.get(state_code, 0.7)
                features['interstate_business_indicator'] = self._analyze_interstate_business(profile_data)
            
            # Enhanced status analysis
            status = profile_data.get('status', 'Active')
            features['status_risk'] = self._calculate_status_risk(status)
            
        except Exception as e:
            logger.error(f"Error extracting profile features: {e}")
        
        return features
    
    def _enhanced_categorize_turnover(self, turnover: float) -> float:
        """Enhanced turnover categorization with more granular scoring"""
        if turnover < 500000:  # Less than 5L
            return 0.2
        elif turnover < 2000000:  # Less than 20L
            return 0.3
        elif turnover < 5000000:  # Less than 50L  
            return 0.5
        elif turnover < 25000000:  # Less than 2.5Cr
            return 0.7
        elif turnover < 100000000:  # Less than 10Cr
            return 0.8
        else:
            return 0.9
    
    def _enhanced_classify_business_size(self, turnover: float) -> float:
        """Enhanced business size classification"""
        if turnover < 1000000:  # Less than 10L
            return 0.2
        elif turnover < 10000000:  # Less than 1Cr
            return 0.5
        elif turnover < 100000000:  # Less than 10Cr
            return 0.7
        elif turnover < 1000000000:  # Less than 100Cr
            return 0.9
        else:
            return 1.0
    
    def _calculate_turnover_risk(self, turnover: float, business_nature: str) -> float:
        """Calculate turnover-based risk score"""
        try:
            # Base risk from size
            if turnover < 1000000:
                size_risk = 0.8
            elif turnover < 10000000:
                size_risk = 0.5
            elif turnover < 100000000:
                size_risk = 0.3
            else:
                size_risk = 0.1
            
            # Nature-based adjustment
            nature_risk_adj = {
                'Manufacturing': -0.1,
                'Exporter': -0.2,
                'Importer': -0.1,
                'Retailer': 0.1,
                'Job Worker': 0.2
            }.get(business_nature, 0.0)
            
            return max(0.0, min(1.0, size_risk + nature_risk_adj))
        except Exception:
            return 0.5
    
    def _analyze_interstate_business(self, profile_data: Dict[str, Any]) -> float:
        """Analyze interstate business operations"""
        try:
            # Check for interstate business indicators
            business_places = profile_data.get('additional_places_of_business', [])
            
            if isinstance(business_places, list) and len(business_places) > 0:
                return 1.0  # Has interstate operations
            
            # Check business nature for export/import
            business_nature = profile_data.get('business_nature', '')
            if business_nature in ['Exporter', 'Importer']:
                return 1.0
            
            return 0.0
        except Exception:
            return 0.0
    
    def _calculate_status_risk(self, status: str) -> float:
        """Calculate risk based on GST status"""
        status_risks = {
            'Active': 0.0,
            'Suspended': 0.8,
            'Cancelled': 1.0,
            'Voluntary': 0.3,
            'Compulsory': 0.9
        }
        
        return status_risks.get(status, 0.5)
    
    # Enhanced returns features with ML components
    def extract_returns_features(self, returns_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """Extract enhanced features from GST returns data"""
        features = {}
        
        if not returns_data:
            return self._get_default_returns_features()
        
        try:
            df = pd.DataFrame(returns_data)
            
            # Ensure required columns exist with enhanced defaults
            required_cols = ['period', 'total_turnover', 'total_tax']
            for col in required_cols:
                if col not in df.columns:
                    df[col] = 0
            
            # Enhanced turnover analysis
            turnovers = df['total_turnover'].astype(float)
            features.update(self._calculate_enhanced_turnover_metrics(turnovers))
            
            # Enhanced tax analysis
            tax_amounts = df['total_tax'].astype(float)
            features.update(self._calculate_enhanced_tax_metrics(turnovers, tax_amounts))
            
            # Enhanced filing behavior
            features.update(self._analyze_enhanced_filing_behavior(df))
            
            # Enhanced business continuity
            features.update(self._analyze_enhanced_business_continuity(df))
            
            # Enhanced risk indicators
            features.update(self._calculate_enhanced_risk_indicators(df))
            
            # Time series analysis
            features.update(self._perform_time_series_analysis(df))
            
        except Exception as e:
            logger.error(f"Error extracting returns features: {e}")
            return self._get_default_returns_features()
        
        return features
    
    def _calculate_enhanced_turnover_metrics(self, turnovers: pd.Series) -> Dict[str, float]:
        """Calculate enhanced turnover metrics"""
        features = {}
        
        # Basic statistics with enhancements
        features['avg_monthly_turnover'] = turnovers.mean()
        features['median_monthly_turnover'] = turnovers.median()
        features['max_monthly_turnover'] = turnovers.max()
        features['min_monthly_turnover'] = turnovers.min()
        features['turnover_range'] = features['max_monthly_turnover'] - features['min_monthly_turnover']
        
        # Enhanced trends
        if len(turnovers) >= 3:
            features['turnover_trend_3m'] = self._calculate_enhanced_trend(turnovers.tail(3))
        if len(turnovers) >= 6:
            features['turnover_trend_6m'] = self._calculate_enhanced_trend(turnovers.tail(6))
        if len(turnovers) >= 12:
            features['turnover_trend_12m'] = self._calculate_enhanced_trend(turnovers.tail(12))
        
        # Enhanced volatility measures
        features['turnover_volatility'] = turnovers.std() / turnovers.mean() if turnovers.mean() > 0 else 0
        features['turnover_skewness'] = turnovers.skew() if len(turnovers) > 2 else 0
        features['turnover_kurtosis'] = turnovers.kurtosis() if len(turnovers) > 3 else 0
        
        # Growth metrics
        features['turnover_growth_rate'] = self._calculate_enhanced_growth_rate(turnovers)
        
        # Seasonal analysis
        features['seasonal_variation'] = self._calculate_enhanced_seasonality(turnovers)
        
        return features
    
    def _calculate_enhanced_trend(self, series: pd.Series) -> float:
        """Enhanced trend calculation with robustness"""
        if len(series) < 2:
            return 0.0
        
        try:
            x = np.arange(len(series))
            y = series.values
            
            # Handle zero or negative values more robustly
            y = np.maximum(y, 1e-6)
            
            # Use both linear and log-linear trends
            linear_slope = np.polyfit(x, y, 1)[0] if len(x) > 1 else 0
            
            # Log trend for percentage changes
            log_y = np.log(y)
            log_slope = np.polyfit(x, log_y, 1)[0] if len(x) > 1 else 0
            
            # Combine both trends
            trend_score = (linear_slope / max(y)) * 0.5 + log_slope * 0.5
            
            return trend_score
        except Exception:
            return 0.0
    
    def _calculate_enhanced_growth_rate(self, series: pd.Series) -> float:
        """Enhanced growth rate calculation"""
        if len(series) < 2:
            return 0.0
        
        try:
            # Calculate multiple growth metrics
            first_value = series.iloc[0] if series.iloc[0] > 0 else 1
            last_value = series.iloc[-1] if series.iloc[-1] > 0 else 1
            periods = len(series)
            
            # Compound growth rate
            cagr = (last_value / first_value) ** (1/periods) - 1
            
            # Average period-over-period growth
            pct_changes = series.pct_change().dropna()
            avg_growth = pct_changes.mean() if len(pct_changes) > 0 else 0
            
            # Combine metrics
            combined_growth = (cagr * 0.7 + avg_growth * 0.3)
            
            return combined_growth
        except Exception:
            return 0.0
    
    def _calculate_enhanced_seasonality(self, series: pd.Series) -> float:
        """Enhanced seasonality calculation"""
        if len(series) < 12:
            return 0.0
        
        try:
            # Create month index assuming monthly data
            months = np.arange(len(series)) % 12
            monthly_avg = pd.Series(series.values).groupby(months).mean()
            
            overall_avg = series.mean()
            
            if overall_avg > 0:
                seasonal_coeff = monthly_avg.std() / overall_avg
                return min(1.0, seasonal_coeff)  # Cap at 1.0
            
            return 0.0
        except Exception:
            return 0.0
    
    def _perform_time_series_analysis(self, df: pd.DataFrame) -> Dict[str, float]:
        """Perform time series analysis on returns data"""
        features = {}
        
        try:
            if len(df) < 6:  # Need minimum data for analysis
                return {}
            
            turnovers = df['total_turnover'].astype(float)
            
            # Autocorrelation (trend persistence)
            if len(turnovers) > 1:
                autocorr = turnovers.autocorr(lag=1) if hasattr(turnovers, 'autocorr') else 0
                features['turnover_autocorrelation'] = autocorr if not pd.isna(autocorr) else 0
            
            # Volatility clustering (GARCH-like measure)
            returns = turnovers.pct_change().dropna()
            if len(returns) > 2:
                volatility_clustering = returns.rolling(3).std().std() if len(returns) > 3 else 0
                features['volatility_clustering'] = volatility_clustering if not pd.isna(volatility_clustering) else 0
            
            # Trend strength
            if len(turnovers) >= 6:
                detrended = turnovers - turnovers.rolling(3, center=True).mean()
                trend_strength = 1 - (detrended.var() / turnovers.var()) if turnovers.var() > 0 else 0
                features['trend_strength'] = max(0, min(1, trend_strength))
            
        except Exception as e:
            logger.error(f"Error in time series analysis: {e}")
        
        return features
    
    def _get_default_gst_features(self) -> Dict[str, float]:
        """Get comprehensive default GST features"""
        default_features = {
            # Basic profile features
            'business_age_years': 0.0,
            'business_nature_score': 0.5,
            'aggregate_turnover': 0.0,
            'state_code_risk': 0.7,
            
            # Compliance features
            'overall_compliance_score': 0.0,
            'filing_frequency_score': 0.0,
            'payment_punctuality_score': 0.0,
            'return_accuracy_score': 0.0,
            
            # Turnover features
            'avg_monthly_turnover': 0.0,
            'turnover_trend_3m': 0.0,
            'turnover_trend_6m': 0.0,
            'turnover_trend_12m': 0.0,
            'turnover_volatility': 0.0,
            'turnover_growth_rate': 0.0,
            
            # ML-enhanced features
            'business_stability_score': 0.0,
            'growth_momentum': 0.0,
            'compliance_trend': 0.0,
            'operational_efficiency': 0.0,
            'overall_health_score': 0.0
        }
        
        self.feature_names_ = list(default_features.keys())
        return default_features
    
    # Keep existing methods with enhancements (abbreviated for space)
    def extract_compliance_features(self, compliance_data: Dict[str, Any]) -> Dict[str, float]:
        """Extract enhanced compliance-related features"""
        features = {}
        
        # Direct compliance scores
        features['filing_frequency_score'] = float(compliance_data.get('filing_frequency_score', 0))
        features['payment_punctuality_score'] = float(compliance_data.get('payment_punctuality_score', 0))
        features['return_accuracy_score'] = float(compliance_data.get('return_accuracy_score', 0))
        features['overall_compliance_score'] = float(compliance_data.get('overall_compliance_score', 0))
        
        # Enhanced derived features
        compliance_scores = [
            features['filing_frequency_score'],
            features['payment_punctuality_score'], 
            features['return_accuracy_score']
        ]
        
        if len(compliance_scores) > 1:
            features['compliance_consistency'] = 1 - np.std(compliance_scores)
            features['compliance_excellence'] = np.mean([s for s in compliance_scores if s > 0.8])
        
        return features
    
    def _calculate_derived_features(self, features: Dict[str, float]) -> Dict[str, float]:
        """Calculate enhanced derived and interaction features"""
        derived = {}
        
        # Enhanced business health composite score
        health_components = [
            features.get('overall_compliance_score', 0) * 0.35,
            features.get('operational_efficiency', 0) * 0.25,
            features.get('business_stability_score', 0) * 0.25,
            features.get('business_maturity_score', 0) * 0.15
        ]
        derived['business_health_score'] = sum(health_components)
        
        # Enhanced risk composite score  
        risk_components = [
            features.get('late_filing_ratio', 0) * 0.25,
            features.get('penalty_frequency', 0) * 0.25,
            features.get('zero_return_ratio', 0) * 0.2,
            features.get('turnover_volatility', 0) * 0.15,
            features.get('risk_concentration', 0) * 0.15
        ]
        derived['gst_risk_score'] = sum(risk_components)
        
        # Enhanced growth potential score
        growth_components = [
            max(0, features.get('growth_momentum', 0)) * 0.4,
            features.get('business_nature_score', 0) * 0.3,
            features.get('turnover_category', 0) * 0.2,
            features.get('lifecycle_stage_score', 0) * 0.1
        ]
        derived['growth_potential_score'] = sum(growth_components)
        
        return derived
    
    def _get_default_returns_features(self) -> Dict[str, float]:
        """Enhanced default returns features"""
        return {
            'avg_monthly_turnover': 0.0,
            'turnover_trend_3m': 0.0,
            'turnover_trend_6m': 0.0,
            'turnover_trend_12m': 0.0,
            'turnover_volatility': 0.0,
            'turnover_growth_rate': 0.0,
            'seasonal_variation': 0.0,
            'avg_tax_rate': 0.0,
            'tax_rate_consistency': 0.0,
            'late_filing_ratio': 0.0,
            'penalty_frequency': 0.0,
            'amendment_frequency': 0.0,
            'zero_return_ratio': 0.0,
            'trend_strength': 0.0,
            'volatility_clustering': 0.0
        }

# Create enhanced global instance
gst_feature_engine = EnhancedGSTFeatureEngine()
