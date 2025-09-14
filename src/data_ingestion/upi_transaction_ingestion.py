"""
UPI Transaction Data Ingestion Module
Handles UPI transaction data ingestion and behavioral analysis
"""

import asyncio
import aiohttp
import json
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np

from utils.logging_config import get_logger, log_execution_time
from utils.database import get_mongo_collection
from utils.security import encrypt_sensitive_data

logger = get_logger(__name__)

class UPIAPIClient:
    """UPI API client for transaction data fetching"""
    
    def __init__(self, base_url: str, api_key: str, timeout: int = 30):
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.timeout = timeout
        self.session = None
    
    async def __aenter__(self):
        """Async context manager entry"""
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.timeout),
            headers={
                'Authorization': f'Bearer {self.api_key}',
                'Content-Type': 'application/json',
                'User-Agent': 'CreditScoringSystem/1.0'
            }
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self.session:
            await self.session.close()
    
    @log_execution_time(logger)
    async def get_user_transactions(self, user_id: str, days: int = 180) -> Dict[str, Any]:
        """Fetch UPI transactions for a user"""
        try:
            url = f"{self.base_url}/transactions/{user_id}"
            params = {
                'days': days,
                'limit': 1000,
                'include_failed': True
            }
            
            async with self.session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    logger.info(f"Successfully fetched UPI transactions for {user_id}")
                    return data
                elif response.status == 404:
                    logger.warning(f"UPI data not found for user {user_id}")
                    return {"error": "user_not_found", "user_id": user_id}
                else:
                    error_text = await response.text()
                    logger.error(f"UPI API error {response.status}: {error_text}")
                    return {"error": f"api_error_{response.status}", "message": error_text}
                    
        except Exception as e:
            logger.error(f"Error fetching UPI transactions for {user_id}: {e}")
            return {"error": "fetch_error", "message": str(e)}

class UPIBehavioralAnalyzer:
    """Analyze UPI transaction behavioral patterns"""
    
    def __init__(self):
        # Merchant categories for spending analysis
        self.essential_categories = {
            'GROCERY', 'UTILITIES', 'FUEL', 'HEALTHCARE', 'EDUCATION'
        }
        
        self.discretionary_categories = {
            'RESTAURANTS', 'ENTERTAINMENT', 'TRAVEL', 'SHOPPING', 'GAMING'
        }
        
        # Time patterns
        self.business_hours = range(9, 18)
        self.night_hours = list(range(22, 24)) + list(range(0, 6))
        self.weekend_days = [5, 6]  # Saturday, Sunday
    
    def analyze_transaction_patterns(self, transactions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Comprehensive behavioral analysis of UPI transactions"""
        if not transactions:
            return self._get_default_metrics()
        
        try:
            # Convert to DataFrame for analysis
            df = pd.DataFrame(transactions)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.sort_values('timestamp')
            
            analysis_results = {}
            
            # Basic transaction metrics
            analysis_results.update(self._calculate_volume_metrics(df))
            
            # Reliability metrics
            analysis_results.update(self._calculate_reliability_metrics(df))
            
            # Spending behavior
            analysis_results.update(self._calculate_spending_behavior(df))
            
            # Temporal patterns
            analysis_results.update(self._calculate_temporal_patterns(df))
            
            # Digital maturity indicators
            analysis_results.update(self._calculate_digital_maturity(df))
            
            # Risk indicators
            analysis_results.update(self._calculate_risk_indicators(df))
            
            return analysis_results
            
        except Exception as e:
            logger.error(f"Error in UPI behavioral analysis: {e}")
            return self._get_default_metrics()
    
    def _calculate_volume_metrics(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate transaction volume and frequency metrics"""
        metrics = {}
        
        # Basic counts
        metrics['total_transactions'] = len(df)
        metrics['unique_merchants'] = df['merchant_id'].nunique() if 'merchant_id' in df.columns else 0
        
        # Amount metrics
        if 'amount' in df.columns:
            amounts = df['amount']
            metrics['total_volume'] = amounts.sum()
            metrics['avg_transaction_amount'] = amounts.mean()
            metrics['median_transaction_amount'] = amounts.median()
            metrics['max_transaction_amount'] = amounts.max()
            metrics['min_transaction_amount'] = amounts.min()
            metrics['amount_volatility'] = amounts.std() / amounts.mean() if amounts.mean() > 0 else 0
        
        # Frequency metrics
        if len(df) > 0:
            date_range = (df['timestamp'].max() - df['timestamp'].min()).days
            metrics['transaction_frequency'] = len(df) / max(1, date_range)  # transactions per day
            metrics['analysis_period_days'] = date_range
        
        return metrics
    
    def _calculate_reliability_metrics(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate transaction reliability metrics"""
        metrics = {}
        
        if 'status' in df.columns:
            status_counts = df['status'].value_counts()
            total_txns = len(df)
            
            metrics['success_rate'] = status_counts.get('SUCCESS', 0) / total_txns
            metrics['failure_rate'] = status_counts.get('FAILED', 0) / total_txns
            metrics['pending_rate'] = status_counts.get('PENDING', 0) / total_txns
        
        # Failure pattern analysis
        if 'failure_reason' in df.columns:
            failed_df = df[df['status'] == 'FAILED']
            if not failed_df.empty:
                failure_reasons = failed_df['failure_reason'].value_counts()
                most_common_failure = failure_reasons.iloc[0] if not failure_reasons.empty else 0
                metrics['failure_concentration'] = most_common_failure / len(failed_df)
        
        return metrics
    
    def _calculate_spending_behavior(self, df: pd.DataFrame) -> Dict[str, float]:
        """Analyze spending behavior patterns"""
        metrics = {}
        
        if 'merchant_category' not in df.columns or 'amount' not in df.columns:
            return metrics
        
        # Category-based spending
        category_spending = df.groupby('merchant_category')['amount'].sum()
        total_spending = category_spending.sum()
        
        if total_spending > 0:
            essential_spending = sum(category_spending.get(cat, 0) for cat in self.essential_categories)
            discretionary_spending = sum(category_spending.get(cat, 0) for cat in self.discretionary_categories)
            
            metrics['essential_spending_ratio'] = essential_spending / total_spending
            metrics['discretionary_spending_ratio'] = discretionary_spending / total_spending
            metrics['other_spending_ratio'] = 1 - metrics['essential_spending_ratio'] - metrics['discretionary_spending_ratio']
        
        # Spending consistency
        daily_spending = df.groupby(df['timestamp'].dt.date)['amount'].sum()
        if len(daily_spending) > 1:
            metrics['spending_consistency'] = 1 / (1 + daily_spending.std() / daily_spending.mean()) if daily_spending.mean() > 0 else 0
        
        # Merchant diversity
        if 'merchant_id' in df.columns:
            unique_merchants = df['merchant_id'].nunique()
            metrics['merchant_diversity_score'] = min(1.0, unique_merchants / 10.0)
        
        return metrics
    
    def _calculate_temporal_patterns(self, df: pd.DataFrame) -> Dict[str, float]:
        """Analyze temporal transaction patterns"""
        metrics = {}
        
        # Extract time features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_month'] = df['timestamp'].dt.day
        
        # Weekend vs weekday ratio
        weekend_transactions = df[df['day_of_week'].isin(self.weekend_days)]
        metrics['weekend_transaction_ratio'] = len(weekend_transactions) / len(df)
        
        # Night time transaction ratio
        night_transactions = df[df['hour'].isin(self.night_hours)]
        metrics['night_transaction_ratio'] = len(night_transactions) / len(df)
        
        # Business hours activity
        business_hours_transactions = df[df['hour'].isin(self.business_hours)]
        metrics['business_hours_ratio'] = len(business_hours_transactions) / len(df)
        
        # Monthly patterns (salary period vs end of month)
        salary_period_transactions = df[df['day_of_month'] <= 5]
        end_month_transactions = df[df['day_of_month'] >= 26]
        
        metrics['salary_period_activity'] = len(salary_period_transactions) / len(df)
        metrics['end_month_activity'] = len(end_month_transactions) / len(df)
        
        return metrics
    
    def _calculate_digital_maturity(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate digital payment maturity indicators"""
        metrics = {}
        
        # Transaction type diversity
        if 'transaction_type' in df.columns:
            unique_types = df['transaction_type'].nunique()
            metrics['payment_method_diversity'] = min(1.0, unique_types / 5.0)
            
            # P2P vs P2M ratio
            p2p_count = len(df[df['transaction_type'] == 'person_to_person'])
            p2m_count = len(df[df['transaction_type'] == 'person_to_merchant'])
            
            if p2m_count > 0:
                metrics['p2p_to_p2m_ratio'] = p2p_count / p2m_count
            
            # Recurring payment adoption
            if 'is_recurring' in df.columns:
                recurring_count = df['is_recurring'].sum()
                metrics['recurring_payment_ratio'] = recurring_count / len(df)
        
        # Small amount transactions (balance checks, micro-payments)
        if 'amount' in df.columns:
            small_amount_transactions = (df['amount'] <= 10).sum()
            metrics['micro_transaction_ratio'] = small_amount_transactions / len(df)
        
        # Off-peak usage sophistication
        off_peak_transactions = df[~df['hour'].isin(self.business_hours)]
        metrics['off_peak_usage_ratio'] = len(off_peak_transactions) / len(df)
        
        # Overall digital adoption score
        factors = [
            metrics.get('payment_method_diversity', 0),
            metrics.get('recurring_payment_ratio', 0),
            min(1.0, metrics.get('unique_merchants', 0) / 10),
            metrics.get('off_peak_usage_ratio', 0)
        ]
        metrics['digital_adoption_score'] = sum(factors) / len(factors)
        
        return metrics
    
    def _calculate_risk_indicators(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate behavioral risk indicators"""
        metrics = {}
        
        # Amount concentration risk
        if 'merchant_id' in df.columns and 'amount' in df.columns:
            merchant_spending = df.groupby('merchant_id')['amount'].sum()
            total_spending = merchant_spending.sum()
            
            if total_spending > 0:
                max_merchant_share = merchant_spending.max() / total_spending
                metrics['merchant_concentration_risk'] = max_merchant_share
                
                # Gini coefficient for spending concentration
                sorted_amounts = np.sort(merchant_spending.values)
                n = len(sorted_amounts)
                cumsum = np.cumsum(sorted_amounts)
                metrics['spending_gini_coefficient'] = (n + 1 - 2 * np.sum(cumsum) / cumsum[-1]) / n if cumsum[-1] > 0 else 0
        
        # Unusual amount patterns (outliers)
        if 'amount' in df.columns:
            amounts = df['amount']
            Q1 = amounts.quantile(0.25)
            Q3 = amounts.quantile(0.75)
            IQR = Q3 - Q1
            
            outliers = ((amounts < Q1 - 1.5 * IQR) | (amounts > Q3 + 1.5 * IQR)).sum()
            metrics['amount_outlier_ratio'] = outliers / len(df)
        
        # Velocity risk (sudden changes in spending)
        if len(df) >= 14:  # Need at least 2 weeks
            # Split into recent and historical
            mid_point = len(df) - 7
            historical = df.iloc[:mid_point]
            recent = df.iloc[mid_point:]
            
            if 'amount' in df.columns and len(historical) > 0 and len(recent) > 0:
                hist_daily_avg = historical['amount'].sum() / 7  # Approximate
                recent_daily_avg = recent['amount'].sum() / 7
                
                if hist_daily_avg > 0:
                    velocity_ratio = recent_daily_avg / hist_daily_avg
                    metrics['velocity_risk_score'] = max(0, min(1, (velocity_ratio - 1) / 2)) if velocity_ratio > 1 else 0
        
        return metrics
    
    def _get_default_metrics(self) -> Dict[str, float]:
        """Default metrics when no data available"""
        return {
            'total_transactions': 0,
            'transaction_frequency': 0.0,
            'success_rate': 0.0,
            'avg_transaction_amount': 0.0,
            'spending_consistency': 0.0,
            'digital_adoption_score': 0.0,
            'merchant_concentration_risk': 0.0,
            'weekend_transaction_ratio': 0.0,
            'night_transaction_ratio': 0.0
        }

class UPIDataIngestion:
    """Main UPI data ingestion orchestrator"""
    
    def __init__(self, api_client: UPIAPIClient, db_session):
        self.api_client = api_client
        self.db_session = db_session
        self.analyzer = UPIBehavioralAnalyzer()
    
    @log_execution_time(logger)
    async def ingest_upi_data(self, user_id: str, analysis_days: int = 180) -> Dict[str, Any]:
        """Complete UPI data ingestion pipeline"""
        logger.info(f"Starting UPI data ingestion for user {user_id}")
        
        try:
            # Fetch transaction data
            transaction_data = await self.api_client.get_user_transactions(user_id, analysis_days)
            if "error" in transaction_data:
                return transaction_data
            
            # Analyze behavioral patterns
            transactions = transaction_data.get("transactions", [])
            behavioral_metrics = self.analyzer.analyze_transaction_patterns(transactions)
            
            # Process the data
            processed_data = {
                "user_id": user_id,
                "transactions": transactions,
                "behavioral_metrics": behavioral_metrics,
                "analysis_period_days": analysis_days,
                "data_quality_score": self._calculate_data_quality_score(transactions),
                "ingestion_timestamp": datetime.utcnow().isoformat()
            }
            
            # Store in database
            await self._store_upi_data(user_id, processed_data)
            
            logger.info(f"UPI data ingestion completed successfully for user {user_id}")
            return processed_data
            
        except Exception as e:
            logger.error(f"Error in UPI data ingestion for user {user_id}: {e}")
            return {
                "error": "ingestion_failed",
                "message": str(e),
                "user_id": user_id
            }
    
    async def _store_upi_data(self, user_id: str, processed_data: Dict[str, Any]):
        """Store processed UPI data in database"""
        try:
            # Store in MongoDB
            mongo_collection = get_mongo_collection("upi_data")
            
            # Encrypt sensitive data
            processed_data_copy = processed_data.copy()
            processed_data_copy["user_id_encrypted"] = encrypt_sensitive_data(user_id)
            
            document = {
                "user_id_hash": hash(user_id),  # For indexing
                "data": processed_data_copy,
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow()
            }
            
            # Upsert document
            mongo_collection.replace_one(
                {"user_id_hash": hash(user_id)},
                document,
                upsert=True
            )
            
            logger.info(f"UPI data stored successfully for user {user_id}")
            
        except Exception as e:
            logger.error(f"Error storing UPI data for user {user_id}: {e}")
            raise
    
    def _calculate_data_quality_score(self, transactions: List[Dict[str, Any]]) -> float:
        """Calculate data quality score based on completeness and consistency"""
        if not transactions:
            return 0.0
        
        quality_factors = []
        
        # Volume adequacy (more transactions = better analysis)
        volume_score = min(1.0, len(transactions) / 100)  # 100+ transactions is ideal
        quality_factors.append(volume_score * 0.3)
        
        # Data completeness
        required_fields = ['transaction_id', 'amount', 'timestamp', 'status']
        complete_transactions = 0
        
        for txn in transactions:
            if all(field in txn and txn[field] is not None for field in required_fields):
                complete_transactions += 1
        
        completeness_score = complete_transactions / len(transactions)
        quality_factors.append(completeness_score * 0.4)
        
        # Success rate (higher success rate indicates better data quality)
        successful_transactions = sum(1 for txn in transactions if txn.get('status') == 'SUCCESS')
        success_rate = successful_transactions / len(transactions)
        quality_factors.append(success_rate * 0.3)
        
        return sum(quality_factors)

# Mock implementation for development
class MockUPIAPIClient:
    """Mock UPI API client for testing"""
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass
    
    async def get_user_transactions(self, user_id: str, days: int = 180) -> Dict[str, Any]:
        """Mock UPI transactions response"""
        import random
        from datetime import datetime, timedelta
        
        transactions = []
        merchants = [
            {'id': 'GROCERY001', 'name': 'SuperMart', 'category': 'GROCERY'},
            {'id': 'FUEL001', 'name': 'HP Petrol Pump', 'category': 'FUEL'},
            {'id': 'UTIL001', 'name': 'Electricity Board', 'category': 'UTILITIES'},
            {'id': 'REST001', 'name': 'Zomato', 'category': 'RESTAURANTS'},
            {'id': 'ECOM001', 'name': 'Amazon', 'category': 'SHOPPING'},
        ]
        
        start_date = datetime.now() - timedelta(days=days)
        
        for i in range(random.randint(50, 200)):  # Random number of transactions
            # Random timestamp within the period
            random_days = random.uniform(0, days)
            timestamp = start_date + timedelta(days=random_days)
            
            # Random merchant or P2P
            if random.random() < 0.7:  # 70% merchant transactions
                merchant = random.choice(merchants)
                merchant_id = merchant['id']
                merchant_category = merchant['category']
                txn_type = 'person_to_merchant'
            else:  # P2P transactions
                merchant_id = None
                merchant_category = None
                txn_type = 'person_to_person'
            
            # Amount based on category
            if merchant_category == 'GROCERY':
                amount = random.lognormal(6, 0.5)  # ~400 average
            elif merchant_category == 'FUEL':
                amount = random.lognormal(7, 0.3)  # ~1100 average
            else:
                amount = random.lognormal(5.5, 0.8)  # ~250 average
            
            transaction = {
                'transaction_id': f"TXN{random.randint(100000, 999999)}",
                'user_id': user_id,
                'amount': round(amount, 2),
                'timestamp': timestamp.isoformat(),
                'transaction_type': txn_type,
                'merchant_id': merchant_id,
                'merchant_category': merchant_category,
                'status': 'SUCCESS' if random.random() > 0.05 else 'FAILED',
                'failure_reason': 'Insufficient balance' if random.random() < 0.5 else 'Network error',
                'is_recurring': random.random() < 0.15,
                'location': random.choice(['Mumbai', 'Delhi', 'Bangalore', 'Chennai'])
            }
            
            transactions.append(transaction)
        
        return {"transactions": transactions}
