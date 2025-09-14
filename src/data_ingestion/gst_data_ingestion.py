"""
GST Data Ingestion Module
Handles GST profile and returns data ingestion with validation
"""

import asyncio
import aiohttp
import json
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import re
import pandas as pd

from utils.logging_config import get_logger, log_execution_time
from utils.database import get_db_session, get_mongo_collection
from utils.security import encrypt_sensitive_data, decrypt_sensitive_data

logger = get_logger(__name__)

class GSTAPIClient:
    """GST API client for data fetching"""
    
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
    async def get_gst_profile(self, gstin: str) -> Dict[str, Any]:
        """Fetch GST profile by GSTIN"""
        try:
            url = f"{self.base_url}/profile/{gstin}"
            
            async with self.session.get(url) as response:
                if response.status == 200:
                    data = await response.json()
                    logger.info(f"Successfully fetched GST profile for {gstin}")
                    return data
                elif response.status == 404:
                    logger.warning(f"GST profile not found for {gstin}")
                    return {"error": "profile_not_found", "gstin": gstin}
                else:
                    error_text = await response.text()
                    logger.error(f"GST API error {response.status}: {error_text}")
                    return {"error": f"api_error_{response.status}", "message": error_text}
                    
        except asyncio.TimeoutError:
            logger.error(f"Timeout fetching GST profile for {gstin}")
            return {"error": "timeout", "gstin": gstin}
        except Exception as e:
            logger.error(f"Error fetching GST profile for {gstin}: {e}")
            return {"error": "fetch_error", "message": str(e)}
    
    @log_execution_time(logger)
    async def get_gst_returns(self, gstin: str, from_date: str, to_date: str) -> Dict[str, Any]:
        """Fetch GST returns for a date range"""
        try:
            url = f"{self.base_url}/returns/{gstin}"
            params = {
                'from_date': from_date,
                'to_date': to_date,
                'return_type': 'GSTR1,GSTR3B'
            }
            
            async with self.session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    logger.info(f"Successfully fetched GST returns for {gstin}")
                    return data
                else:
                    error_text = await response.text()
                    logger.error(f"GST returns API error {response.status}: {error_text}")
                    return {"error": f"api_error_{response.status}", "message": error_text}
                    
        except Exception as e:
            logger.error(f"Error fetching GST returns for {gstin}: {e}")
            return {"error": "fetch_error", "message": str(e)}

class GSTDataProcessor:
    """Process and validate GST data"""
    
    @staticmethod
    def validate_gstin(gstin: str) -> Dict[str, Any]:
        """Enhanced GSTIN format and structure validation with strict checks"""
        validation_result = {
            "is_valid": False,
            "errors": [],
            "warnings": [],
            "anomaly_score": 0.0,
            "quality_score": 0.0
        }
    
        if not gstin:
            validation_result["errors"].append("GSTIN is required")
            validation_result["anomaly_score"] = 1.0
            return validation_result
    
        gstin = gstin.upper().strip()
    
    # Length check - must be exactly 15 characters
        if len(gstin) != 15:
            validation_result["errors"].append(f"GSTIN must be exactly 15 characters, got {len(gstin)}")
            validation_result["anomaly_score"] = 0.95
            return validation_result
    
    # Pattern check for GSTIN structure:
    # 2 digits + 5 uppercase letters + 4 digits + 1 uppercase letter + 1 alphanumeric + 'Z' + 1 alphanumeric
        pattern = r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$"
        if not re.match(pattern, gstin):
            validation_result["errors"].append("Invalid GSTIN format")
            validation_result["anomaly_score"] = 0.93
        # Continue to more detailed checks below
    
    # Validate individual sections
        state_code = gstin[:2]
        pan_section = gstin[2:12]
        entity_code = gstin[12]
        registration_code = gstin[13]
        default_char = gstin[14]
    
    # State code - must be numeric and between 1 and 37 inclusive
        if not state_code.isdigit() or not (1 <= int(state_code) <= 37):
            validation_result["errors"].append(f"Invalid state code: {state_code}")
    
    # PAN section validation (format: AAAAA9999A)
        pan_pattern = r"^[A-Z]{5}[0-9]{4}[A-Z]$"
        if not re.match(pan_pattern, pan_section):
            validation_result["errors"].append(f"Invalid PAN section in GSTIN: {pan_section}")
    
    # Position 14 must be 'Z' (index 13 in 0-based)
        if registration_code != 'Z':
           validation_result["errors"].append(f"14th character must be 'Z', got '{registration_code}'")
    
    # Determine anomaly and quality scores based on errors
        num_errors = len(validation_result["errors"])
        if num_errors >= 3:
            validation_result["anomaly_score"] = 0.95
            validation_result["quality_score"] = 0.1
        elif num_errors == 2:
            validation_result["anomaly_score"] = 0.85
            validation_result["quality_score"] = 0.3
        elif num_errors == 1:
            validation_result["anomaly_score"] = 0.70
            validation_result["quality_score"] = 0.5
        else:
            validation_result["anomaly_score"] = validation_result.get("anomaly_score", 0.05)
            validation_result["quality_score"] = 1.0
    
        validation_result["is_valid"] = (num_errors == 0)
    
        return validation_result
    
    @staticmethod
    def calculate_compliance_score(returns_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """Calculate GST compliance metrics"""
        if not returns_data:
            return {
                "filing_frequency_score": 0.0,
                "payment_punctuality_score": 0.0,
                "return_accuracy_score": 0.0,
                "overall_compliance_score": 0.0
            }
        
        # Filing frequency (percentage of expected returns filed)
        expected_returns = len(returns_data)
        filed_returns = sum(1 for r in returns_data if r.get('status') == 'Filed')
        filing_frequency_score = filed_returns / expected_returns if expected_returns > 0 else 0
        
        # Payment punctuality (on-time filings)
        on_time_filings = sum(1 for r in returns_data if r.get('late_fee', 0) == 0)
        payment_punctuality_score = on_time_filings / expected_returns if expected_returns > 0 else 0
        
        # Return accuracy (fewer amendments/corrections)
        amended_returns = sum(1 for r in returns_data if r.get('amended', False))
        return_accuracy_score = max(0, 1 - (amended_returns / expected_returns)) if expected_returns > 0 else 1
        
        # Overall compliance score (weighted average)
        overall_compliance_score = (
            filing_frequency_score * 0.4 +
            payment_punctuality_score * 0.35 +
            return_accuracy_score * 0.25
        )
        
        return {
            "filing_frequency_score": filing_frequency_score,
            "payment_punctuality_score": payment_punctuality_score,
            "return_accuracy_score": return_accuracy_score,
            "overall_compliance_score": overall_compliance_score
        }
    
    @staticmethod
    def analyze_turnover_trends(returns_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze turnover trends from GST returns"""
        if not returns_data:
            return {"trend": "no_data", "growth_rate": 0.0, "volatility": 0.0}
        
        try:
            # Sort by period
            sorted_returns = sorted(returns_data, key=lambda x: x.get('period', ''))
            turnovers = [r.get('total_turnover', 0) for r in sorted_returns]
            
            if len(turnovers) < 2:
                return {"trend": "insufficient_data", "growth_rate": 0.0, "volatility": 0.0}
            
            # Calculate growth rate
            first_turnover = turnovers[0] if turnovers[0] > 0 else 1
            last_turnover = turnovers[-1] if turnovers[-1] > 0 else 1
            periods = len(turnovers)
            
            growth_rate = ((last_turnover / first_turnover) ** (1 / periods)) - 1
            
            # Calculate volatility (coefficient of variation)
            df = pd.Series(turnovers)
            mean_turnover = df.mean()
            volatility = df.std() / mean_turnover if mean_turnover > 0 else 0
            
            # Determine trend
            if growth_rate > 0.05:  # 5% growth
                trend = "growing"
            elif growth_rate < -0.05:  # 5% decline
                trend = "declining"
            else:
                trend = "stable"
            
            return {
                "trend": trend,
                "growth_rate": growth_rate,
                "volatility": volatility,
                "avg_monthly_turnover": mean_turnover,
                "total_periods": periods
            }
            
        except Exception as e:
            logger.error(f"Error analyzing turnover trends: {e}")
            return {"trend": "error", "growth_rate": 0.0, "volatility": 0.0}

class GSTDataIngestion:
    """Main GST data ingestion orchestrator"""
    
    def __init__(self, api_client: GSTAPIClient, db_session):
        self.api_client = api_client
        self.db_session = db_session
        self.processor = GSTDataProcessor()
    
    @log_execution_time(logger)
    async def ingest_gst_data(self, gstin: str, lookback_months: int = 12) -> Dict[str, Any]:
        """Complete GST data ingestion pipeline"""
        logger.info(f"Starting GST data ingestion for {gstin}")
        
        # Validate GSTIN
        validation_result = self.processor.validate_gstin(gstin)
        if not validation_result["is_valid"]:
            logger.warning(f"GSTIN validation failed: {validation_result['errors']}")
            return {
                "error": "invalid_gstin",
                "validation_errors": validation_result["errors"],
                "gstin": gstin
            }
        
        try:
            # Fetch GST profile
            profile_data = await self.api_client.get_gst_profile(gstin)
            if "error" in profile_data:
                return profile_data
            
            # Fetch GST returns
            end_date = datetime.now().strftime('%Y-%m-%d')
            start_date = (datetime.now() - timedelta(days=lookback_months * 30)).strftime('%Y-%m-%d')
            
            returns_data = await self.api_client.get_gst_returns(gstin, start_date, end_date)
            if "error" in returns_data:
                # Profile data is still valuable even without returns
                logger.warning(f"Could not fetch returns for {gstin}: {returns_data.get('error')}")
                returns_data = {"returns": []}
            
            # Process the data
            processed_data = await self._process_gst_data(profile_data, returns_data)
            
            # Store in database
            await self._store_gst_data(gstin, processed_data)
            
            logger.info(f"GST data ingestion completed successfully for {gstin}")
            return processed_data
            
        except Exception as e:
            logger.error(f"Error in GST data ingestion for {gstin}: {e}")
            return {
                "error": "ingestion_failed",
                "message": str(e),
                "gstin": gstin
            }
    
    async def _process_gst_data(self, profile_data: Dict[str, Any], returns_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process raw GST data into structured format"""
        returns_list = returns_data.get("returns", [])
        
        # Calculate compliance metrics
        compliance_metrics = self.processor.calculate_compliance_score(returns_list)
        
        # Analyze turnover trends
        turnover_analysis = self.processor.analyze_turnover_trends(returns_list)
        
        # Prepare processed data
        processed_data = {
            "profile": {
                "gstin": profile_data.get("gstin"),
                "legal_name": profile_data.get("legalName"),
                "trade_name": profile_data.get("tradeName"),
                "registration_date": profile_data.get("registrationDate"),
                "business_nature": profile_data.get("businessNature"),
                "aggregate_turnover": profile_data.get("aggregateTurnover", 0),
                "state_code": profile_data.get("gstin", "")[:2],
                "status": profile_data.get("status", "Unknown")
            },
            "returns": returns_list,
            "compliance_metrics": compliance_metrics,
            "turnover_analysis": turnover_analysis,
            "data_quality_score": self._calculate_data_quality_score(profile_data, returns_list),
            "ingestion_timestamp": datetime.utcnow().isoformat()
        }
        
        return processed_data
    
    async def _store_gst_data(self, gstin: str, processed_data: Dict[str, Any]):
        """Store processed GST data in database"""
        try:
            # Store in MongoDB for document storage
            mongo_collection = get_mongo_collection("gst_data")
            
            # Encrypt sensitive data
            processed_data_copy = processed_data.copy()
            if "profile" in processed_data_copy:
                if processed_data_copy["profile"].get("gstin"):
                    processed_data_copy["profile"]["gstin_encrypted"] = encrypt_sensitive_data(gstin)
                
            document = {
                "gstin_hash": hash(gstin),  # For indexing without storing plain GSTIN
                "data": processed_data_copy,
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow()
            }
            
            # Upsert document
            mongo_collection.replace_one(
                {"gstin_hash": hash(gstin)},
                document,
                upsert=True
            )
            
            logger.info(f"GST data stored successfully for {gstin}")
            
        except Exception as e:
            logger.error(f"Error storing GST data for {gstin}: {e}")
            raise
    
    def _calculate_data_quality_score(self, profile_data: Dict[str, Any], returns_data: List[Dict[str, Any]]) -> float:
        """Calculate overall data quality score"""
        quality_factors = []
        
        # Profile completeness
        required_profile_fields = ["gstin", "legalName", "registrationDate", "businessNature"]
        present_fields = sum(1 for field in required_profile_fields if profile_data.get(field))
        profile_completeness = present_fields / len(required_profile_fields)
        quality_factors.append(profile_completeness * 0.4)
        
        # Returns data availability
        expected_returns = 12  # 12 months
        actual_returns = len(returns_data)
        returns_availability = min(1.0, actual_returns / expected_returns)
        quality_factors.append(returns_availability * 0.6)
        
        return sum(quality_factors)

# Demo/Mock implementation for development
class MockGSTAPIClient:
    """Mock GST API client for testing"""
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass
    
    async def get_gst_profile(self, gstin: str) -> Dict[str, Any]:
        """Mock GST profile response"""
        return {
            "gstin": gstin,
            "legalName": "Demo Company Pvt Ltd",
            "tradeName": "Demo Company",
            "registrationDate": "2020-01-15",
            "businessNature": "Manufacturing",
            "aggregateTurnover": 5000000,
            "status": "Active"
        }
    
    async def get_gst_returns(self, gstin: str, from_date: str, to_date: str) -> Dict[str, Any]:
        """Mock GST returns response"""
        import random
        from datetime import datetime, timedelta
        
        returns = []
        start_date = datetime.strptime(from_date, '%Y-%m-%d')
        
        for i in range(12):  # 12 months of returns
            period_date = start_date + timedelta(days=30 * i)
            period = period_date.strftime('%m%Y')
            
            returns.append({
                "period": period,
                "total_turnover": random.uniform(300000, 600000),
                "total_tax": random.uniform(30000, 60000),
                "status": "Filed",
                "filing_date": period_date.strftime('%Y-%m-%d'),
                "late_fee": 0 if random.random() > 0.2 else random.uniform(100, 1000),
                "amended": random.random() < 0.1
            })
        
        return {"returns": returns}
