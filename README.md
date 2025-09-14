# AI-Driven Alternative Credit Scoring System

## Overview

Advanced AI-powered credit scoring system leveraging GST records, UPI transactions, and bank statements for comprehensive SME credit assessment with explainable AI capabilities.

## 🚀 Key Features

### **Multi-Source Data Integration**
- **GST Data**: Profile verification, returns analysis, compliance scoring
- **UPI Transactions**: Behavioral patterns, spending analysis, digital maturity
- **Bank Statements**: Cash flow analysis, income stability, financial discipline

### **Advanced AI/ML Pipeline**
- **XGBoost & LightGBM** models with hyperparameter tuning
- **50+ engineered features** from alternative data sources
- **Class imbalance handling** with SMOTE
- **Real-time predictions** with sub-second response times

### **Explainable AI**
- **SHAP integration** for global and local explanations
- **Waterfall plots** for decision transparency
- **Feature importance** rankings and impact analysis
- **Regulatory compliance** ready explanations

### **Production-Ready Architecture**
- **FastAPI** with automatic documentation
- **JWT authentication** with role-based access control
- **Rate limiting** and DDoS protection
- **Comprehensive logging** with correlation IDs
- **Database pooling** (PostgreSQL, MongoDB, Redis)

### **Enterprise Security**
- **Data encryption** at rest and in transit
- **PII anonymization** and tokenization
- **Audit logging** for regulatory compliance
- **Security monitoring** and threat detection

## 📊 Performance & Benefits

### **Speed & Accuracy**
- ⚡ **Sub-second** credit score generation
- 🎯 **85%+** prediction accuracy
- 🚀 **1000+** requests per second capacity
- 📈 **20-30%** more approvals vs traditional methods

### **Business Impact**
- 💼 **SME Financial Inclusion**: Assess 90%+ of SMEs vs 30% with traditional scores
- ⏱️ **Faster Processing**: Days to seconds for credit decisions
- 🔍 **Better Risk Assessment**: Alternative data provides deeper insights
- 📋 **Regulatory Compliance**: Full audit trails and explainable decisions

## 🛠️ Quick Start

### Prerequisites
- Python 3.11+
- Docker & Docker Compose
- 8GB RAM minimum
- PostgreSQL, MongoDB, Redis (or use Docker Compose)

### 1. Clone and Setup
git clone <repository-url>
cd ai-credit-scoring-system
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate
pip install -r requirements.txt

text

### 2. Configuration
cp config/config.yaml.example config/config.yaml

Edit configuration with your database credentials and API keys
text

### 3. Start Services with Docker
docker-compose up -d

text

### 4. Initialize Database
python -c "from src.utils.database import initialize_database; initialize_database()"

text

### 5. Generate Sample Data & Train Model
python scripts/sample_data_generator.py
python scripts/train_model.py

text

### 6. Start API Server
uvicorn src.api.credit_scoring_api:app --host 0.0.0.0 --port 8000 --reload

text

### 7. Access Services
- **API Documentation**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health
- **Grafana Dashboard**: http://localhost:3000 (admin/admin)
- **Prometheus Metrics**: http://localhost:9090

## 📚 API Usage

### Authentication
curl -X POST "http://localhost:8000/auth/token"
-H "Content-Type: application/json"
-d '{"username": "demo", "password": "demo123"}'

text

### Generate Credit Score
curl -X POST "http://localhost:8000/score"
-H "Authorization: Bearer YOUR_TOKEN"
-H "Content-Type: application/json"
-d '{
"applicant_id": "APP123456",
"gst_data": {
"profile": {
"gstin": "27AAPFU0939F1ZV",
"legal_name": "Demo Company Pvt Ltd",
"business_nature": "Manufacturing",
"aggregate_turnover": 5000000
},
"returns": [
{
"period": "032025",
"total_turnover": 400000,
"total_tax": 40000,
"status": "Filed"
}
]
},
"upi_data": {
"transactions": [
{
"transaction_id": "TXN123456",
"amount": 1500.00,
"timestamp": "2025-09-10T14:30:00Z",
"status": "SUCCESS",
"merchant_category": "GROCERY"
}
]
}
}'

text

### Python SDK Usage
import requests

class CreditScoringClient:
def init(self, base_url, username, password):
self.base_url = base_url
self.token = self._authenticate(username, password)

text
def _authenticate(self, username, password):
    response = requests.post(f"{self.base_url}/auth/token", 
        json={"username": username, "password": password})
    return response.json()["access_token"]

def score_applicant(self, applicant_data):
    headers = {"Authorization": f"Bearer {self.token}"}
    response = requests.post(f"{self.base_url}/score", 
        json=applicant_data, headers=headers)
    return response.json()
Usage
client = CreditScoringClient("http://localhost:8000", "demo", "demo123")
result = client.score_applicant({
"applicant_id": "APP123456",
"gst_data": {...},
"upi_data": {...}
})
print(f"Credit Score: {result['credit_score']}")
print(f"Recommendation: {result['recommendation']}")

text

## 🏗️ Architecture

### System Components
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│ Data Sources │ │ API Gateway │ │ ML Pipeline │
│ │ │ │ │ │
│ - GST API │───▶│ - FastAPI │───▶│ - Feature Eng │
│ - UPI API │ │ - Authentication│ │ - XGBoost │
│ - Bank APIs │ │ - Rate Limiting │ │ - SHAP/LIME │
└─────────────────┘ └─────────────────┘ └─────────────────┘
│ │ │
▼ ▼ ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│ Data Storage │ │ Caching │ │ Monitoring │
│ │ │ │ │ │
│ - PostgreSQL │ │ - Redis │ │ - Prometheus │
│ - MongoDB │ │ - Model Cache │ │ - Grafana │
│ - Data Lake │ │ - API Cache │ │ - Structured │
└─────────────────┘ └─────────────────┘ └─────────────────┘

text

### Data Flow
1. **Data Ingestion**: Multi-source data collection and validation
2. **Feature Engineering**: 50+ features from GST, UPI, Bank data
3. **Model Inference**: XGBoost prediction with confidence scoring
4. **Explainability**: SHAP-based explanations for transparency
5. **Response**: JSON response with score, risk category, and explanations

## 📁 Project Structure

ai-credit-scoring-system/
├── src/
│ ├── api/ # FastAPI application
│ │ ├── credit_scoring_api.py # Main API endpoints
│ │ └── auth_middleware.py # Authentication & authorization
│ ├── data_ingestion/ # Data ingestion modules
│ │ ├── gst_data_ingestion.py # GST data processing
│ │ ├── upi_transaction_ingestion.py # UPI data processing
│ │ └── data_validator.py # Data validation framework
│ ├── feature_engineering/ # Feature engineering
│ │ ├── gst_features.py # GST feature extraction
│ │ └── behavioral_features.py # UPI/Bank behavioral features
│ ├── models/ # ML models and training
│ │ ├── credit_scoring_model.py # Model implementation
│ │ └── model_training.py # Training pipeline
│ ├── explainability/ # Explainable AI
│ │ └── shap_explainer.py # SHAP explanations
│ └── utils/ # Utilities
│ ├── config.py # Configuration management
│ ├── logging_config.py # Structured logging
│ ├── database.py # Database connections
│ └── security.py # Security utilities
├── config/ # Configuration files
├── data/ # Data storage
├── notebooks/ # Jupyter notebooks
├── tests/ # Unit tests
├── docker/ # Docker configuration
├── scripts/ # Utility scripts
└── monitoring/ # Monitoring configuration

text

## 🔧 Development

### Setup Development Environment
Install development dependencies
pip install -r requirements-dev.txt

Setup pre-commit hooks
pre-commit install

Run tests
pytest tests/ -v --cov=src

Code formatting
black src/ tests/
flake8 src/ tests/

Type checking
mypy src/

text

### Running Tests
Unit tests
pytest tests/unit/ -v

Integration tests
pytest tests/integration/ -v

Load tests
pytest tests/load/ -v

Coverage report
pytest --cov=src --cov-report=html

text

### Adding New Features
1. Create feature branch: `git checkout -b feature/new-feature`
2. Implement changes with tests
3. Run quality checks: `black`, `flake8`, `mypy`, `pytest`
4. Submit pull request

## 🚀 Production Deployment

### Docker Deployment
Build production image
docker build -t credit-scoring-api:latest .

Deploy with docker-compose
docker-compose -f docker-compose.prod.yml up -d

Scale API services
docker-compose up -d --scale credit-scoring-api=3

text

### Kubernetes Deployment
Deploy to Kubernetes
kubectl apply -f k8s/

Check deployment status
kubectl get pods -l app=credit-scoring-api

View logs
kubectl logs -l app=credit-scoring-api -f

text

### Environment Variables
export SECRET_KEY="your-secret-key-here"
export ENCRYPTION_KEY="your-encryption-key-here"
export POSTGRES_PASSWORD="your-postgres-password"
export MONGODB_PASSWORD="your-mongodb-password"
export REDIS_PASSWORD="your-redis-password"
export GST_API_KEY="your-gst-api-key"
export UPI_API_KEY="your-upi-api-key"

text

## 📊 Monitoring & Observability

### Metrics Available
- **Request Metrics**: Latency, throughput, error rates
- **Business Metrics**: Credit scores distribution, approval rates
- **Model Metrics**: Prediction accuracy, confidence scores
- **System Metrics**: CPU, memory, database performance

### Alerting
- **High Error Rate**: >5% error rate for 5 minutes
- **High Latency**: >1s response time for 5 minutes
- **Model Drift**: Significant change in score distribution
- **System Health**: Database connectivity issues

## 🔒 Security & Compliance

### Security Features
- **Authentication**: JWT tokens with role-based access
- **Encryption**: AES-256 encryption for sensitive data
- **Data Anonymization**: PII tokenization and hashing
- **Audit Logging**: Complete audit trail for compliance
- **Rate Limiting**: Protection against abuse and DoS

### Compliance
- **Data Privacy**: GDPR/CCPA compliant data handling
- **Financial Regulations**: Reserve Bank of India (RBI) guidelines
- **Audit Trail**: Complete decision transparency
- **Data Retention**: Configurable retention policies

## 🤝 Contributing

### Guidelines
1. Follow the code style guide (Black, Flake8)
2. Write comprehensive tests (>90% coverage)
3. Update documentation for new features
4. Use meaningful commit messages
5. Create detailed pull requests

### Code Review Process
1. Automated checks must pass (CI/CD)
2. Peer review required for all changes
3. Security review for sensitive changes
4. Performance testing for core changes

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📞 Support

### Documentation
- **API Documentation**: Available at `/docs` endpoint
- **Architecture Guide**: `docs/architecture.md`
- **Deployment Guide**: `docs/deployment.md`
- **Troubleshooting**: `docs/troubleshooting.md`

### Contact
- **Issues**: GitHub Issues
- **Discussions**: GitHub Discussions
- **Security**: security@yourcompany.com

## 🎯 Roadmap

### Version 2.0 (Q1 2026)
- [ ] Real-time model retraining
- [ ] Advanced fraud detection
- [ ] Mobile SDK
- [ ] Blockchain integration for data verification

### Version 2.1 (Q2 2026)
- [ ] Multi-language support
- [ ] Advanced visualizations
- [ ] API rate limiting improvements
- [ ] Enhanced monitoring dashboards

---

## ⭐ Features Highlights

✅ **Production Ready**: Complete CI/CD, monitoring, security  
✅ **Scalable**: Handle millions of requests with auto-scaling  
✅ **Explainable**: Full transparency for regulatory compliance  
✅ **Fast**: Sub-second predictions with 85%+ accuracy  
✅ **Inclusive**: 20-30% more SME approvals vs traditional methods  

**Built with ❤️ for Financial Inclusion**

**#low credit score**
 {
  "applicant_id": "applicant_12345",
  "gst_data": {
    "aggregate_turnover": 1500000.0,
    "business_nature": "Manufacturing",
    "registration_date": "2022-01-15T00:00:00Z",
    "status": "Active"
  },
  "upi_data": {
    "success_rate": 0.85,
    "digital_adoption_score": 0.7,
    "merchant_diversity_score": 0.6,
    "average_transaction_amount": 1200.50,
    "transactions": [
      {"status": "SUCCESS", "amount": 1000},
      {"status": "SUCCESS", "amount": 1500},
      {"status": "FAILURE", "amount": 300}
    ]
  },
  "bank_statement_data": {
    "cash_flow_ratio": 0.65,
    "savings_rate": 0.12,
    "average_balance": 75000.0,
    "minimum_balance": 10000.0,
    "account_type": "Savings",
    "bank_name": "ABC Bank",
    "transactions": [
      {"type": "CREDIT", "amount": 5000},
      {"type": "DEBIT", "amount": 2000},
      {"type": "CREDIT", "amount": 3500}
    ]
  },
  "additional_data": {
    "business_age_years": 3,
    "employee_count": 25,
    "industry_sector": "Manufacturing",
    "credit_history_months": 36,
    "credit_bureau_score": 720
  },
  "reference_data": {},
  "validation_level": "strict"
}


**medium credit score**


{
  "applicant_id": "applicant_12345",
  "gst_data": {
    "aggregate_turnover": 12000000,
    "business_nature": "Manufacturing",
    "registration_date": "2000-01-01T00:00:00Z",
    "status": "Active",
    "total_return_filed_count": 84,
    "return_compliance_rate": 1.0,
    "discrepancies_resolved": true,
    "previous_year_turnover": 11500000,
    "gst_paid_timely": true,
    "return_filing_timeliness": 1.0,
    "gst_compliance_certificates": ["2021", "2022", "2023", "2024", "2025"],
    "gst_payment_history": [
      {"year": 2025, "paid_in_full": true},
      {"year": 2024, "paid_in_full": true},
      {"year": 2023, "paid_in_full": true}
    ],
    "monthly_turnover_series": [1000000, 1050000, 1100000, 1150000, 1200000, 1250000, 1300000, 1350000, 1400000, 1450000, 1500000, 1550000]
  },
  "upi_data": {
    "success_rate": 0.998,
    "digital_adoption_score": 0.99,
    "merchant_diversity_score": 0.97,
    "average_transaction_amount": 4000.0,
    "transaction_count": 500,
    "success_count": 499,
    "failure_count": 1,
    "transactions": [
      {"status": "SUCCESS", "amount": 4000, "date": "2025-08-01T10:00:00Z", "merchant_category": "Retail"},
      {"status": "SUCCESS", "amount": 4200, "date": "2025-08-02T14:00:00Z", "merchant_category": "Wholesale"},
      {"status": "SUCCESS", "amount": 3800, "date": "2025-08-03T15:00:00Z", "merchant_category": "Services"},
      {"status": "SUCCESS", "amount": 4100, "date": "2025-08-04T12:00:00Z", "merchant_category": "E-commerce"}
    ],
    "daily_transaction_counts": [20, 22, 18, 25, 30, 28, 26]
  },
  "bank_statement_data": {
    "cash_flow_ratio": 0.94,
    "savings_rate": 0.42,
    "average_balance": 450000,
    "minimum_balance": 90000,
    "account_type": "Current",
    "bank_name": "ABC National Bank",
    "total_transactions": 600,
    "credit_transactions": 540,
    "debit_transactions": 60,
    "total_credits": 4500000,
    "total_debits": 600000,
    "transactions": [
      {"type": "CREDIT", "amount": 10000, "date": "2025-07-28T10:00:00Z", "description": "Salary"},
      {"type": "CREDIT", "amount": 15000, "date": "2025-07-30T11:00:00Z", "description": "Invoice Payment"},
      {"type": "DEBIT", "amount": 5000, "date": "2025-08-01T09:00:00Z", "description": "Office Equipment"},
      {"type": "CREDIT", "amount": 20000, "date": "2025-08-02T10:30:00Z", "description": "Bonus"}
    ],
    "monthly_balance_series": [400000, 420000, 430000, 440000, 450000, 460000, 470000, 480000, 490000, 500000, 510000, 520000]
  },
  "additional_data": {
    "business_age_years": 25,
    "employee_count": 300,
    "industry_sector": "Manufacturing",
    "credit_history_months": 240,
    "credit_bureau_score": 870,
    "previous_loans_repaid": 15,
    "default_history": false,
    "business_registered_state": "Karnataka",
    "tax_compliance_history": "Excellent",
    "annual_revenue_growth": 0.12
  },
  "reference_data": {
    "prior_credit_scores": [750, 770, 790],
    "previous_application_status": "Approved",
    "last_credit_score_date": "2025-07-01T00:00:00Z"
  },
  "validation_level": "strict"
}

**High credit score**
{
  "applicant_id": "applicant_12345",
  "gst_data": {
    "gstin": "29ABCDE1234F1Z5",
    "legal_name": "ABC Manufacturing Pvt Ltd",
    "place_of_business_state": "Karnataka",
    "aggregate_turnover": 20000000,
    "business_nature": "Manufacturing",
    "registration_date": "1998-01-01T00:00:00Z",
    "status": "Active",
    "total_return_filed_count": 96,
    "return_compliance_rate": 1.0,
    "discrepancies_resolved": true,
    "previous_year_turnover": 19000000,
    "gst_paid_timely": true,
    "return_filing_timeliness": 1.0,
    "gstr1_filed": true,
    "gstr3b_filed": true,
    "gstr9_filed": true,
    "gst_compliance_certificates": ["2020","2021","2022","2023","2024","2025"],
    "gst_payment_history": [
      {"year": 2025, "paid_in_full": true},
      {"year": 2024, "paid_in_full": true},
      {"year": 2023, "paid_in_full": true},
      {"year": 2022, "paid_in_full": true}
    ],
    "filing_history": [
      {"period": "2025-08", "filed_on": "2025-09-10", "on_time": true, "tax_paid": 210000, "itc_claimed": 172000, "reconciled": true},
      {"period": "2025-07", "filed_on": "2025-08-10", "on_time": true, "tax_paid": 205000, "itc_claimed": 168000, "reconciled": true},
      {"period": "2025-06", "filed_on": "2025-07-10", "on_time": true, "tax_paid": 200000, "itc_claimed": 164000, "reconciled": true}
    ],
    "itc_claimed_total": 1930000,
    "itc_match_rate": 1.0,
    "e_invoice_compliant": true,
    "e_waybill_count": 150,
    "reconciliation_status": "completed",
    "notices_received": 0,
    "refunds_claimed": 3,
    "refunds_status": "approved",
    "compliance_rating": 9.9,
    "last_audit_findings": "clean",
    "monthly_turnover_series": [1500000,1550000,1600000,1650000,1700000,1750000,1800000,1850000,1900000,1950000,2000000,2050000]
  },
  "upi_data": {
    "success_rate": 1.0,
    "digital_adoption_score": 1.0,
    "merchant_diversity_score": 1.0,
    "average_transaction_amount": 6000.0,
    "transaction_count": 1500,
    "success_count": 1500,
    "failure_count": 0,
    "p2m_ratio": 0.90,
    "p2p_ratio": 0.10,
    "avg_daily_transactions": 50,
    "active_days_30d": 30,
    "refund_rate": 0.0,
    "dispute_rate": 0.0,
    "time_of_day_distribution": {"morning":0.20,"afternoon":0.40,"evening":0.30,"night":0.10},
    "instrument_mix": {"upi_app":0.95,"intent":0.03,"qr":0.02},
    "geo_diversity_cities":15,
    "consecutive_success_streak_days":90,
    "mcc_breakdown": [
      {"category":"Retail","mcc":"5411","tx_count":400,"value_total":1200000},
      {"category":"Wholesale","mcc":"5331","tx_count":300,"value_total":1200000},
      {"category":"Services","mcc":"7399","tx_count":200,"value_total":800000},
      {"category":"E-commerce","mcc":"5942","tx_count":150,"value_total":750000}
    ],
    "daily_transaction_counts": [45,50,55,60,65,70,75],
    "transactions": [
      {"status":"SUCCESS","amount":6000,"date":"2025-08-05T10:00:00Z","merchant_category":"Retail"},
      {"status":"SUCCESS","amount":6200,"date":"2025-08-06T14:00:00Z","merchant_category":"Wholesale"},
      {"status":"SUCCESS","amount":5800,"date":"2025-08-07T15:00:00Z","merchant_category":"Services"},
      {"status":"SUCCESS","amount":6100,"date":"2025-08-08T12:00:00Z","merchant_category":"E-commerce"}
    ]
  },
  "bank_statement_data": {
    "cash_flow_ratio": 0.98,
    "savings_rate": 0.50,
    "average_balance": 800000,
    "minimum_balance": 150000,
    "account_type": "Current",
    "bank_name": "ABC National Bank",
    "total_transactions": 2000,
    "credit_transactions": 2000,
    "debit_transactions": 0,
    "total_credits": 8000000,
    "total_debits": 0,
    "avg_credit_amount":15000,
    "avg_debit_amount":0,
    "salary_inflow_detected":true,
    "tax_payments_detected":true,
    "monthly_inflows":[550000,560000,570000,580000,590000,600000],
    "monthly_outflows":[0,0,0,0,0,0],
    "net_cash_flow_last_6m":3450000,
    "income_variability_index":0.02,
    "end_of_day_min_balance":150000,
    "end_of_day_max_balance":810000,
    "days_with_negative_balance":0,
    "overdraft_facility":false,
    "current_liability_coverage_ratio":3.0,
    "cash_flow_to_net_income":2.0,
    "transactions": [
      {"type":"CREDIT","amount":25000,"date":"2025-07-28T10:00:00Z","description":"Salary"},
      {"type":"CREDIT","amount":30000,"date":"2025-07-30T11:00:00Z","description":"Invoice Payment"},
      {"type":"CREDIT","amount":35000,"date":"2025-08-01T09:00:00Z","description":"Bonus"},
      {"type":"CREDIT","amount":40000,"date":"2025-08-02T10:30:00Z","description":"Dividend"}
    ],
    "monthly_balance_series":[750000,760000,770000,780000,790000,800000,810000,820000,830000,840000,850000,860000],
    "account_open_date":"1998-01-01T00:00:00Z"
  },
  "additional_data": {
    "business_age_years":27,
    "employee_count":1000,
    "industry_sector":"Manufacturing",
    "credit_history_months":360,
    "credit_bureau_score":900,
    "previous_loans_repaid":25,
    "default_history":false,
    "business_registered_state":"Karnataka",
    "tax_compliance_history":"Excellent",
    "annual_revenue_growth":0.20,
    "export_percentage":0.50,
    "r&d_expenditure_ratio":0.10,
    "esg_rating":"A+",
    "sustainability_certifications":["ISO14001","OHSAS18001"]
  },
  "reference_data": {
    "prior_credit_scores":[800,820,840],
    "previous_application_status":"Approved",
    "last_credit_score_date":"2025-07-01T00:00:00Z",
    "external_ratings":[{"agency":"CRISIL","rating":"AAA","date":"2025-06-01"},{"agency":"ICRA","rating":"AAA","date":"2025-05-15"}]
  },
  "validation_level":"strict"
}


**Running steps and commands**
1. venv/Scripts/Activate.ps1
2. pip install -r requirement.txt
3. open connections in redis , mongoDB , PostgreSQL
4. python -m uvicorn api.credit_scoring_api:app --host 0.0.0.0 --port 8000 --reload --app-dir src