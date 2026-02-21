# Lead Scoring AI (Healthcare Inbound)

Production-grade inbound lead verification and scoring system that predicts **probability of show**, with source-bias controls.

## Stack
- **Backend:** FastAPI
- **ML:** scikit-learn (RandomForest)
- **Database:** PostgreSQL via SQLAlchemy
- **Frontend:** Streamlit

## Files
- `app.py` - FastAPI scoring API and persistence.
- `train_model.py` - model training pipeline with stratification + bias report.
- `parser.py` - campaign parser (city/product/campaign_type/intent).
- `scoring.py` - scoring service + bias detection utility.
- `routing.py` - workforce routing SLA logic.
- `dashboard.py` - Streamlit dashboard.
- `train_sample_data.py` - synthetic data helper.

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train_sample_data.py
python train_model.py --data historical_leads.csv
uvicorn app:app --reload
streamlit run dashboard.py
```

## API
`POST /score-lead`
```json
{
  "campaign_name": "Mum_Ser_Implant_LeadForm_IVF_Exact",
  "timestamp": "2025-01-15T10:30:00",
  "city": "Mumbai"
}
```

Response:
```json
{
  "score": 82,
  "probability": 0.63,
  "priority": "HIGH"
}
```

## Bias Prevention Included
1. **Stratified training split** for class balance.
2. **Source-level bias detection** (`max_probability_gap`) on evaluation predictions.
3. **Feature importance monitoring** stored in metadata for drift review.

> Source is included as one signal in model context, not a standalone decision driver.
