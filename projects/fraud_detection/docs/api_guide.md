# Local API guide

The FastAPI service is a local demo that scores one transaction at a time. Start it from the project folder after creating `models/fraud_model.joblib` by running the save cell in notebook 04:

```powershell
uvicorn app.api:app --port 8001
```

Open `http://127.0.0.1:8001/docs` to inspect and try the endpoints. The dashboard at `http://localhost:8503` calls the same service.

![FastAPI interactive documentation](../screenshots/fraud_api_docs.png)

## Prediction endpoint

`POST /predict?threshold=0.5`

Example request body:

```json
{
  "step": 3,
  "type": "CASH_OUT",
  "amount": 1100,
  "oldbalanceOrg": 2000,
  "newbalanceOrig": 900,
  "oldbalanceDest": 0,
  "newbalanceDest": 1100
}
```

The response contains a `fraud_score`, the threshold, a `flagged_for_review` value, and a short message. The threshold can be changed from 0 to 1. A flagged result means the score met the review cutoff; it is not a confirmed fraud label.

`GET /health` reports whether the saved model file is available. `GET /` gives a short API status message.
