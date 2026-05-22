# AutoML Pipeline

An end-to-end automated ML pipeline: data ingestion → feature engineering → model selection → training → evaluation → model registry → serving.

## Architecture

```
Data Source (CSV / DB / API)
    ↓
Data Validator (schema, drift, nulls)
    ↓
Feature Engineering (auto + manual transforms)
    ↓
Model Selection (grid/random/Bayesian search)
    ↓
Training + Cross-Validation
    ↓
Evaluation (metrics, bias audit, calibration)
    ↓
Model Registry (versioned, tagged, with lineage)
    ↓
Serving API (load model by version or "latest")
```

## Key Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| Hyperparameter search | Optuna (Bayesian) | 3x more efficient than grid search |
| Model registry | MLflow | Industry standard, integrates with all major cloud |
| Experiment tracking | MLflow runs | Reproducible — every run logs params, metrics, artifacts |
| Model serialization | joblib + ONNX | ONNX enables cross-language serving |
| Evaluation | SHAP for explainability | Required for regulated industries (finance, healthcare) |

## Running Locally

```bash
pip install -r requirements.txt
mlflow ui &   # experiment tracking at localhost:5000
python pipeline/training/train.py --config configs/default.yaml
```

## What to implement next

- [ ] Data drift detection using KS-test on feature distributions
- [ ] Automated retraining trigger when drift detected
- [ ] A/B testing between model versions
- [ ] ONNX export for cross-language serving

## Interview Talking Points

**"What is Bayesian hyperparameter optimization?"**
Instead of trying all combinations (grid) or random ones (random search), Bayesian optimization builds a probabilistic model of which hyperparameters are likely to perform well based on previous trials. It focuses search on promising regions, needing ~3x fewer trials than grid search.

**"Why track experiments with MLflow?"**
Without tracking, you can't answer: "What was the model that went to production 6 months ago trained on?" MLflow logs every run's code version, parameters, dataset hash, and metrics — full reproducibility.

**"What is SHAP and why does it matter?"**
SHAP (SHapley Additive exPlanations) shows the contribution of each feature to each prediction. A bank using your fraud model must explain to a regulator why a transaction was flagged. "The model said so" is not acceptable — SHAP makes it auditable.
