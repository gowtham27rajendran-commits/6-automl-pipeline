"""
AutoML Training Pipeline

Orchestrates: data loading → validation → feature engineering → 
model selection → training → evaluation → registry.
"""
import mlflow
import mlflow.sklearn
import optuna
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, f1_score, classification_report
import shap
import joblib
from typing import Dict, Any, List, Tuple
import warnings
warnings.filterwarnings("ignore")

MLFLOW_TRACKING_URI = "http://localhost:5000"
EXPERIMENT_NAME = "automl-classification"


class DataValidator:
    """
    Validates dataset before training.
    Catches problems early — better than debugging a failed 4-hour training run.
    """
    def validate(self, df: pd.DataFrame, target_col: str) -> Dict[str, Any]:
        report = {
            "rows": len(df),
            "columns": len(df.columns),
            "null_pct": (df.isnull().sum() / len(df) * 100).to_dict(),
            "target_distribution": df[target_col].value_counts(normalize=True).to_dict(),
            "issues": []
        }

        # Check class imbalance
        class_ratio = df[target_col].value_counts(normalize=True)
        if class_ratio.min() < 0.05:
            report["issues"].append(f"Severe class imbalance: minority class = {class_ratio.min():.1%}")

        # Check null rates
        high_null = {col: pct for col, pct in report["null_pct"].items() if pct > 20}
        if high_null:
            report["issues"].append(f"High null rate columns: {high_null}")

        # Check minimum rows
        if len(df) < 100:
            report["issues"].append("Dataset too small for reliable ML (<100 rows)")

        return report


class FeatureEngineer:
    """
    Automated + manual feature transforms.
    Automated: imputation, encoding, scaling.
    Manual: domain-specific transforms defined in config.
    """
    def __init__(self):
        self.scaler = StandardScaler()
        self._fitted = False

    def fit_transform(self, df: pd.DataFrame, target_col: str) -> Tuple[np.ndarray, np.ndarray]:
        X = df.drop(columns=[target_col])
        y = df[target_col].values

        # Auto-handle numeric only (TODO: add categorical encoding)
        X_numeric = X.select_dtypes(include=[np.number]).fillna(X.median())

        # TODO: Add feature interactions, polynomial features, target encoding
        X_scaled = self.scaler.fit_transform(X_numeric)
        self._fitted = True
        self.feature_names = X_numeric.columns.tolist()
        return X_scaled, y

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X_numeric = df.select_dtypes(include=[np.number]).fillna(0)
        return self.scaler.transform(X_numeric)


class ModelSelector:
    """
    Bayesian hyperparameter optimization using Optuna.

    Why Optuna over GridSearchCV?
    GridSearchCV tries every combination: 5 params × 5 values = 3125 trials.
    Optuna uses Tree-structured Parzen Estimator (TPE) — a Bayesian approach
    that focuses on promising regions. Gets to 90% quality in ~50 trials.
    """
    def __init__(self, n_trials: int = 50, cv_folds: int = 5):
        self.n_trials = n_trials
        self.cv_folds = cv_folds

    def _objective(self, trial, X, y, model_type: str):
        if model_type == "random_forest":
            model = RandomForestClassifier(
                n_estimators=trial.suggest_int("n_estimators", 50, 500),
                max_depth=trial.suggest_int("max_depth", 3, 20),
                min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
                max_features=trial.suggest_categorical("max_features", ["sqrt", "log2"]),
                random_state=42,
                n_jobs=-1
            )
        elif model_type == "gradient_boosting":
            model = GradientBoostingClassifier(
                n_estimators=trial.suggest_int("n_estimators", 50, 300),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                max_depth=trial.suggest_int("max_depth", 2, 8),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                random_state=42
            )
        else:
            model = LogisticRegression(
                C=trial.suggest_float("C", 0.001, 100, log=True),
                random_state=42, max_iter=1000
            )

        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
        scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
        return scores.mean()

    def search(self, X, y, model_type: str = "random_forest") -> Dict:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda trial: self._objective(trial, X, y, model_type),
            n_trials=self.n_trials
        )
        return {
            "best_params": study.best_params,
            "best_score": study.best_value,
            "model_type": model_type
        }


class ModelEvaluator:
    """
    Comprehensive evaluation: metrics + SHAP explainability.
    """
    def evaluate(self, model, X_test, y_test, feature_names: List[str]) -> Dict:
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

        metrics = {
            "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
            "f1": round(f1_score(y_test, y_pred, average="weighted"), 4),
        }

        # SHAP feature importance — required for model explainability
        # TODO: Handle non-tree models with KernelExplainer (slower)
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test[:100])  # sample for speed
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            metrics["feature_importance"] = dict(zip(feature_names, mean_abs_shap.tolist()))
        except Exception:
            metrics["feature_importance"] = {}

        return metrics


def train_pipeline(data_path: str, target_col: str, model_type: str = "random_forest"):
    """Full training run with MLflow tracking."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = pd.read_csv(data_path)

    validator = DataValidator()
    validation_report = validator.validate(df, target_col)
    if validation_report["issues"]:
        print(f"⚠️  Data issues: {validation_report['issues']}")

    engineer = FeatureEngineer()
    X, y = engineer.fit_transform(df, target_col)

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    selector = ModelSelector(n_trials=30)
    best = selector.search(X_train, y_train, model_type)

    with mlflow.start_run():
        mlflow.log_params(best["best_params"])
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("training_rows", len(X_train))
        mlflow.log_param("cv_auc", best["best_score"])

        # Train final model with best params
        if model_type == "random_forest":
            final_model = RandomForestClassifier(**best["best_params"], random_state=42, n_jobs=-1)
        else:
            final_model = GradientBoostingClassifier(**best["best_params"], random_state=42)

        final_model.fit(X_train, y_train)

        evaluator = ModelEvaluator()
        eval_metrics = evaluator.evaluate(final_model, X_test, y_test, engineer.feature_names)

        mlflow.log_metrics({k: v for k, v in eval_metrics.items() if isinstance(v, (int, float))})
        mlflow.sklearn.log_model(final_model, "model")

        print(f"✅ Training complete. ROC-AUC: {eval_metrics['roc_auc']}, F1: {eval_metrics['f1']}")
        print(f"   Run ID: {mlflow.active_run().info.run_id}")
        return final_model, eval_metrics


if __name__ == "__main__":
    # Example: train on sklearn's breast cancer dataset
    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer(as_frame=True)
    df = data.frame
    df["target"] = data.target
    df.to_csv("/tmp/sample_data.csv", index=False)
    train_pipeline("/tmp/sample_data.csv", target_col="target")
