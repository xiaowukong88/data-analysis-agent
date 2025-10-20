"""AutoML modeling pipeline with optional gradient boosting support."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from data_analysis_agent.utils.logging_setup import get_logger

LOGGER = get_logger(__name__)


def _safe_import(module_name: str, class_name: str) -> Optional[Any]:
    """Attempt to import a class dynamically; log a warning on failure."""
    try:
        module = __import__(module_name, fromlist=[class_name])
        return getattr(module, class_name)
    except ImportError:
        LOGGER.warning("Optional dependency %s for %s is unavailable.", module_name, class_name)
        return None


XGBClassifier = _safe_import("xgboost", "XGBClassifier")
XGBRegressor = _safe_import("xgboost", "XGBRegressor")
LGBMClassifier = _safe_import("lightgbm", "LGBMClassifier")
LGBMRegressor = _safe_import("lightgbm", "LGBMRegressor")


@dataclass
class AutoMLResult:
    """Container for AutoML outputs."""

    best_model_name: str
    best_model: Pipeline
    test_metrics: Dict[str, float]
    cv_scores: Dict[str, float]
    holdout_data: Dict[str, Any]
    artifacts: Dict[str, Any]
    feature_importance: Dict[str, float]
    task_type: str


class AutoMLModeling:
    """Conduct AutoML experiments with a curated model list."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def run(self, dataframe: pd.DataFrame, target_column: str) -> Dict[str, Any]:
        """Execute AutoML and return serialized results."""
        if target_column not in dataframe.columns:
            raise ValueError(f"Target column {target_column} missing from dataframe.")
        X = dataframe.drop(columns=[target_column])
        y = dataframe[target_column]
        task_type = self._infer_task_type(y)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=self.random_state,
            stratify=y if task_type == "classification" else None,
        )
        label_encoder: Optional[LabelEncoder] = None
        if task_type == "classification":
            label_encoder = LabelEncoder()
            y_train_encoded = label_encoder.fit_transform(y_train)
            y_test_encoded = label_encoder.transform(y_test)
        else:
            y_train_encoded = y_train
            y_test_encoded = y_test
        preprocessor = self._build_preprocessor(X_train)
        models = self._build_model_candidates(task_type)
        cv = (
            StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
            if task_type == "classification"
            else KFold(n_splits=5, shuffle=True, random_state=self.random_state)
        )
        scoring = "accuracy" if task_type == "classification" else "neg_mean_squared_error"
        cv_scores: Dict[str, float] = {}
        best_score: float = -np.inf
        best_pipeline: Optional[Pipeline] = None
        best_model_name = ""
        for name, estimator in models:
            pipeline = Pipeline(
                steps=[
                    ("preprocess", preprocessor),
                    ("model", estimator),
                ]
            )
            try:
                scores = cross_val_score(
                    pipeline,
                    X_train,
                    y_train_encoded,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=None,
                    error_score="raise",
                )
            except Exception as exc:
                LOGGER.warning("Model %s failed during cross-validation: %s", name, exc)
                continue
            raw_score = float(scores.mean())
            if scoring == "neg_mean_squared_error":
                positive_score = -raw_score
                cv_scores[name] = positive_score
                selection_metric = positive_score
            else:
                cv_scores[name] = raw_score
                selection_metric = raw_score
            if selection_metric > best_score:
                best_score = selection_metric
                best_pipeline = pipeline
                best_model_name = name
        if best_pipeline is None:
            raise RuntimeError("No model succeeded during AutoML search.")
        best_pipeline.fit(X_train, y_train_encoded)
        predictions = best_pipeline.predict(X_test)
        if task_type == "classification" and label_encoder is not None:
            predictions_human = label_encoder.inverse_transform(predictions)
            y_test_human = label_encoder.inverse_transform(y_test_encoded)
            test_metrics = {
                "accuracy": float(accuracy_score(y_test_encoded, predictions)),
                "f1_macro": float(f1_score(y_test_encoded, predictions, average="macro")),
            }
        else:
            predictions_human = predictions
            y_test_human = y_test
            mse = float(mean_squared_error(y_test, predictions))
            rmse = float(np.sqrt(mse))
            r2 = float(r2_score(y_test, predictions))
            test_metrics = {"mse": mse, "rmse": rmse, "r2": r2}
        feature_importance = self._compute_feature_importance(best_pipeline)
        artifacts = {
            "best_model": best_pipeline,
            "scaler": self._extract_scaler(best_pipeline),
            "label_encoders": {"target": label_encoder} if label_encoder else {},
        }
        result = AutoMLResult(
            best_model_name=best_model_name,
            best_model=best_pipeline,
            test_metrics=test_metrics,
            cv_scores=cv_scores,
            holdout_data={"features": X_test, "target": y_test_human},
            artifacts=artifacts,
            feature_importance=feature_importance,
            task_type=task_type,
        )
        LOGGER.info("AutoML selected %s with metrics %s", best_model_name, test_metrics)
        return result.__dict__

    def _infer_task_type(self, target_series: pd.Series) -> str:
        """Decide between regression and classification tasks."""
        unique_values = target_series.nunique(dropna=True)
        if (
            (pd.api.types.is_object_dtype(target_series) or pd.api.types.is_categorical_dtype(target_series))
            and unique_values <= 20
            and len(target_series) >= 50
        ):
            return "classification"
        return "regression"

    def _build_preprocessor(self, dataframe: pd.DataFrame) -> ColumnTransformer:
        """Create a column transformer for numeric and categorical features."""
        numeric_features = dataframe.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = dataframe.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
        transformers: List[Tuple[str, Any, List[str]]] = []
        if numeric_features:
            transformers.append(("num", StandardScaler(), numeric_features))
        if categorical_features:
            try:
                encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            except TypeError:
                encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
            transformers.append(("cat", encoder, categorical_features))
        if not transformers:
            transformers.append(("identity", "passthrough", dataframe.columns.tolist()))
        return ColumnTransformer(transformers=transformers, remainder="drop")

    def _build_model_candidates(self, task_type: str) -> List[Tuple[str, Any]]:
        """Assemble candidate estimators."""
        if task_type == "classification":
            candidates: List[Tuple[str, Any]] = [
                ("logistic_regression", LogisticRegression(max_iter=1000)),
                ("random_forest_classifier", RandomForestClassifier(random_state=self.random_state)),
            ]
            if XGBClassifier is not None:
                candidates.append(
                    (
                        "xgb_classifier",
                        XGBClassifier(
                            random_state=self.random_state,
                            eval_metric="logloss",
                            use_label_encoder=False,
                        ),
                    )
                )
            if LGBMClassifier is not None:
                candidates.append(("lgbm_classifier", LGBMClassifier(random_state=self.random_state)))
        else:
            candidates = [
                ("linear_regression", LinearRegression()),
                ("random_forest_regressor", RandomForestRegressor(random_state=self.random_state)),
            ]
            if XGBRegressor is not None:
                candidates.append(
                    (
                        "xgb_regressor",
                        XGBRegressor(random_state=self.random_state, objective="reg:squarederror"),
                    )
                )
            if LGBMRegressor is not None:
                candidates.append(("lgbm_regressor", LGBMRegressor(random_state=self.random_state)))
        return candidates

    def _compute_feature_importance(self, pipeline: Pipeline) -> Dict[str, float]:
        """Derive feature importance values where available."""
        try:
            preprocessor: ColumnTransformer = pipeline.named_steps["preprocess"]
            model = pipeline.named_steps["model"]
            feature_names = self._feature_names(preprocessor)
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
            elif hasattr(model, "coef_"):
                importances = np.abs(model.coef_)
                if np.ndim(importances) > 1:
                    importances = np.mean(importances, axis=0)
            else:
                return {}
            importances = np.array(importances).flatten()
            importance_map = {
                feature_names[idx]: float(val) for idx, val in enumerate(importances) if idx < len(feature_names)
            }
            return dict(sorted(importance_map.items(), key=lambda item: item[1], reverse=True))
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("Failed to compute feature importance: %s", exc)
            return {}

    def _feature_names(self, preprocessor: ColumnTransformer) -> List[str]:
        """Extract feature names from the column transformer."""
        try:
            return list(preprocessor.get_feature_names_out())
        except Exception:  # pragma: no cover
            feature_names: List[str] = []
            for _, transformer, columns in preprocessor.transformers_:
                if hasattr(transformer, "get_feature_names_out"):
                    transformed_names = transformer.get_feature_names_out(columns)
                else:
                    transformed_names = columns
                feature_names.extend(transformed_names)
            return feature_names

    def _extract_scaler(self, pipeline: Pipeline) -> Optional[StandardScaler]:
        """Retrieve the numeric scaler from the fitted pipeline."""
        preprocessor: ColumnTransformer = pipeline.named_steps["preprocess"]
        scaler = preprocessor.named_transformers_.get("num")
        return scaler

