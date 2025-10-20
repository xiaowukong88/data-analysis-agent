"""Core agent implementation orchestrating the full data analysis workflow."""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from data_analysis_agent.automl.automl_modeling import AutoMLModeling
from data_analysis_agent.eda.automated_eda import AutomatedEDA
from data_analysis_agent.eval.evaluator import AgentEvaluator
from data_analysis_agent.monitor.business_monitor import (
    AlertLevel,
    BusinessMetricsMonitor,
    MetricThreshold,
)
from data_analysis_agent.report.intelligent_report import IntelligentReportGenerator
from data_analysis_agent.utils.logging_setup import get_logger
from data_analysis_agent.viz.intelligent_viz import IntelligentVisualization

LOGGER = get_logger(__name__)


class DataProcessor:
    """Utility class responsible for loading and preprocessing datasets."""

    def load(self, source: str) -> pd.DataFrame:
        """Load a dataset from the provided source path."""
        path = Path(source)
        if path.exists():
            try:
                if path.suffix.lower() == ".csv":
                    LOGGER.info("Loading CSV dataset from %s", path)
                    return pd.read_csv(path)
                if path.suffix.lower() in {".parquet", ".pq"}:
                    LOGGER.info("Loading Parquet dataset from %s", path)
                    return pd.read_parquet(path)
                LOGGER.warning("Unsupported file extension for %s, generating sample data", path)
            except Exception as exc:  # pragma: no cover
                LOGGER.exception("Failed to load dataset %s: %s", path, exc)
        LOGGER.warning("Dataset %s not found; generating synthetic sample data", path)
        sample_dates = pd.date_range("2023-01-01", periods=120, freq="D")
        data = pd.DataFrame(
            {
                "order_date": sample_dates,
                "sales": np.random.gamma(shape=5.0, scale=20.0, size=len(sample_dates)),
                "category": np.random.choice(["A", "B", "C"], size=len(sample_dates)),
                "region": np.random.choice(["North", "South", "East", "West"], size=len(sample_dates)),
            }
        )
        return data

    def preprocess(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Perform basic preprocessing on the dataset."""
        df = dataframe.copy()
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        categorical_columns = df.select_dtypes(include=["object", "category"]).columns
        for column in numeric_columns:
            median_value = df[column].median()
            df[column] = df[column].fillna(median_value)
        for column in categorical_columns:
            if df[column].mode().empty:
                df[column] = df[column].fillna("missing")
            else:
                df[column] = df[column].fillna(df[column].mode().iloc[0])
        for column in df.columns:
            if "date" in column.lower():
                df[column] = pd.to_datetime(df[column], errors="coerce")
        df = df.dropna(axis=0, how="all")
        LOGGER.info("Preprocessed dataframe with shape %s", df.shape)
        return df


class ModelManager:
    """Manager class for persisting and retrieving model artifacts."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self.base_dir = base_dir or Path("artifacts")
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save(self, obj: Any, name: str) -> Path:
        """Persist an object to disk via pickle serialization."""
        path = self.base_dir / f"{name}.pkl"
        try:
            with path.open("wb") as file_handle:
                pickle.dump(obj, file_handle)
            LOGGER.info("Saved artifact %s", path)
        except Exception as exc:  # pragma: no cover
            LOGGER.exception("Failed to save artifact %s: %s", path, exc)
        return path

    def load(self, name: str) -> Optional[Any]:
        """Load an artifact if it exists; logs and returns None on failure."""
        path = self.base_dir / f"{name}.pkl"
        if not path.exists():
            LOGGER.warning("Artifact %s is missing", path)
            return None
        try:
            with path.open("rb") as file_handle:
                return pickle.load(file_handle)
        except Exception as exc:  # pragma: no cover
            LOGGER.exception("Failed to load artifact %s: %s", path, exc)
            return None


class ReportGenerator:
    """Generate markdown reports using the intelligent report generator."""

    def __init__(self) -> None:
        self._generator = IntelligentReportGenerator()

    def generate(self, results: Dict[str, Any], context: Dict[str, Any]) -> str:
        """Produce a markdown report based on analysis results and context."""
        return self._generator.generate(results=results, context=context)


@dataclass
class AnalysisTask:
    """Structured definition of a data analysis task for the agent."""

    task_id: str
    task_type: str
    description: str
    data_source: str
    target_column: str
    parameters: Dict[str, Any] = field(default_factory=dict)


class DataAnalysisAgent:
    """High-level agent coordinating data processing, modeling, and reporting."""

    def __init__(self) -> None:
        self.logger = LOGGER
        self.data_processor = DataProcessor()
        self.eda_engine = AutomatedEDA()
        self.visualization = IntelligentVisualization()
        self.automl = AutoMLModeling()
        self.report_generator = ReportGenerator()
        self.model_manager = ModelManager()
        self.evaluator = AgentEvaluator()

    def process_task(self, task: AnalysisTask) -> Dict[str, Any]:
        """Execute a full data analysis workflow for the provided task."""
        start_time = time.perf_counter()
        context: Dict[str, Any] = {"task": task}
        status = "failed"
        results: Dict[str, Any] = {}
        report = ""
        insights: List[str] = []
        try:
            dataframe = self._load_and_preprocess_data(task)
            eda_results = self._perform_eda(dataframe)
            viz_results = self.visualization.auto_visualize(dataframe, task.target_column)
            model_results = self._build_model(dataframe, task.target_column)
            predictions = self._make_predictions(model_results)
            monitoring = self._monitor_metrics(model_results, predictions)
            context.update(
                {
                    "eda": eda_results,
                    "visualizations": viz_results,
                    "model": model_results,
                    "predictions": predictions,
                    "monitoring": monitoring,
                }
            )
            insights = self._extract_insights(eda_results, model_results, monitoring)
            status = "success"
            results = {
                "eda": eda_results,
                "visualizations": viz_results,
                "model": model_results,
                "predictions": predictions,
                "monitoring": monitoring,
            }
        except Exception as exc:  # pragma: no cover
            self.logger.exception("Task %s failed: %s", task.task_id, exc)
            insights.append(f"Processing failed: {exc}")
        processing_time = time.perf_counter() - start_time
        context["processing_time"] = processing_time
        context["insights"] = insights
        report = self._generate_report(context)
        evaluation = self.evaluator.evaluate(
            results=results,
            processing_time=processing_time,
            automation_level=0.8,
            performance=results.get("model", {}).get("test_metrics", {}),
        )
        results["evaluation"] = evaluation
        response = {
            "task_id": task.task_id,
            "status": status,
            "results": results,
            "report": report,
            "insights": insights,
            "processing_time": processing_time,
        }
        self.logger.info("Completed task %s in %.2fs with status %s", task.task_id, processing_time, status)
        return response

    def _load_and_preprocess_data(self, task: AnalysisTask) -> pd.DataFrame:
        """Load and preprocess data related to the task."""
        dataframe = self.data_processor.load(task.data_source)
        return self.data_processor.preprocess(dataframe)

    def _perform_eda(self, dataframe: pd.DataFrame) -> Dict[str, Any]:
        """Execute automated exploratory data analysis."""
        return self.eda_engine.analyze_dataset(dataframe)

    def _build_model(self, dataframe: pd.DataFrame, target_column: str) -> Dict[str, Any]:
        """Run AutoML modeling pipeline."""
        modeling_results = self.automl.run(dataframe, target_column)
        artifacts = modeling_results.get("artifacts", {})
        for name, artifact in artifacts.items():
            if artifact is None:
                continue
            if name == "best_model":
                self.model_manager.save(artifact, "best_model")
            elif name == "scaler":
                self.model_manager.save(artifact, "scaler")
            elif name == "label_encoders":
                self.model_manager.save(artifact, "label_encoders")
        return modeling_results

    def _make_predictions(self, model_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate predictions using the best available model."""
        predictions: Dict[str, Any] = {}
        best_model = model_results.get("best_model")
        if best_model is None:
            self.logger.warning("No best model available to produce predictions")
            return predictions
        inference_data = model_results.get("holdout_data", {})
        features = inference_data.get("features")
        if features is None:
            self.logger.warning("Holdout features missing; skipping predictions")
            return predictions
        try:
            preds = best_model.predict(features)
            label_encoder = model_results.get("artifacts", {}).get("label_encoders", {}).get("target")
            if label_encoder is not None:
                try:
                    decoded = label_encoder.inverse_transform(preds)
                except Exception:  # pragma: no cover
                    decoded = preds
            else:
                decoded = preds
            target_values = inference_data.get("target")
            if hasattr(target_values, "tolist"):
                target_serializable = target_values.tolist()
            else:
                target_serializable = target_values
            predictions = {
                "values": decoded.tolist() if hasattr(decoded, "tolist") else list(decoded),
                "ground_truth": target_serializable,
            }
        except Exception as exc:  # pragma: no cover
            self.logger.exception("Prediction generation failed: %s", exc)
        return predictions

    def _monitor_metrics(
        self, model_results: Dict[str, Any], predictions: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Update business metrics monitor with recent performance."""
        monitor = BusinessMetricsMonitor()
        metrics = model_results.get("test_metrics", {})
        if predictions.get("values") and predictions.get("ground_truth"):
            try:
                residuals = np.array(predictions["ground_truth"]) - np.array(predictions["values"])
                metrics["residual_std"] = float(np.std(residuals))
            except Exception as exc:  # pragma: no cover
                self.logger.warning("Failed to compute residual metric: %s", exc)
        monitor.update_metrics(metrics)
        alerts = []
        if metrics:
            alerts = monitor.evaluate_thresholds({"residual_std": MetricThreshold(min=0.0, max=1000.0)})
        return {
            "latest_metrics": metrics,
            "alerts": [
                {"level": alert.level.name, "message": alert.message, "timestamp": alert.timestamp}
                for alert in alerts
            ],
            "alert_level": alerts[-1].level.name if alerts else AlertLevel.NORMAL.name,
        }

    def _generate_report(self, context: Dict[str, Any]) -> str:
        """Generate markdown report text from the collected context."""
        return self.report_generator.generate(results=context, context=context)

    def _extract_insights(
        self,
        eda_results: Dict[str, Any],
        model_results: Dict[str, Any],
        monitoring: Dict[str, Any],
    ) -> List[str]:
        """Derive a short list of insights from the pipeline results."""
        insights: List[str] = []
        summary = eda_results.get("statistical_analysis", {})
        if summary:
            insights.append(f"Key statistics computed for {len(summary)} features.")
        model_name = model_results.get("best_model_name")
        metrics = model_results.get("test_metrics", {})
        if model_name and metrics:
            primary_metric = next(iter(metrics.items()))
            insights.append(f"Best model {model_name} achieved {primary_metric[0]}={primary_metric[1]:.4f}.")
        alerts = monitoring.get("alerts", [])
        if alerts:
            insights.append("Monitoring triggered alerts; review required.")
        else:
            insights.append("Monitoring indicates stable performance.")
        return insights
