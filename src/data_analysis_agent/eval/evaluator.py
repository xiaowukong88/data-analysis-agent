"""Evaluation helpers for scoring agent performance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from data_analysis_agent.utils.logging_setup import get_logger

LOGGER = get_logger(__name__)


@dataclass
class EvaluationMetrics:
    """Container for common evaluation metrics."""

    accuracy: Optional[float] = None
    f1_macro: Optional[float] = None
    mse: Optional[float] = None
    rmse: Optional[float] = None
    r2: Optional[float] = None


class AgentEvaluator:
    """Compute composite scores for agent outcomes."""

    def evaluate(
        self,
        results: Dict[str, Any],
        processing_time: float,
        automation_level: float,
        performance: Dict[str, float],
    ) -> Dict[str, Any]:
        """Aggregate evaluation metrics into a final score."""
        eval_metrics = self._extract_metrics(performance)
        speed_score = max(0.0, min(1.0, 1.0 - processing_time / 120.0))
        automation_score = max(0.0, min(1.0, automation_level))
        performance_score = self._performance_score(eval_metrics)
        overall = round(float(np.mean([speed_score, automation_score, performance_score])), 4)
        evaluation = {
            "overall_score": overall,
            "components": {
                "speed_score": speed_score,
                "automation_score": automation_score,
                "performance_score": performance_score,
            },
            "metrics": eval_metrics.__dict__,
        }
        LOGGER.info(
            "Evaluation completed with overall score %.2f (speed=%.2f, automation=%.2f, performance=%.2f)",
            overall,
            speed_score,
            automation_score,
            performance_score,
        )
        return evaluation

    def _extract_metrics(self, performance: Dict[str, float]) -> EvaluationMetrics:
        """Map model performance dictionary to the dataclass structure."""
        return EvaluationMetrics(
            accuracy=performance.get("accuracy"),
            f1_macro=performance.get("f1_macro"),
            mse=performance.get("mse"),
            rmse=performance.get("rmse"),
            r2=performance.get("r2"),
        )

    def _performance_score(self, metrics: EvaluationMetrics) -> float:
        """Convert metrics into a normalized score."""
        scores = []
        if metrics.accuracy is not None:
            scores.append(max(0.0, min(1.0, metrics.accuracy)))
        if metrics.f1_macro is not None:
            scores.append(max(0.0, min(1.0, metrics.f1_macro)))
        if metrics.r2 is not None:
            scores.append(max(0.0, min(1.0, metrics.r2)))
        if metrics.rmse is not None and metrics.rmse >= 0:
            scores.append(1.0 / (1.0 + metrics.rmse))
        if metrics.mse is not None and metrics.mse >= 0:
            scores.append(1.0 / (1.0 + metrics.mse))
        if not scores:
            return 0.5
        return float(np.clip(np.mean(scores), 0.0, 1.0))
