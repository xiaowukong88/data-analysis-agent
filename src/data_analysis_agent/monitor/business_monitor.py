"""Business metric monitoring utilities with alerting capabilities."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Deque, Dict, Iterable, List

import numpy as np

from data_analysis_agent.utils.logging_setup import get_logger

LOGGER = get_logger(__name__)


class AlertLevel(Enum):
    """Severity levels for generated alerts."""

    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class MetricThreshold:
    """Inclusive threshold definition for a monitored metric."""

    min: float
    max: float


@dataclass
class Alert:
    """Alert structure emitted by the monitor."""

    level: AlertLevel
    message: str
    timestamp: str


class BusinessMetricsMonitor:
    """Monitor business metrics and emit alerts on threshold or trend violations."""

    def __init__(self) -> None:
        self.metric_buffer: Deque[Dict[str, float]] = deque(maxlen=50)

    def update_metrics(self, metrics: Dict[str, float]) -> None:
        """Push the latest metrics into the rolling buffer."""
        if not metrics:
            return
        self.metric_buffer.append(metrics)
        LOGGER.info("Metrics buffer size: %d", len(self.metric_buffer))

    def evaluate_thresholds(self, thresholds: Dict[str, MetricThreshold]) -> List[Alert]:
        """Evaluate thresholds and recent trends, returning alerts if required."""
        alerts: List[Alert] = []
        latest = self.metric_buffer[-1] if self.metric_buffer else {}
        if latest:
            for metric, bounds in thresholds.items():
                value = latest.get(metric)
                if value is None:
                    continue
                if value < bounds.min or value > bounds.max:
                    alerts.append(
                        Alert(
                            level=AlertLevel.CRITICAL,
                            message=f"{metric} out of bounds with value {value:.4f}",
                            timestamp=self._timestamp(),
                        )
                    )
            alerts.extend(self._trend_analysis(latest.keys()))
        if not alerts and latest:
            alerts.append(
                Alert(
                    level=AlertLevel.NORMAL,
                    message="Metrics within acceptable range.",
                    timestamp=self._timestamp(),
                )
            )
        return alerts

    def _trend_analysis(self, metrics: Iterable[str]) -> List[Alert]:
        """Inspect the last 10 points for significant changes."""
        alerts: List[Alert] = []
        recent_points = list(self.metric_buffer)[-10:]
        if len(recent_points) < 2:
            return alerts
        for metric in metrics:
            metric_series = [entry.get(metric) for entry in recent_points if entry.get(metric) is not None]
            if len(metric_series) < 2:
                continue
            midpoint = len(metric_series) // 2
            past_mean = float(np.mean(metric_series[:midpoint])) if midpoint else float(metric_series[0])
            recent_mean = float(np.mean(metric_series[midpoint:]))
            if past_mean == 0:
                continue
            change_rate = abs(recent_mean - past_mean) / abs(past_mean)
            if change_rate > 0.5:
                alerts.append(
                    Alert(
                        level=AlertLevel.WARNING,
                        message=f"{metric} changed by {change_rate:.0%} over the last observations.",
                        timestamp=self._timestamp(),
                    )
                )
        return alerts

    def _timestamp(self) -> str:
        """Generate a UTC ISO8601 timestamp."""
        return datetime.now(timezone.utc).isoformat()
