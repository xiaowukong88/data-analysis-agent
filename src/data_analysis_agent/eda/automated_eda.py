"""Automated exploratory data analysis utilities."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from data_analysis_agent.utils.logging_setup import get_logger

LOGGER = get_logger(__name__)


class AutomatedEDA:
    """Execute lightweight automated EDA summarising key dataset properties."""

    def analyze_dataset(self, dataframe: pd.DataFrame) -> Dict[str, Any]:
        """Produce a structured analysis dictionary for the provided dataframe."""
        basic_info = self._basic_profile(dataframe)
        quality_analysis = self._quality_checks(dataframe)
        statistical_analysis = dataframe.describe(include="all").to_dict()
        correlation_analysis = self._correlation(dataframe)
        outlier_analysis = self._outlier_scan(dataframe)
        visualizations = {
            "recommended": ["pairplot", "time_series_trend"],
            "notes": "Refer to generated plots in the visualizations section.",
        }
        LOGGER.info("Completed automated EDA")
        return {
            "basic_info": basic_info,
            "quality_analysis": quality_analysis,
            "statistical_analysis": statistical_analysis,
            "correlation_analysis": correlation_analysis,
            "outlier_analysis": outlier_analysis,
            "visualizations": visualizations,
        }

    def _basic_profile(self, dataframe: pd.DataFrame) -> Dict[str, Any]:
        """Compute basic dataset metadata."""
        memory_usage = float(dataframe.memory_usage(deep=True).sum())
        dtypes_summary = {column: str(dtype) for column, dtype in dataframe.dtypes.items()}
        return {
            "n_rows": int(len(dataframe)),
            "n_cols": int(dataframe.shape[1]),
            "memory_usage": memory_usage,
            "dtypes_summary": dtypes_summary,
        }

    def _quality_checks(self, dataframe: pd.DataFrame) -> Dict[str, Any]:
        """Run basic data quality checks."""
        missing_values = dataframe.isna().sum().to_dict()
        duplicate_rows = int(dataframe.duplicated().sum())
        return {"missing_values": missing_values, "duplicate_rows": duplicate_rows}

    def _correlation(self, dataframe: pd.DataFrame) -> Dict[str, Any]:
        """Calculate numeric correlations."""
        numeric_df = dataframe.select_dtypes(include="number")
        if numeric_df.empty:
            return {}
        return numeric_df.corr().fillna(0).to_dict()

    def _outlier_scan(self, dataframe: pd.DataFrame) -> Dict[str, Any]:
        """Identify potential outliers using the interquartile range method."""
        outliers: Dict[str, Any] = {}
        numeric_df = dataframe.select_dtypes(include="number")
        for column in numeric_df.columns:
            series = numeric_df[column]
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                continue
            mask = (series < (q1 - 1.5 * iqr)) | (series > (q3 + 1.5 * iqr))
            outliers[column] = int(mask.sum())
        return outliers
